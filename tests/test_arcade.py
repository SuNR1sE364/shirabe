from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from shirabe.aff_parser import AffChart, HoldEvent, TapEvent, TimingEvent, parse_aff_text
from shirabe.arcade.region import Region, event_rows, region, retained, select_result
from shirabe.arcade.worker import install, resolve_audio, run_job


def chart(offset=375):
    return AffChart(audio_offset=offset, timings=[TimingEvent(0, 120, 4)])


@pytest.mark.parametrize("offset", [-375, 0, 375])
def test_chart_timestamp_not_audio_timestamp(offset):
    c = chart(offset)
    assert region(c, 4250, 4, 25000) == Region(4250, 12250, 2, 5)
    assert region(c, -1, 0, 25000) is None
    assert region(c, 4000, 4, 12000 + offset) == Region(4000, 12000, 2, 4)
    with pytest.raises(ValueError, match="超出"):
        region(c, 4000, 4, 11990 + offset)


def test_variable_tempo_meter():
    c = chart()
    c.timings.append(TimingEvent(2000, 60, 3))
    assert region(c, 1000, 2, 25000) == Region(1000, 6500, 0, 3)
    c.timings.append(TimingEvent(3000, 0, 4))
    with pytest.raises(ValueError, match="停顿"):
        region(c, 0, 4, 25000)


def test_exclusive_end_and_expanded_decode():
    c = chart()
    c.taps = [TapEvent(t, 1) for t in (1000, 4000, 11900, 12000)]
    c.holds = [HoldEvent(2000, 4000, 3), HoldEvent(6000, 12000, 3)]
    span = region(c, 4000, 4, 25000)
    outside = retained(c, span)
    assert outside.taps == [c.taps[0], c.taps[-1]]
    assert outside.holds == c.holds[:1]
    g = chart()
    g.taps = [TapEvent(t, 2) for t in (3900, 4250, 12000)]
    g.holds = [HoldEvent(3500, 4500, 4), HoldEvent(5000, 5500, 4), HoldEvent(11750, 12250, 4)]
    result = select_result(g, outside, span, 25000)
    assert list(event_rows(result)) == [("T", 4250, 2), ("H", 5000, 5500, 4)]
    with pytest.raises(ValueError, match="没有生成"):
        select_result(chart(), outside, span, 25000)
    with pytest.raises(ValueError, match="检谱失败"):
        select_result(AffChart(audio_offset=375, taps=[TapEvent(11999, 1)]), outside, span, 25000)


@pytest.mark.parametrize("start,end", [(3750, 4250), (11750, 12250), (2500, 13000)])
def test_reject_crossing_holds(start, end):
    c = chart()
    c.holds.append(HoldEvent(start, end, 2))
    with pytest.raises(ValueError, match="跨越"):
        retained(c, Region(4000, 12000, 2, 4))


def test_arc_row_and_boundary_child():
    c = parse_aff_text("AudioOffset:0\n-\ntiming(0,120.00,4.00);\n"
                       "arc(4000,6000,0.00,1.00,si,0.00,1.00,0,none,true)[arctap(4500),arctap(6000)];")
    assert list(event_rows(c)) == [("A", 4000, 6000, 0., 1., "si", 0., 1., 0, 1, 4500, 6000)]
    with pytest.raises(ValueError, match="跨越"):
        retained(c, Region(4000, 6000, 2, 1))


def test_install_and_identity(tmp_path, monkeypatch):
    tools = tmp_path / "ExternalTools"
    tools.mkdir()
    install(tmp_path, tmp_path / "谱面 插件")
    lua = tools / "Shirabe.lua"
    assert "谱面 插件/" in lua.read_text(encoding="utf-8")
    lua.write_text("custom", encoding="utf-8")
    with pytest.raises(FileExistsError):
        install(tmp_path, tmp_path)
    audio = tmp_path / "曲目.ogg"
    audio.touch()
    (tmp_path / "Arcade").mkdir()
    (tmp_path / "Arcade/Shirabe.session").write_text("abc")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    log = tmp_path / "AppData/LocalLow/NCat/Arcade-Alpha/Player.log"
    log.parent.mkdir(parents=True)
    log.write_text(f'[AdeProjectManager::LoadMusicAsync] path="{audio}" isOverrideAudio=False', encoding="utf-8")
    assert resolve_audio("", "abc") == audio
    with pytest.raises(ValueError, match="工程不符"):
        resolve_audio(str(audio), "wrong")


@pytest.mark.parametrize("args,expected", [("4250 4", "OK\t4250\t12250\t1"), ("-1 0", "OK\t-2147483648\t2147483647\t2")])
def test_worker_protocol(tmp_path, monkeypatch, args, expected):
    from shirabe.cli import generate

    job = tmp_path / "job"
    job.mkdir()
    audio = tmp_path / "音频.wav"
    sf.write(audio, np.zeros(16000 * 15), 16000)
    (tmp_path / "Arcade").mkdir()
    (tmp_path / "Arcade/Shirabe.session").write_text(job.name)

    def render(argv, *, chart_only):
        assert chart_only
        options = generate.parse_args(argv)
        assert options.clip_start_bar == (None if args == "-1 0" else 2)
        assert options.clip_bars == (None if args == "-1 0" else 5)
        assert "AudioOffset:375" in options.timing_aff.read_text(encoding="utf-8")
        g = chart()
        g.taps = [TapEvent(4000, 1), TapEvent(4250, 3)]
        return g

    monkeypatch.setattr(generate, "generate", render)
    result = run_job(f"{audio}\n{args} 10.5 42\nAudioOffset:375\n-\ntiming(0,120.00,4.00);", job, tmp_path)
    assert result.splitlines()[0] == expected
    assert result.splitlines()[-1] == "T\t4250\t3"



def test_restart_and_partial_utf8_request(tmp_path, monkeypatch):
    from shirabe.arcade import worker

    old = tmp_path / "old.result"
    old.write_bytes(b"WAIT")
    (tmp_path / "old.request").touch()
    complete = tmp_path / "done.result"
    (tmp_path / "done.request").touch()
    complete.write_bytes(b"OK")
    data = "音频文件\nEND\n".encode()
    ready = tmp_path / "ready"
    seen = []

    def tick(_):
        key = ready.read_text()
        if seen and key != seen[0]:
            raise KeyboardInterrupt
        seen.append(key)
        (tmp_path / f"{key}.request").write_bytes(data[:1] if len(seen) == 1 else data)

    def receive(request, folder, weights):
        assert request == "音频文件\n"
        return "OK"

    monkeypatch.setattr(worker.time, "sleep", tick)
    monkeypatch.setattr(worker, "run_job", receive)
    with pytest.raises(KeyboardInterrupt):
        worker.serve(tmp_path, tmp_path)
    assert ready.read_text() == "OFFLINE"
    assert old.read_text(encoding="utf-8").startswith("ERROR")
    assert complete.read_bytes() == b"OK"
    assert (tmp_path / f"{seen[0]}.result").read_bytes() == b"OK"
