"""Editor exports must pair local chart time with the same source audio samples."""
import numpy as np
import pytest
import soundfile as sf

from shirabe.aff_parser import AffChart, TapEvent, TimingEvent, parse_aff_file, parse_aff_text
from shirabe.beat_grid import BeatGrid, BeatSegment
from shirabe.chart_export import ClipWindow, ReviewExporter


@pytest.mark.parametrize("bar,shift", [(40, 55814), (60, 83721)])
def test_clip_preserves_audio_time_and_initial_rest(bar, shift):
    grid = BeatGrid([BeatSegment(0, 172, 0)])
    window = ClipWindow.from_grid(grid, bar, 16, 1022, 144.14)
    full = AffChart(audio_offset=1022, timings=[TimingEvent(0, 172, 4)],
                    taps=[TapEvent(shift + 349, 1)])
    chart = window.local_chart(full)
    assert window.shift_ms == shift
    assert window.audio_start_ms == shift + 22
    assert chart.audio_offset == 1000
    assert chart.taps[0].time == 349
    assert full.taps[0].time + 1022 == window.audio_start_ms + chart.audio_offset + chart.taps[0].time


def test_tick_shift_tempo_changes_and_nested_arctaps():
    grid = BeatGrid([BeatSegment(0, 120, 0), BeatSegment(2000, 60, 4), BeatSegment(6000, 90, 8)])
    window = ClipWindow.from_grid(grid, 2, 2, -100, 12, tick_shift=96)
    full = parse_aff_text("""AudioOffset:-100
-
timing(0,120.00,4.00);
timing(2000,60.00,4.00);
timing(6000,90.00,4.00);
timing(10000,120.00,4.00);
hold(2000,2400,2);
arc(1950,2000,0.00,1.00,s,0.00,1.00,0,none,true);
arc(2500,3100,0.00,1.00,s,0.00,1.00,0,none,false);
arc(3400,3900,0.00,1.00,s,0.00,1.00,0,none,true)[arctap(3500),arctap(3700)];
""")
    chart = window.local_chart(full)
    assert window.shift_ms == 2000 and window.audio_start_ms == 900
    assert [(t.time, t.bpm) for t in chart.timings] == [(0, 60), (4000, 90)]
    assert (chart.holds[0].start, chart.holds[0].end) == (0, 400)
    assert [(a.start, a.end) for a in chart.arcs] == [(500, 1100), (1400, 1900)]
    assert chart.arcs[1].arctaps == (1500, 1700)
    assert full.arcs[2].arctaps == (3500, 3700)
    full.taps.append(TapEvent(1999, 1))
    with pytest.raises(ValueError, match="precedes window"):
        window.local_chart(full)


def test_standalone_editor_directories_and_audio_alignment(tmp_path):
    sr = 44100
    source = tmp_path / "source.wav"
    wave = np.zeros(5 * sr, dtype=np.float32)
    wave[3 * sr] = 0.8
    sf.write(source, wave, sr)
    grid = BeatGrid([BeatSegment(0, 120, 0)])
    window = ClipWindow.from_grid(grid, 1, 1, 250, 5)
    chart = AffChart(audio_offset=250, taps=[TapEvent(2750, 1)], timings=[TimingEvent(0, 120, 4)])
    exporter = ReviewExporter()
    for folder in (tmp_path / "a", tmp_path / "b"):
        _, validation, _ = exporter.write(folder, chart, source, window)
        assert validation.error_count == 0
        assert {f.name for f in folder.iterdir()} == {"2.aff", "base.ogg"}
        local = parse_aff_file(folder / "2.aff")
        audio, rate = sf.read(folder / "base.ogg", always_2d=True)
        assert rate == sr and audio.shape == (round(3.75 * sr), 2)
        assert np.argmax(abs(audio[:, 0])) == round((local.taps[0].time + local.audio_offset) * sr / 1000)
    assert not (tmp_path / "a/base.ogg").samefile(tmp_path / "b/base.ogg")
    first = ClipWindow.from_grid(grid, 0, 1, 250, 5)
    assert first.audio_start_ms == 0 and first.local_chart(chart).audio_offset == 250
