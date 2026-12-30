"""Export generated charts and matching audio in the local editor timeline."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import soundfile as sf

from .aff_parser import AffChart, parse_aff_text, serialize_aff
from .audio_features import load_audio_stereo
from .beat_grid import BeatGrid
from .validator import MAX_PLAYABLE_Y, ValidationReport, validate_aff


def export_base_ogg(
    audio_path: Path,
    out_ogg_path: Path,
    clip_start_sec: float | None = None,
    clip_end_sec: float | None = None,
) -> str:
    """Export 44.1kHz stereo OGG Vorbis (`base.ogg`) for direct Arcade Alpha loading."""
    out_ogg_path.parent.mkdir(parents=True, exist_ok=True)
    is_clipped = (clip_start_sec is not None) or (clip_end_sec is not None)
    if (not is_clipped) and audio_path.suffix.lower() == ".ogg":
        shutil.copy2(audio_path, out_ogg_path)
        return "copied_ogg"

    # Use the feature extractor's decoded samples. Container timestamps can drift
    # from this timeline on OGG input, even with FFmpeg output-side seeking.
    samples = None
    if is_clipped:
        wav_stereo, _ = load_audio_stereo(audio_path, target_sr=44100)
        start = round(max(0.0, clip_start_sec or 0.0) * 44100)
        stop = round(clip_end_sec * 44100) if clip_end_sec is not None else wav_stereo.shape[1]
        samples = wav_stereo[:, start:stop].T.contiguous().numpy()
        if not len(samples):
            raise ValueError(f"Empty audio clip for {audio_path} at samples [{start}, {stop})")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        cmd = [ffmpeg_bin, "-y", "-loglevel", "error"]
        if samples is not None:
            cmd.extend(["-f", "f32le", "-ar", "44100", "-ac", "2", "-i", "pipe:0"])
        else:
            cmd.extend(["-i", str(audio_path)])
        cmd.extend(
            [
                "-vn",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "libvorbis",
                "-q:a",
                "6",
                str(out_ogg_path),
            ]
        )
        subprocess.run(cmd, input=samples.tobytes() if samples is not None else None, check=True)
        return "ffmpeg_libvorbis_q6_clipped" if is_clipped else "ffmpeg_libvorbis_q6"

    if samples is None:
        wav_stereo, _ = load_audio_stereo(audio_path, target_sr=44100)
        samples = wav_stereo.T.numpy()
    sf.write(str(out_ogg_path), samples, 44100, format="OGG", subtype="VORBIS")
    return "soundfile_vorbis_clipped" if is_clipped else "soundfile_vorbis"


@dataclass(frozen=True)
class ClipWindow:
    shift_ms: int
    end_ms: int
    audio_start_ms: int
    audio_end_ms: float

    @classmethod
    def from_grid(cls, grid: BeatGrid, start_bar: int, bars: int, audio_offset: int,
                  audio_duration_sec: float, tick_shift: int = 0, beats_per_bar: int = 4) -> ClipWindow:
        def boundary(bar: int) -> int:
            return round(grid.beat_to_ms(bar * beats_per_bar - tick_shift / 24))

        start, end = boundary(start_bar), boundary(start_bar + bars)
        # Keep up to one second of original audio on either side of the requested bars.
        lo = max(0, start + audio_offset - 1000)
        hi = min(audio_duration_sec * 1000, end + audio_offset + 1000)
        if end <= start or hi <= lo:
            raise ValueError(f"Invalid clip: bars={start_bar}+{bars}, chart={start}..{end}, audio={lo}..{hi}")
        return cls(start, end, lo, hi)

    @property
    def audio_start_sec(self) -> float:
        return self.audio_start_ms / 1000

    @property
    def audio_end_sec(self) -> float:
        return self.audio_end_ms / 1000

    @property
    def duration_ms(self) -> float:
        return self.audio_end_ms - self.audio_start_ms

    def local_chart(self, chart: AffChart) -> AffChart:
        """Translate a decoded standalone clip. Only decorative lead-in traces can precede it."""
        t0 = self.shift_ms
        timings = sorted(chart.timings, key=lambda t: t.time)
        if not timings or any(t.group_id for t in timings):
            raise ValueError("Expected a generated chart with main-group timings")
        active = next((t for t in reversed(timings) if t.time <= t0), timings[0])
        local_timings = [replace(active, time=0)]
        local_timings.extend(replace(t, time=t.time - t0) for t in timings
                             if t0 < t.time < self.end_ms and t is not active)
        if any(t.time < t0 for t in chart.taps) or any(h.start < t0 for h in chart.holds):
            raise ValueError(f"Playable object precedes window start {t0} ms")
        arcs = []
        for arc in chart.arcs:
            if arc.start < t0:
                if not arc.is_skyline or arc.arctaps:
                    raise ValueError(f"Playable arc precedes window start {t0} ms: {arc}")
                if arc.end <= t0:
                    continue
            arcs.append(replace(arc, start=max(0, arc.start - t0), end=arc.end - t0,
                                arctaps=tuple(t - t0 for t in arc.arctaps)))
        return replace(
            chart, audio_offset=chart.audio_offset + t0 - self.audio_start_ms,
            timings=local_timings, arcs=arcs,
            taps=[replace(t, time=t.time - t0) for t in chart.taps],
            holds=[replace(h, start=h.start - t0, end=h.end - t0) for h in chart.holds],
        )


class ReviewExporter:
    """Encode each audio slice once per run. Give each candidate its own independent copy."""

    def __init__(self) -> None:
        self._audio: dict[tuple[Path, ClipWindow], Path] = {}

    def write(self, folder: Path, chart: AffChart, source: Path,
              clip: ClipWindow | None = None, *,
              max_y: float | None = MAX_PLAYABLE_Y) -> tuple[AffChart, ValidationReport, str]:
        folder.mkdir(parents=True, exist_ok=True)
        aff, ogg = folder / "2.aff", folder / "base.ogg"
        local = clip.local_chart(chart) if clip else chart
        text = serialize_aff(local)
        parsed = parse_aff_text(text, source=str(aff))
        with TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / "base.ogg"
            if clip and (source, clip) in self._audio:
                shutil.copyfile(self._audio[source, clip], staged)
                status = "copied_clip"
            else:
                status = export_base_ogg(source, staged, clip.audio_start_sec if clip else None,
                                         clip.audio_end_sec if clip else None)
            duration = sf.info(staged).duration * 1000
            if clip and abs(duration - clip.duration_ms) > 1:
                raise ValueError(f"{source}: decoded {duration:.3f} ms, expected {clip.duration_ms:.3f} ms")
            report = validate_aff(parsed, check_cross_timing=True, audio_duration_ms=duration, max_y=max_y)
            staged_aff = Path(tmp) / "2.aff"
            staged_aff.write_text(text, encoding="utf-8")
            staged.replace(ogg)
            staged_aff.replace(aff)
        if clip:
            self._audio[source, clip] = ogg
        return parsed, report, status
