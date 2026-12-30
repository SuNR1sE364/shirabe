"""Strict Arcaea .aff parser, serializer, and official easing interpolation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cleaner import CleanArcSegment

VALID_EASINGS = frozenset({"s", "si", "so", "b", "sisi", "siso", "sosi", "soso"})

_RE_TIMING = re.compile(r"^timing\((-?\d+),(-?[\d.]+),(-?[\d.]+)\);$")
_RE_TAP = re.compile(r"^\((-?\d+),(\d+)\);$")
_RE_HOLD = re.compile(r"^hold\((-?\d+),(-?\d+),(\d+)\);$")
_RE_ARC = re.compile(
    r"^arc\((-?\d+),(-?\d+),(-?[\d.]+),(-?[\d.]+),([a-z]+),"
    r"(-?[\d.]+),(-?[\d.]+),(\d+),([^,]+),([^)]+)\)(\[.*\])?;$"
)
_RE_ARCTAP = re.compile(r"^arctap\((-?\d+)\)$")
_RE_TG_OPEN = re.compile(r"^timinggroup\(([^)]*)\)\{$")
_RE_SCENECONTROL = re.compile(r"^scenecontrol\((.*)\);$")
_RE_CAMERA = re.compile(r"^camera\((.*)\);$")


class AffParseError(ValueError):
    """Raised when an .aff file contains unrecognized or malformed syntax."""

    def __init__(self, message: str, source: str = "<memory>", line_no: int | None = None):
        loc = f"{source}:{line_no}" if line_no is not None else source
        super().__init__(f"[{loc}] {message}")
        self.source = source
        self.line_no = line_no


@dataclass(frozen=True)
class TimingEvent:
    time: int
    bpm: float
    beats: float
    group_id: int = 0


@dataclass(frozen=True)
class TapEvent:
    time: int
    lane: int
    group_id: int = 0


@dataclass(frozen=True)
class HoldEvent:
    start: int
    end: int
    lane: int
    group_id: int = 0


@dataclass(frozen=True)
class ArcEvent:
    start: int
    end: int
    x1: float
    x2: float
    easing: str
    y1: float
    y2: float
    color: int
    fx: str
    is_skyline: bool
    skyline_raw: str
    arctaps: tuple[int, ...] = ()
    group_id: int = 0


@dataclass(frozen=True)
class SceneControlEvent:
    raw: str
    group_id: int = 0


@dataclass(frozen=True)
class CameraEvent:
    raw: str
    group_id: int = 0


@dataclass(frozen=True)
class TimingGroupMeta:
    group_id: int
    attrs: tuple[str, ...]

    @property
    def is_noinput(self) -> bool:
        return "noinput" in self.attrs


@dataclass
class AffChart:
    audio_offset: int = 0
    timing_point_density_factor: float | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    timing_groups: list[TimingGroupMeta] = field(
        default_factory=lambda: [TimingGroupMeta(group_id=0, attrs=())]
    )
    timings: list[TimingEvent] = field(default_factory=list)
    taps: list[TapEvent] = field(default_factory=list)
    holds: list[HoldEvent] = field(default_factory=list)
    arcs: list[ArcEvent] = field(default_factory=list)
    scenecontrols: list[SceneControlEvent] = field(default_factory=list)
    cameras: list[CameraEvent] = field(default_factory=list)


def _ease_linear(p: float) -> float:
    return p


def _ease_si(p: float) -> float:
    return math.sin(p * math.pi * 0.5)


def _ease_so(p: float) -> float:
    return 1.0 - math.cos(p * math.pi * 0.5)


def _ease_b(p: float) -> float:
    # Arcaea cubic bezier with control points (0, 0), (1/3, 0), (2/3, 1), (1, 1)
    return p * p * (3.0 - 2.0 * p)


def easing_factors(easing: str, p: float) -> tuple[float, float]:
    """Return (px, py) easing weights in [0, 1] for normalized progress p."""
    if easing == "s":
        return (_ease_linear(p), _ease_linear(p))
    if easing == "si":
        return (_ease_si(p), _ease_linear(p))
    if easing == "so":
        return (_ease_so(p), _ease_linear(p))
    if easing == "b":
        b = _ease_b(p)
        return (b, b)
    if easing == "sisi":
        s = _ease_si(p)
        return (s, s)
    if easing == "siso":
        return (_ease_si(p), _ease_so(p))
    if easing == "sosi":
        return (_ease_so(p), _ease_si(p))
    if easing == "soso":
        s = _ease_so(p)
        return (s, s)
    raise ValueError(f"Unsupported Arcaea easing: {easing!r}")


def interpolate_arc(arc: ArcEvent | CleanArcSegment, t: float) -> tuple[float, float]:
    """Compute exact (x, y) position on an ArcEvent at timestamp t (ms)."""
    if arc.end <= arc.start:
        return (arc.x1, arc.y1)
    p = (t - arc.start) / (arc.end - arc.start)
    p = max(0.0, min(1.0, p))
    px, py = easing_factors(arc.easing, p)
    x = arc.x1 + (arc.x2 - arc.x1) * px
    y = arc.y1 + (arc.y2 - arc.y1) * py
    return (x, y)


def _parse_skyline_flag(raw: str, source: str, line_no: int) -> bool:
    """Interpret Arcaea skyline field ('true', 'false', 'false,2.00', 'designant', etc.)."""
    head = raw.split(",", 1)[0].strip()
    if head == "false":
        return False
    if head in ("true", "designant"):
        return True
    raise AffParseError(f"Unknown arc skyline specifier: {raw!r}", source, line_no)


def parse_aff_text(text: str, source: str = "<memory>") -> AffChart:
    """Strictly parse an .aff string into an AffChart."""
    chart = AffChart()
    in_header = True
    current_group = 0
    next_group_id = 1

    for idx, raw_line in enumerate(text.splitlines(), start=1):
        s = raw_line.strip()
        if not s:
            continue

        if in_header:
            if s == "-":
                in_header = False
                continue
            if ":" not in s:
                raise AffParseError(f"Malformed header line: {s!r}", source, idx)
            k, v = s.split(":", 1)
            k, v = k.strip(), v.strip()
            if k == "AudioOffset":
                chart.audio_offset = int(v)
            elif k == "TimingPointDensityFactor":
                chart.timing_point_density_factor = float(v)
            else:
                chart.extra_headers[k] = v
            continue

        if s == "};":
            if current_group == 0:
                raise AffParseError("Unexpected timinggroup closing '};'", source, idx)
            current_group = 0
            continue

        if s.startswith("timinggroup("):
            if current_group != 0:
                raise AffParseError("Nested timinggroup is not supported", source, idx)
            m = _RE_TG_OPEN.match(s)
            if not m:
                raise AffParseError(f"Malformed timinggroup header: {s!r}", source, idx)
            attr_str = m.group(1).strip()
            attrs = tuple(a.strip() for a in attr_str.split("_") if a.strip()) if attr_str else ()
            current_group = next_group_id
            next_group_id += 1
            chart.timing_groups.append(TimingGroupMeta(group_id=current_group, attrs=attrs))
            continue

        if s.startswith("timing("):
            m = _RE_TIMING.match(s)
            if not m:
                raise AffParseError(f"Malformed timing event: {s!r}", source, idx)
            chart.timings.append(
                TimingEvent(
                    time=int(m.group(1)),
                    bpm=float(m.group(2)),
                    beats=float(m.group(3)),
                    group_id=current_group,
                )
            )
            continue

        if s.startswith("("):
            m = _RE_TAP.match(s)
            if not m:
                raise AffParseError(f"Malformed tap event: {s!r}", source, idx)
            chart.taps.append(
                TapEvent(time=int(m.group(1)), lane=int(m.group(2)), group_id=current_group)
            )
            continue

        if s.startswith("hold("):
            m = _RE_HOLD.match(s)
            if not m:
                raise AffParseError(f"Malformed hold event: {s!r}", source, idx)
            chart.holds.append(
                HoldEvent(
                    start=int(m.group(1)),
                    end=int(m.group(2)),
                    lane=int(m.group(3)),
                    group_id=current_group,
                )
            )
            continue

        if s.startswith("arc("):
            m = _RE_ARC.match(s)
            if not m:
                raise AffParseError(f"Malformed arc event: {s!r}", source, idx)
            easing = m.group(5)
            if easing not in VALID_EASINGS:
                raise AffParseError(f"Unknown arc easing {easing!r}: {s!r}", source, idx)
            sky_raw = m.group(10)
            is_skyline = _parse_skyline_flag(sky_raw, source, idx)
            arctaps: list[int] = []
            if m.group(11):
                inner = m.group(11)[1:-1].strip()
                if inner:
                    for item in inner.split(","):
                        ma = _RE_ARCTAP.match(item.strip())
                        if not ma:
                            raise AffParseError(
                                f"Malformed arctap entry {item!r} in {s!r}", source, idx
                            )
                        arctaps.append(int(ma.group(1)))
            chart.arcs.append(
                ArcEvent(
                    start=int(m.group(1)),
                    end=int(m.group(2)),
                    x1=float(m.group(3)),
                    x2=float(m.group(4)),
                    easing=easing,
                    y1=float(m.group(6)),
                    y2=float(m.group(7)),
                    color=int(m.group(8)),
                    fx=m.group(9),
                    is_skyline=is_skyline,
                    skyline_raw=sky_raw,
                    arctaps=tuple(arctaps),
                    group_id=current_group,
                )
            )
            continue

        if s.startswith("scenecontrol("):
            m = _RE_SCENECONTROL.match(s)
            if not m:
                raise AffParseError(f"Malformed scenecontrol event: {s!r}", source, idx)
            chart.scenecontrols.append(SceneControlEvent(raw=s, group_id=current_group))
            continue

        if s.startswith("camera("):
            m = _RE_CAMERA.match(s)
            if not m:
                raise AffParseError(f"Malformed camera event: {s!r}", source, idx)
            chart.cameras.append(CameraEvent(raw=s, group_id=current_group))
            continue

        raise AffParseError(f"Unrecognized .aff line: {s!r}", source, idx)

    if in_header:
        raise AffParseError("Missing header delimiter '-'", source)
    if current_group != 0:
        raise AffParseError("Unclosed timinggroup block at EOF", source)

    return chart


def parse_aff_file(path: str | Path) -> AffChart:
    p = Path(path)
    return parse_aff_text(p.read_text(encoding="utf-8"), source=str(p))


def serialize_aff(chart: AffChart) -> str:
    """Serialize a clean (main-group) AffChart into valid Arcaea .aff text."""
    lines: list[str] = [f"AudioOffset:{chart.audio_offset}"]
    if chart.timing_point_density_factor is not None:
        lines.append(f"TimingPointDensityFactor:{chart.timing_point_density_factor:.2f}")
    for k, v in chart.extra_headers.items():
        lines.append(f"{k}:{v}")
    lines.append("-")

    # Emit main group timings first (required by Arcaea at t=0)
    main_timings = sorted(
        (t for t in chart.timings if t.group_id == 0), key=lambda x: x.time
    )
    for t in main_timings:
        lines.append(f"timing({t.time},{t.bpm:.2f},{t.beats:.2f});")

    # Sort gameplay events chronologically for readability
    events: list[tuple[int, int, str]] = []
    for tap in chart.taps:
        if tap.group_id == 0:
            events.append((tap.time, 0, f"({tap.time},{tap.lane});"))
    for hold in chart.holds:
        if hold.group_id == 0:
            events.append((hold.start, 1, f"hold({hold.start},{hold.end},{hold.lane});"))
    for arc in chart.arcs:
        if arc.group_id == 0:
            sky_str = "true" if arc.is_skyline else "false"
            base = (
                f"arc({arc.start},{arc.end},{arc.x1:.2f},{arc.x2:.2f},"
                f"{arc.easing},{arc.y1:.2f},{arc.y2:.2f},{arc.color},{arc.fx},{sky_str})"
            )
            if arc.arctaps:
                at_str = ",".join(f"arctap({t})" for t in sorted(arc.arctaps))
                base = f"{base}[{at_str}]"
            events.append((arc.start, 2 if not arc.is_skyline else 3, f"{base};"))

    events.sort(key=lambda item: (item[0], item[1]))
    lines.extend(ev[2] for ev in events)
    return "\n".join(lines) + "\n"
