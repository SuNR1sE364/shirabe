"""V4 song-level sustain contract. All times are global 24 PPQ ticks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from .arc_combo import min_plan_hold_ticks

Kind = Literal["arc", "hold"]
SUSTAIN_FEATURE_DIM = 17


@dataclass(frozen=True)
class PlannedSustain:
    id: str
    kind: Kind
    start_tick: int
    end_tick: int
    slot: int
    confidence: float = 1.0

    @property
    def key(self):
        return self.start_tick, {"arc": 0, "hold": 1}[self.kind], self.end_tick


@dataclass(frozen=True)
class SustainCarry:
    event: PlannedSustain
    tick: int
    color: int | None = None
    lane: int | None = None
    xy: tuple[float, float] | None = None
    last_move_tick: int | None = None

    @property
    def elapsed_beats(self):
        return (self.tick - self.event.start_tick) / 24

    @property
    def remaining_beats(self):
        return (self.event.end_tick - self.tick) / 24

    def mirror(self):
        return replace(
            self,
            color=None if self.color is None else 1 - self.color,
            lane=None if self.lane is None else 5 - self.lane,
            xy=None if self.xy is None else (round(1 - self.xy[0], 12), self.xy[1]),
        )


@dataclass(frozen=True)
class WindowSustainView:
    start_tick: int
    end_tick: int
    events: tuple[PlannedSustain, ...]
    carry: tuple[SustainCarry, ...]
    S_arc: np.ndarray
    E_arc: np.ndarray
    A_arc: np.ndarray
    S_hold: np.ndarray
    E_hold: np.ndarray
    A_hold: np.ndarray
    other_onset: np.ndarray
    hard: np.ndarray
    valid: np.ndarray

    def mirror(self):
        return replace(self, carry=tuple(c.mirror() for c in self.carry))


@dataclass(frozen=True)
class SongSustainPlan:
    song_id: str
    grid_sig: str
    constant: float
    num_ticks: int
    events: tuple[PlannedSustain, ...] = ()
    other_onsets: tuple[int, ...] = ()
    invalid: tuple[tuple[int, int], ...] = ()
    rhythm_ref: str = ""
    seed: int = 0
    sampling: str = "oracle"
    version: int = 1

    def __post_init__(self):
        if self.version != 1 or type(self.num_ticks) is not int or self.num_ticks <= 0:
            raise ValueError("Invalid sustain version or duration")
        if any(e.kind not in ("arc", "hold") for e in self.events):
            raise ValueError("Invalid sustain kind")
        if tuple(sorted(self.events, key=lambda e: e.key)) != self.events:
            raise ValueError("Noncanonical sustain order")
        if len({e.id for e in self.events}) != len(self.events):
            raise ValueError("Duplicate sustain ID")
        ends = [-1, -1]
        for a, b in self.invalid:
            if not 0 <= a < b <= self.num_ticks:
                raise ValueError(f"Invalid mask [{a},{b})")
        for e in self.events:
            if (
                type(e.start_tick) is not int
                or type(e.end_tick) is not int
                or not 0 <= e.start_tick < e.end_tick < self.num_ticks
                or not 0 <= e.confidence <= 1
                or e.slot not in (0, 1)
                or e.start_tick < ends[e.slot]
                or not e.id
                or e.end_tick - e.start_tick < (48 if e.kind == "arc" else 36)
                or any(a <= e.end_tick and b > e.start_tick for a, b in self.invalid)
            ):
                raise ValueError(f"Invalid or overlapping sustain: {e}")
            ends[e.slot] = e.end_tick
        if any(type(t) is not int or not 0 <= t < self.num_ticks for t in self.other_onsets):
            raise ValueError("Out of bounds other onset")
        if self.other_onsets:
            v = self.window(0, self.num_ticks)
            if np.any(v.other_onset & ((v.A_arc + v.A_hold >= 2) | ~v.valid)):
                raise ValueError("Other onset on invalid or fully occupied tick")

    @classmethod
    def build(cls, intervals, *, bpm_at, original_onsets=(), corrections=None, **kwargs):
        """Assign anonymous slots. Only replace original onsets inside closed plan spans."""
        events = []
        ends = [-1, -1]
        other = set(original_onsets)
        corrections = set(corrections) if corrections is not None else set()
        for uid, kind, a, b in sorted(intervals, key=lambda x: (x[2], x[1] == "hold", x[3])):
            if not 0 <= a < b < kwargs["num_ticks"]:
                raise ValueError(f"Out of bounds sustain: {uid}")
            if kind == "hold" and b - a < min_plan_hold_ticks(bpm_at(a)):
                raise ValueError(f"Below Hold threshold: {uid}")
            slot = next((i for i, end in enumerate(ends) if end <= a), None)
            if slot is None:
                raise ValueError(f"Three simultaneous sustains at {a}")
            events.append(PlannedSustain(uid, kind, a, b, slot))
            ends[slot] = b
            span = range(a, b + 1)
            other.difference_update(span)
            other.update(corrections.intersection(span))
        if any(t < 0 or t >= kwargs["num_ticks"] for t in other):
            raise ValueError("Out of bounds onset")
        counts = np.zeros(kwargs["num_ticks"], np.int8)
        for e in events:
            counts[e.start_tick : e.end_tick] += 1
        for a, b in kwargs.get("invalid", ()):
            other.difference_update(range(a, b))
        return cls(
            events=tuple(events), other_onsets=tuple(sorted(t for t in other if counts[t] < 2)), **kwargs
        )

    def valid_end_mask(self, start_tick: int) -> np.ndarray:
        """Mask endpoint loss through the first contaminated boundary, without splicing audio."""
        if not 0 <= start_tick < self.num_ticks:
            raise ValueError(f"Start tick outside song: {start_tick}")
        stop = min((a for a, b in self.invalid if b > start_tick), default=self.num_ticks)
        valid = np.zeros(self.num_ticks, bool)
        valid[start_tick + 1 : stop] = True
        return valid

    def arc_only(self):
        # Every removed Hold start becomes an independent Charter onset.
        heads = {e.start_tick for e in self.events if e.kind == "hold"}
        return replace(
            self,
            events=tuple(e for e in self.events if e.kind == "arc"),
            other_onsets=tuple(sorted(heads.union(self.other_onsets))),
        )

    def mirror(self):
        return self  # Colors and lanes only exist on bound carries.

    def window(self, start_tick, end_tick, bindings=None):
        if not 0 <= start_tick < end_tick <= self.num_ticks:
            raise ValueError("Window outside song")
        events = tuple(e for e in self.events if e.start_tick < end_tick and e.end_tick >= start_tick)
        carry = tuple(
            SustainCarry(e, start_tick, **(bindings or {}).get(e.id, {}))
            for e in events
            if e.start_tick < start_tick
        )
        n = end_tick - start_tick
        channels = np.zeros((6, n), dtype=np.int8)
        for e in events:
            s, f, a = channels[:3] if e.kind == "arc" else channels[3:]
            if e.start_tick >= start_tick:
                s[e.start_tick - start_tick] += 1
            if e.end_tick < end_tick:
                f[e.end_tick - start_tick] += 1
            a[max(0, e.start_tick - start_tick) : e.end_tick - start_tick] += 1
        other = np.zeros(n, bool)
        other[[t - start_tick for t in self.other_onsets if start_tick <= t < end_tick]] = True
        hard = (channels[0] + channels[3] > 0) | other
        valid = np.ones(n, bool)
        for a, b in self.invalid:
            if a < end_tick and b > start_tick:
                valid[max(0, a - start_tick) : b - start_tick] = False
        for arr in (channels, other, hard, valid):
            arr.flags.writeable = False
        return WindowSustainView(start_tick, end_tick, events, carry, *channels, other, hard, valid)

    def window_features(
        self,
        start_bar: int,
        num_bars: int,
        left: int = 2,
        right: int = 2,
        raw_onset_scores: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build (total_ticks, 17) float32 conditioning features for V4 models.

        Layout per tick:
          0..2:  S_arc, E_arc, A_arc
          3..5:  S_hold, E_hold, A_hold
          6:     valid (1 inside song & non-masked region, 0 otherwise)
          7:     other_onset
          8:     raw_onset_score (from Rhythm V3 cache when supplied, else 0)
          9..12: slot 0 [is_arc, is_hold, log1p(elapsed_beats), log1p(remaining_beats)]
          13..16: slot 1 [is_arc, is_hold, log1p(elapsed_beats), log1p(remaining_beats)]
        """
        lo = (start_bar - left) * 96
        hi = (start_bar + num_bars + right) * 96
        total = hi - lo
        feat = np.zeros((total, SUSTAIN_FEATURE_DIM), dtype=np.float32)

        vis_lo = max(0, lo)
        vis_hi = min(self.num_ticks, hi)
        if vis_lo >= vis_hi:
            return feat

        view = self.window(vis_lo, vis_hi)
        dst = slice(vis_lo - lo, vis_hi - lo)
        feat[dst, 0] = view.S_arc
        feat[dst, 1] = view.E_arc
        feat[dst, 2] = view.A_arc
        feat[dst, 3] = view.S_hold
        feat[dst, 4] = view.E_hold
        feat[dst, 5] = view.A_hold
        feat[dst, 6] = view.valid.astype(np.float32)
        feat[dst, 7] = view.other_onset.astype(np.float32)
        if raw_onset_scores is not None:
            if len(raw_onset_scores) != self.num_ticks:
                raise ValueError(
                    f"raw_onset_scores length {len(raw_onset_scores)} != num_ticks {self.num_ticks}"
                )
            feat[dst, 8] = raw_onset_scores[vis_lo:vis_hi].astype(np.float32) * feat[dst, 6]

        # Populate anonymous slot elapsed/remaining channels.
        # First pass fills tail ticks (end_tick) so exact release ticks retain elapsed duration;
        # second pass fills half-open active spans [start_tick, end_tick), taking priority on
        # same-tick handoffs where one sustain ends and another starts in the same slot.
        for e in view.events:
            base = 9 + e.slot * 4
            kind_col = base if e.kind == "arc" else base + 1
            if vis_lo <= e.end_tick < vis_hi:
                idx = e.end_tick - lo
                feat[idx, kind_col] = 1.0
                feat[idx, base + 2] = np.log1p((e.end_tick - e.start_tick) / 24.0)
                feat[idx, base + 3] = 0.0
        for e in view.events:
            base = 9 + e.slot * 4
            kind_col = base if e.kind == "arc" else base + 1
            a = max(vis_lo, e.start_tick)
            b = min(vis_hi, e.end_tick)
            if a >= b:
                continue
            ticks = np.arange(a, b, dtype=np.float32)
            sl = slice(a - lo, b - lo)
            feat[sl, base : base + 2] = 0.0
            feat[sl, kind_col] = 1.0
            feat[sl, base + 2] = np.log1p((ticks - e.start_tick) / 24.0)
            feat[sl, base + 3] = np.log1p((e.end_tick - ticks) / 24.0)

        # Mask out invalid ticks strictly
        feat[dst] *= feat[dst, 6:7]
        return feat

    def save(self, path: Path):
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, allow_nan=False), encoding="utf8")

    @classmethod
    def load(cls, path: Path):
        d = json.loads(path.read_text(encoding="utf8"))
        d["events"] = tuple(PlannedSustain(**e) for e in d["events"])
        d["other_onsets"] = tuple(d["other_onsets"])
        d["invalid"] = tuple(map(tuple, d["invalid"]))
        return cls(**d)
