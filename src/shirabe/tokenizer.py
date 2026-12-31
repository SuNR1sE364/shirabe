"""Beat-aligned discrete event tokenizer & .aff detokenizer for Arcaea charts."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

from .aff_parser import AffChart, ArcEvent, HoldEvent, TapEvent, interpolate_arc, serialize_aff
from .beat_grid import BeatGrid
from .arc_combo import export_hold
from .cleaner import (
    CleanArcSegment,
    CleanArcTap,
    CleanChart,
    CleanHold,
    CleanTap,
    is_arc_connected,
)

EASINGS = ("s", "si", "so", "b", "sisi", "siso", "sosi", "soso")


@dataclass(frozen=True)
class TokenizerConfig:
    ticks_per_beat: int = 24
    beats_per_bar: int = 4
    x_min: float = -0.50
    x_max: float = 1.50
    x_step_denom: int = 24  # step = 1/24; 49 bins on [-0.50, 1.50], exact symmetry around 0.50
    y_min: float = -0.20
    y_max: float = 1.65
    y_step: float = 0.05    # 38 bins on [-0.20, 1.65]
    const_min_tenths: int = 10   # 1.0
    const_max_tenths: int = 125  # 12.5

    @property
    def ticks_per_bar(self) -> int:
        return self.ticks_per_beat * self.beats_per_bar

    @property
    def num_x_bins(self) -> int:
        return int(round((self.x_max - self.x_min) * self.x_step_denom)) + 1

    @property
    def num_y_bins(self) -> int:
        return int(round((self.y_max - self.y_min) / self.y_step)) + 1


class ArcaeaTokenizer:
    """Strictly causal, bar-aligned discrete event tokenizer for Arcaea gameplay charts."""

    def __init__(self, config: TokenizerConfig | None = None):
        self.cfg = config or TokenizerConfig()
        self.id_to_token: list[str] = []
        self.token_to_id: dict[str, int] = {}
        self._build_vocab()

    def _add(self, tok: str) -> None:
        if tok in self.token_to_id:
            raise ValueError(f"Duplicate token in vocabulary: {tok!r}")
        self.token_to_id[tok] = len(self.id_to_token)
        self.id_to_token.append(tok)

    def _build_vocab(self) -> None:
        # Special tokens
        for tok in ("PAD", "BOS", "EOS", "BAR", "CONST_UNK"):
            self._add(tok)

        # Chart constant conditioning tokens (0.1 precision)
        for c in range(self.cfg.const_min_tenths, self.cfg.const_max_tenths + 1):
            self._add(f"CONST_{c}")

        # Within-bar tick position tokens
        for p in range(self.cfg.ticks_per_bar):
            self._add(f"POS_{p}")

        # Ground notes
        for lane in (1, 2, 3, 4):
            self._add(f"TAP_{lane}")
        for lane in (1, 2, 3, 4):
            self._add(f"HOLD_START_{lane}")
        for lane in (1, 2, 3, 4):
            self._add(f"HOLD_END_{lane}")

        # Sky notes & playable arcs (0=blue, 1=red)
        self._add("ARCTAP")
        for color in (0, 1):
            self._add(f"ARC_START_{color}")
            self._add(f"ARC_MOVE_{color}")
            self._add(f"ARC_END_{color}")

        # Easing types
        for e in EASINGS:
            self._add(f"EASE_{e}")

        # Quantized coordinates
        for i in range(self.cfg.num_x_bins):
            self._add(f"X_{i}")
        for i in range(self.cfg.num_y_bins):
            self._add(f"Y_{i}")

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def quantize_x(self, x: float) -> int:
        raw = round((x - self.cfg.x_min) * self.cfg.x_step_denom)
        return max(0, min(self.cfg.num_x_bins - 1, raw))

    def dequantize_x(self, idx: int) -> float:
        return self.cfg.x_min + idx / self.cfg.x_step_denom

    def quantize_y(self, y: float) -> int:
        raw = round((y - self.cfg.y_min) / self.cfg.y_step)
        return max(0, min(self.cfg.num_y_bins - 1, raw))

    def dequantize_y(self, idx: int) -> float:
        return self.cfg.y_min + idx * self.cfg.y_step

    def constant_token(self, chart_constant: float | None) -> str:
        if chart_constant is None:
            return "CONST_UNK"
        tenths = int(round(chart_constant * 10))
        tenths = max(self.cfg.const_min_tenths, min(self.cfg.const_max_tenths, tenths))
        return f"CONST_{tenths}"

    def _ms_to_tick(self, grid: BeatGrid, t_ms: int, tick_shift: int) -> int:
        beat = grid.ms_to_beat(float(t_ms))
        return int(round(beat * self.cfg.ticks_per_beat)) + tick_shift

    def _tick_to_ms(self, grid: BeatGrid, tick: int, tick_shift: int) -> int:
        beat = (tick - tick_shift) / self.cfg.ticks_per_beat
        return int(round(grid.beat_to_ms(beat)))

    def compute_tick_shift(self, chart: CleanChart, grid: BeatGrid) -> int:
        """Compute bar-aligned non-negative tick shift so all chart events have tick >= 0."""
        times = chart.all_event_times()
        if not times:
            return 0
        min_tick = min(int(round(grid.ms_to_beat(float(t)) * self.cfg.ticks_per_beat)) for t in times)
        if min_tick >= 0:
            return 0
        # Shift forward by whole bars to preserve bar phase
        bars_needed = int(math.ceil(-min_tick / self.cfg.ticks_per_bar))
        return bars_needed * self.cfg.ticks_per_bar

    def encode(
        self,
        chart: CleanChart,
        grid: BeatGrid,
        chart_constant: float | None = None,
    ) -> tuple[list[int], int]:
        """Encode CleanChart into (token_ids, tick_shift)."""
        tick_shift = self.compute_tick_shift(chart, grid)
        # Collect scheduled events: (tick, priority, token_names)
        # Priority ordering at identical tick ensures strictly valid state transitions:
        # 0: HOLD_END (release holds before starting new ones)
        # 1: ARC_MOVE / ARC_END for continuing/finishing segments
        # 2: ARC_START (+ optional same-tick snap ARC_MOVE / ARC_END)
        # 3: TAP
        # 4: HOLD_START
        # 5: ARCTAP
        scheduled: list[tuple[int, int, int, list[str]]] = []
        seq_order = 0

        def push(tick: int, priority: int, toks: list[str]) -> None:
            nonlocal seq_order
            scheduled.append((tick, priority, seq_order, toks))
            seq_order += 1

        # Ground taps (canonical lane order)
        for tap in sorted(chart.taps, key=lambda t: (t.time, t.lane)):
            tk = self._ms_to_tick(grid, tap.time, tick_shift)
            push(tk, 3, [f"TAP_{tap.lane}"])

        # Ground holds (enforce monotonic non-overlapping ticks per lane)
        prev_hold_end_tick: dict[int, int] = {}
        for hold in sorted(chart.holds, key=lambda h: (h.start, h.lane, h.end)):
            tk_s = self._ms_to_tick(grid, hold.start, tick_shift)
            if hold.lane in prev_hold_end_tick:
                tk_s = max(tk_s, prev_hold_end_tick[hold.lane])
            tk_e = max(tk_s + 1, self._ms_to_tick(grid, hold.end, tick_shift))
            prev_hold_end_tick[hold.lane] = tk_e
            push(tk_s, 4, [f"HOLD_START_{hold.lane}"])
            push(tk_e, 0, [f"HOLD_END_{hold.lane}"])

        # Sky arctaps (canonical x, y order)
        for at in sorted(
            chart.arctaps,
            key=lambda a: (a.time, self.quantize_x(a.x), self.quantize_y(a.y)),
        ):
            tk = self._ms_to_tick(grid, at.time, tick_shift)
            push(tk, 5, ["ARCTAP", f"X_{self.quantize_x(at.x)}", f"Y_{self.quantize_y(at.y)}"])

        # Playable arcs: chain per color into continuous curves
        for color in (0, 1):
            segs = sorted(
                (s for s in chart.arc_segments if s.color == color),
                key=lambda s: (s.start, s.end),
            )
            chains: list[list[CleanArcSegment]] = []
            for seg in segs:
                if chains and is_arc_connected(chains[-1][-1], seg):
                    chains[-1].append(seg)
                else:
                    chains.append([seg])

            prev_chain_end_tk = -10**9
            for chain in chains:
                first = chain[0]
                tk_start = max(prev_chain_end_tk, self._ms_to_tick(grid, first.start, tick_shift))
                x1_b = self.quantize_x(first.x1)
                y1_b = self.quantize_y(first.y1)

                # Enforce non-decreasing ticks along the chain
                chain_ticks: list[int] = []
                cur_max_tk = tk_start
                for s in chain:
                    t_end = max(cur_max_tk, self._ms_to_tick(grid, s.end, tick_shift))
                    chain_ticks.append(t_end)
                    cur_max_tk = t_end
                prev_chain_end_tk = chain_ticks[-1]

                # If the entire chain happens at a single tick (e.g. standalone vertical snap),
                # emit START -> MOVE... -> END atomically at priority 2 so ordering never scrambles.
                if chain_ticks[-1] == tk_start:
                    toks = [f"ARC_START_{color}", f"X_{x1_b}", f"Y_{y1_b}"]
                    for seg in chain:
                        toks.extend([
                            f"ARC_MOVE_{color}",
                            f"EASE_{seg.easing}",
                            f"X_{self.quantize_x(seg.x2)}",
                            f"Y_{self.quantize_y(seg.y2)}",
                        ])
                    toks.append(f"ARC_END_{color}")
                    push(tk_start, 2, toks)
                    continue

                # General multi-tick chain:
                # Emit START at tk_start (priority 2, AFTER any prior chain's MOVE/END at priority 1).
                # Any initial zero-tick snaps at tk_start ride right behind START at priority 2.
                start_toks = [f"ARC_START_{color}", f"X_{x1_b}", f"Y_{y1_b}"]
                idx = 0
                while idx < len(chain) and chain_ticks[idx] == tk_start:
                    seg = chain[idx]
                    start_toks.extend([
                        f"ARC_MOVE_{color}",
                        f"EASE_{seg.easing}",
                        f"X_{self.quantize_x(seg.x2)}",
                        f"Y_{self.quantize_y(seg.y2)}",
                    ])
                    idx += 1
                push(tk_start, 2, start_toks)

                # Remaining segments end at ticks > tk_start; group consecutive moves sharing a tick
                while idx < len(chain):
                    cur_tk = chain_ticks[idx]
                    move_toks: list[str] = []
                    while idx < len(chain) and chain_ticks[idx] == cur_tk:
                        seg = chain[idx]
                        move_toks.extend([
                            f"ARC_MOVE_{color}",
                            f"EASE_{seg.easing}",
                            f"X_{self.quantize_x(seg.x2)}",
                            f"Y_{self.quantize_y(seg.y2)}",
                        ])
                        idx += 1
                    if idx == len(chain):
                        move_toks.append(f"ARC_END_{color}")
                    push(cur_tk, 1, move_toks)

        scheduled.sort(key=lambda item: (item[0], item[1], item[2]))

        tokens: list[str] = ["BOS", self.constant_token(chart_constant)]
        if not scheduled:
            tokens.append("EOS")
            return [self.token_to_id[t] for t in tokens], tick_shift

        max_bar = scheduled[-1][0] // self.cfg.ticks_per_bar
        ev_idx = 0
        n_ev = len(scheduled)
        tpb = self.cfg.ticks_per_bar

        for bar in range(max_bar + 1):
            tokens.append("BAR")
            bar_start = bar * tpb
            bar_end = bar_start + tpb
            last_pos = -1
            while ev_idx < n_ev and scheduled[ev_idx][0] < bar_end:
                tk, _, _, ev_toks = scheduled[ev_idx]
                pos = tk - bar_start
                if pos != last_pos:
                    tokens.append(f"POS_{pos}")
                    last_pos = pos
                tokens.extend(ev_toks)
                ev_idx += 1

        tokens.append("EOS")
        return [self.token_to_id[t] for t in tokens], tick_shift

    def _mirror_single_token(self, tok: str) -> str:
        max_x = self.cfg.num_x_bins - 1
        if tok.startswith("TAP_"):
            return f"TAP_{5 - int(tok.split('_')[1])}"
        if tok.startswith("HOLD_START_"):
            return f"HOLD_START_{5 - int(tok.split('_')[2])}"
        if tok.startswith("HOLD_END_"):
            return f"HOLD_END_{5 - int(tok.split('_')[2])}"
        if tok.startswith("ARC_START_"):
            return f"ARC_START_{1 - int(tok.split('_')[2])}"
        if tok.startswith("ARC_MOVE_"):
            return f"ARC_MOVE_{1 - int(tok.split('_')[2])}"
        if tok.startswith("ARC_END_"):
            return f"ARC_END_{1 - int(tok.split('_')[2])}"
        if tok.startswith("X_"):
            return f"X_{max_x - int(tok.split('_')[1])}"
        return tok

    def mirror_token_ids(self, token_ids: Sequence[int]) -> list[int]:
        """Exact token-space horizontal mirror with canonical intra-tick re-sorting."""
        toks = [self._mirror_single_token(self.id_to_token[tid]) for tid in token_ids]
        out: list[str] = []
        i = 0
        n = len(toks)

        def canonicalize_pos_block(block: list[str]) -> list[str]:
            # Parse atomic intra-tick units and sort into canonical encode() order:
            # 0: HOLD_END (lane asc)
            # 1: ARC_MOVE/END for incoming segments (color asc)
            # 2: ARC_START (+ attached same-tick snap MOVE/END) (color asc)
            # 3: TAP (lane asc)
            # 4: HOLD_START (lane asc)
            # 5: ARCTAP (x asc, y asc)
            units: list[tuple[tuple[int, int, int], list[str]]] = []
            j = 0
            m = len(block)
            while j < m:
                t = block[j]
                if t.startswith("HOLD_END_"):
                    lane = int(t.split("_")[2])
                    units.append(((0, lane, 0), [t]))
                    j += 1
                elif t.startswith("ARC_MOVE_"):
                    c = int(t.split("_")[2])
                    chunk = block[j : j + 4]
                    j += 4
                    while j < m and block[j] == f"ARC_MOVE_{c}":
                        chunk.extend(block[j : j + 4])
                        j += 4
                    if j < m and block[j] == f"ARC_END_{c}":
                        chunk.append(block[j])
                        j += 1
                    units.append(((1, c, 0), chunk))
                elif t.startswith("ARC_START_"):
                    c = int(t.split("_")[2])
                    chunk = block[j : j + 3]
                    j += 3
                    while j < m and block[j] == f"ARC_MOVE_{c}":
                        chunk.extend(block[j : j + 4])
                        j += 4
                    if j < m and block[j] == f"ARC_END_{c}":
                        chunk.append(block[j])
                        j += 1
                    units.append(((2, c, 0), chunk))
                elif t.startswith("TAP_"):
                    lane = int(t.split("_")[1])
                    units.append(((3, lane, 0), [t]))
                    j += 1
                elif t.startswith("HOLD_START_"):
                    lane = int(t.split("_")[2])
                    units.append(((4, lane, 0), [t]))
                    j += 1
                elif t == "ARCTAP":
                    xi = int(block[j + 1].split("_")[1])
                    yi = int(block[j + 2].split("_")[1])
                    units.append(((5, xi, yi), block[j : j + 3]))
                    j += 3
                else:
                    units.append(((9, j, 0), [t]))
                    j += 1
            units.sort(key=lambda u: u[0])
            res: list[str] = []
            for _, chunk in units:
                res.extend(chunk)
            return res

        while i < n:
            t = toks[i]
            out.append(t)
            i += 1
            if t.startswith("POS_"):
                start = i
                while i < n and not (
                    toks[i].startswith("POS_") or toks[i] in ("BAR", "EOS", "PAD")
                ):
                    i += 1
                if i > start:
                    out.extend(canonicalize_pos_block(toks[start:i]))

        return [self.token_to_id[t] for t in out]

    def decode(
        self,
        token_ids: Sequence[int],
        grid: BeatGrid,
        tick_shift: int = 0,
        audio_offset: int = 0,
    ) -> CleanChart:
        """Decode token sequence back into a CleanChart."""
        # WindowVocab appends STRUCT after the 350 legacy tokens.
        toks = [self.id_to_token[i] for i in token_ids if not 350 <= i < 357]
        taps: list[CleanTap] = []
        holds: list[CleanHold] = []
        arctaps: list[CleanArcTap] = []
        arc_segments: list[CleanArcSegment] = []

        active_holds: dict[int, int] = {}  # lane -> start_tick
        # color -> (last_tick, last_x, last_y)
        active_arcs: dict[int, tuple[int, float, float]] = {}

        bar = -1
        pos = 0
        tpb = self.cfg.ticks_per_bar
        i = 0
        n = len(toks)

        def cur_tick() -> int:
            return max(0, bar) * tpb + pos

        def read_x(idx: int) -> tuple[float, int]:
            if idx >= n or not toks[idx].startswith("X_"):
                raise ValueError(f"Expected X_* token at index {idx}, got {toks[idx] if idx < n else 'EOF'}")
            return self.dequantize_x(int(toks[idx].split("_")[1])), idx + 1

        def read_y(idx: int) -> tuple[float, int]:
            if idx >= n or not toks[idx].startswith("Y_"):
                raise ValueError(f"Expected Y_* token at index {idx}, got {toks[idx] if idx < n else 'EOF'}")
            return self.dequantize_y(int(toks[idx].split("_")[1])), idx + 1

        while i < n:
            tok = toks[i]
            i += 1
            if tok in ("PAD", "BOS", "CONST_UNK") or tok.startswith("CONST_"):
                continue
            if tok == "EOS":
                break
            if tok == "BAR":
                bar += 1
                pos = 0
                continue
            if tok.startswith("POS_"):
                pos = int(tok.split("_")[1])
                continue
            if tok.startswith("TAP_"):
                lane = int(tok.split("_")[1])
                taps.append(CleanTap(time=self._tick_to_ms(grid, cur_tick(), tick_shift), lane=lane))
                continue
            if tok.startswith("HOLD_START_"):
                lane = int(tok.split("_")[2])
                active_holds[lane] = cur_tick()
                continue
            if tok.startswith("HOLD_END_"):
                lane = int(tok.split("_")[2])
                if lane in active_holds:
                    s_tk = active_holds.pop(lane)
                    e_tk = cur_tick()
                    s_ms = self._tick_to_ms(grid, s_tk, tick_shift)
                    e_ms = self._tick_to_ms(grid, e_tk, tick_shift)
                    if e_ms > s_ms:
                        holds.append(CleanHold(start=s_ms, end=e_ms, lane=lane))
                continue
            if tok == "ARCTAP":
                x, i = read_x(i)
                y, i = read_y(i)
                arctaps.append(
                    CleanArcTap(time=self._tick_to_ms(grid, cur_tick(), tick_shift), x=x, y=y)
                )
                continue
            if tok.startswith("ARC_START_"):
                color = int(tok.split("_")[2])
                x, i = read_x(i)
                y, i = read_y(i)
                active_arcs[color] = (cur_tick(), x, y)
                continue
            if tok.startswith("ARC_MOVE_"):
                color = int(tok.split("_")[2])
                if i >= n or not toks[i].startswith("EASE_"):
                    raise ValueError(f"Expected EASE_* after {tok} at index {i}")
                easing = toks[i].split("_", 1)[1]
                i += 1
                x2, i = read_x(i)
                y2, i = read_y(i)
                if color in active_arcs:
                    prev_tk, x1, y1 = active_arcs[color]
                    now_tk = cur_tick()
                    t1_ms = self._tick_to_ms(grid, prev_tk, tick_shift)
                    t2_ms = self._tick_to_ms(grid, now_tk, tick_shift)
                    if t2_ms < t1_ms:
                        t2_ms = t1_ms
                    arc_segments.append(
                        CleanArcSegment(
                            start=t1_ms,
                            end=t2_ms,
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            easing=easing,
                            color=color,
                        )
                    )
                    active_arcs[color] = (now_tk, x2, y2)
                continue
            if tok.startswith("ARC_END_"):
                color = int(tok.split("_")[2])
                active_arcs.pop(color, None)
                continue

            raise ValueError(f"Unexpected token during decode: {tok!r}")

        return CleanChart(
            audio_offset=audio_offset,
            taps=taps,
            holds=holds,
            arctaps=arctaps,
            arc_segments=arc_segments,
        )


def merge_stationary_arc_segments(
    segments: Sequence[CleanArcSegment],
    grid: BeatGrid | None = None,
) -> list[CleanArcSegment]:
    """Merge consecutive same-color zero-displacement playable arc segments into single segments.

    Eliminates redundant stationary fragments (e.g. repeated 200ms `b` arcs stuck at identical (x, y))
    while preserving moving arcs, 0ms vertical/horizontal snaps, combo counts on high-BPM (<3I) chains,
    anti-jitter alternating-snap patterns, and gaps between separate chains.
    """
    from .arc_combo import generate_arc_judge_points

    by_color: dict[int, list[CleanArcSegment]] = {}
    for seg in segments:
        by_color.setdefault(seg.color, []).append(seg)

    merged_all: list[CleanArcSegment] = []
    for color in sorted(by_color.keys()):
        segs = sorted(by_color[color], key=lambda s: (s.start, s.end))
        out: list[CleanArcSegment] = []
        for idx, seg in enumerate(segs):
            is_stat = (
                seg.end > seg.start
                and abs(seg.x2 - seg.x1) < 1e-4
                and abs(seg.y2 - seg.y1) < 1e-4
            )
            if out and is_stat:
                prev = out[-1]
                prev_stat = (
                    prev.end > prev.start
                    and abs(prev.x2 - prev.x1) < 1e-4
                    and abs(prev.y2 - prev.y1) < 1e-4
                )
                if (
                    prev_stat
                    and abs(seg.start - prev.end) <= 2
                    and abs(seg.x1 - prev.x2) < 1e-4
                    and abs(seg.y1 - prev.y2) < 1e-4
                ):
                    # Preserve 2-segment chains whose merged single segment would downgrade to 1-Combo (e.g. BPM>=255 2-beat).
                    prev_is_head = (
                        len(out) == 1
                        or abs(prev.start - out[-2].end) > 9
                        or abs(prev.x1 - out[-2].x2) >= 0.1
                        or abs(prev.y1 - out[-2].y2) >= 1e-6
                    )
                    next_seg = segs[idx + 1] if (idx + 1) < len(segs) else None
                    next_connected = (
                        next_seg is not None
                        and abs(next_seg.start - seg.end) <= 9
                        and abs(next_seg.x1 - seg.x2) < 0.1
                        and abs(next_seg.y1 - seg.y2) < 1e-6
                    )
                    would_downgrade = False
                    if grid is not None and prev_is_head and not next_connected:
                        bpm = _bpm_at_ms(grid, float(prev.start))
                        pts = generate_arc_judge_points(
                            prev.start,
                            seg.end,
                            is_void=False,
                            no_input=False,
                            is_connected=False,
                            has_solid_next=False,
                            bpm=bpm,
                        )
                        would_downgrade = sum(k for _, k in pts) < 2
                    # Preserve [snap, run, run, snap] separation so merging never introduces ArcDensityFault zigzag.
                    between_snaps = (
                        len(out) >= 2
                        and out[-2].start == out[-2].end
                        and next_seg is not None
                        and next_seg.start == next_seg.end
                    )
                    if not would_downgrade and not between_snaps:
                        out[-1] = CleanArcSegment(
                            start=prev.start,
                            end=seg.end,
                            x1=prev.x1,
                            y1=prev.y1,
                            x2=seg.x2,
                            y2=seg.y2,
                            easing="s",
                            color=color,
                        )
                        continue
            out.append(seg)
        merged_all.extend(out)
    merged_all.sort(key=lambda s: (s.start, s.end, s.color))
    return merged_all


def _split_playable_arcs_at_timings(
    segments: Sequence[CleanArcSegment],
    timing_times_ms: Sequence[int],
) -> list[CleanArcSegment]:
    """Split playable arc segments that strictly straddle main timing() transitions.

    Uses exact Arcaea easing interpolation at each transition timestamp so split segments
    remain geometrically continuous with zero CrossTimingFault warnings.
    """
    if not timing_times_ms:
        return list(segments)
    sorted_ts = sorted({int(t) for t in timing_times_ms if int(t) > 0})
    if not sorted_ts:
        return list(segments)

    out: list[CleanArcSegment] = []
    for seg in segments:
        if seg.end <= seg.start:
            out.append(seg)
            continue
        cuts = [tt for tt in sorted_ts if seg.start + 1 < tt < seg.end - 1]
        if not cuts:
            out.append(seg)
            continue
        ref_arc = ArcEvent(
            start=seg.start,
            end=seg.end,
            x1=seg.x1,
            x2=seg.x2,
            easing=seg.easing,
            y1=seg.y1,
            y2=seg.y2,
            color=seg.color,
            fx="none",
            is_skyline=False,
            skyline_raw="false",
            arctaps=(),
        )
        pts: list[tuple[int, float, float]] = [(seg.start, seg.x1, seg.y1)]
        for tt in cuts:
            mx, my = interpolate_arc(ref_arc, float(tt))
            pts.append((tt, round(mx, 2), round(my, 2)))
        pts.append((seg.end, seg.x2, seg.y2))
        sub_ease = "s" if seg.easing == "s" else "s"
        for idx in range(len(pts) - 1):
            t1, x1, y1 = pts[idx]
            t2, x2, y2 = pts[idx + 1]
            if t2 > t1:
                out.append(
                    CleanArcSegment(
                        start=t1,
                        end=t2,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        easing=sub_ease,
                        color=seg.color,
                    )
                )
    return out


def _bpm_at_ms(grid: BeatGrid, t_ms: float) -> float:
    seg = grid.segments[0]
    for cand in grid.segments[1:]:
        if t_ms >= cand.start_ms:
            seg = cand
        else:
            break
    return float(seg.bpm)


def _build_lead_in_traces(
    playable_arcs: Sequence[ArcEvent],
    grid: BeatGrid,
    min_chain_gap_ms: int = 50,
    max_chain_gap_ms: int = 1500,
) -> list[ArcEvent]:
    """Generate clean decorative lead-in skylines (skyline=true, no arctaps) for non-default arc heads.

    Follows Arcaea charting conventions:
      - Blue default start: (0.00, 1.00); Red default start: (1.00, 1.00).
      - Any independent playable arc head starting away from its default origin receives
        a concise lead-in trace from the preceding same-color arc tail (when close) or from
        its default origin one beat earlier.
    """
    traces: list[ArcEvent] = []
    for color in (0, 1):
        segs = sorted(
            (a for a in playable_arcs if (not a.is_skyline) and a.color == color),
            key=lambda a: (a.start, a.end),
        )
        def_x, def_y = (0.0, 1.0) if color == 0 else (1.0, 1.0)
        for i, seg in enumerate(segs):
            if seg.start <= 0:
                continue
            prev = segs[i - 1] if i > 0 else None
            is_connected = (
                prev is not None
                and abs(seg.start - prev.end) <= 2
                and math.hypot(seg.x1 - prev.x2, seg.y1 - prev.y2) < 0.05
            )
            if is_connected:
                continue
            # Check if starting at default origin
            if math.hypot(seg.x1 - def_x, seg.y1 - def_y) <= 0.05:
                continue

            if (
                prev is not None
                and min_chain_gap_ms <= (seg.start - prev.end) <= max_chain_gap_ms
            ):
                t_start = prev.end
                sx, sy = prev.x2, prev.y2
            else:
                beat_ms = int(round(60000.0 / max(_bpm_at_ms(grid, float(seg.start)), 60.0)))
                lead_dur = max(100, min(400, beat_ms))
                t_start = max(0, seg.start - lead_dur)
                sx, sy = def_x, def_y

            if t_start < seg.start:
                traces.append(
                    ArcEvent(
                        start=t_start,
                        end=seg.start,
                        x1=sx,
                        x2=seg.x1,
                        easing="s",
                        y1=sy,
                        y2=seg.y1,
                        color=0,
                        fx="none",
                        is_skyline=True,
                        skyline_raw="true",
                        arctaps=(),
                    )
                )
    return traces


def _is_collinear_arctap_chain(
    points: Sequence[CleanArcTap],
    tol: float = 1.5e-3,
) -> bool:
    """Return True if all CleanArcTap points lie on the linear interpolation between first and last."""
    if len(points) <= 2:
        return True
    first = points[0]
    last = points[-1]
    dt = float(last.time - first.time)
    if dt <= 0.0:
        return False
    for pt in points[1:-1]:
        p = float(pt.time - first.time) / dt
        ex = first.x + (last.x - first.x) * p
        ey = first.y + (last.y - first.y) * p
        if abs(pt.x - ex) > tol or abs(pt.y - ey) > tol:
            return False
    return True


def clean_chart_to_aff(
    chart: CleanChart,
    grid: BeatGrid,
    max_skyline_link_ms: int = 500,
    merge_stationary_arcs: bool = True,
    add_lead_in_traces: bool = True,
    split_cross_timing: bool = True,
    max_chart_ms: int | None = None,
) -> AffChart:
    """Compile a CleanChart + BeatGrid into a valid playable AffChart (.aff).

    Engineering upgrades (Milestone 0):
      - Merges consecutive zero-displacement stationary playable arc fragments.
      - Splits playable arcs that cross main timing() boundaries cleanly via interpolation.
      - Optionally adds concise lead-in skylines for non-default playable arc heads.
      - Merges collinear sequential single ArcTaps onto shared multi-tap skylines, avoiding
        excessive 1ms stub skylines while guaranteeing exact ArcTap coordinates and zero
        CrossTimingFault / AudioOutOfBoundsFault regressions.
    """
    aff_timings = grid.to_aff_timings()
    main_timing_times = [t.time for t in aff_timings if t.group_id == 0 and t.time > 0]

    holds = []
    for h in chart.holds:
        start, end, _ = export_hold(h.start, h.end, grid)
        if end > max(0, h.end):
            if any(t.lane == h.lane and start <= t.time <= end for t in chart.taps) or any(
                o is not h and o.lane == h.lane and o.start <= end and o.end >= start for o in chart.holds
            ):
                raise ValueError(f"3I correction causes TileHoldFault/TileTapHoldFault: {h} -> {end}")
            if max_chart_ms is not None and end > max_chart_ms:
                raise ValueError(f"3I correction exceeds audio boundary: {h} -> {end}")
        holds.append(HoldEvent(start, end, h.lane))
    aff = AffChart(
        audio_offset=chart.audio_offset,
        timings=aff_timings,
        taps=[TapEvent(time=max(0, t.time), lane=t.lane) for t in chart.taps],
        holds=holds,
    )

    # 1. Playable arcs: merge redundant stationary fragments & split across timing transitions
    arc_segs = [replace(a, start=max(0, a.start), end=max(0, a.end)) for a in chart.arc_segments]
    if merge_stationary_arcs:
        arc_segs = merge_stationary_arc_segments(arc_segs, grid=grid)
    if split_cross_timing and main_timing_times:
        arc_segs = _split_playable_arcs_at_timings(arc_segs, main_timing_times)

    playable_arc_events: list[ArcEvent] = []
    for seg in arc_segs:
        if seg.end == seg.start and math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1) < 1e-4:
            continue
        ev = ArcEvent(
            start=seg.start,
            end=seg.end,
            x1=seg.x1,
            x2=seg.x2,
            easing=seg.easing,
            y1=seg.y1,
            y2=seg.y2,
            color=seg.color,
            fx="none",
            is_skyline=False,
            skyline_raw="false",
            arctaps=(),
        )
        playable_arc_events.append(ev)
        aff.arcs.append(ev)

    # 2. Lead-in traces for non-default playable arc heads
    if add_lead_in_traces and playable_arc_events:
        aff.arcs.extend(_build_lead_in_traces(playable_arc_events, grid))

    # 3. Skylines for ArcTaps: merge collinear single-tap runs into shared multi-tap skylines
    by_time: dict[int, list[CleanArcTap]] = {}
    for at in chart.arctaps:
        by_time.setdefault(max(0, at.time), []).append(replace(at, time=max(0, at.time)))
    sorted_times = sorted(by_time.keys())

    def _crosses_timing(t_start: int, t_end: int) -> bool:
        return any(t_start < tt < t_end for tt in main_timing_times)

    def _emit_stub(at: CleanArcTap) -> None:
        # Avoid exceeding max_chart_ms on boundary timestamps by using [t-1, t] if needed
        if max_chart_ms is not None and at.time >= max_chart_ms and at.time >= 1:
            s_t, e_t = at.time - 1, at.time
        else:
            s_t, e_t = at.time, at.time + 1
        aff.arcs.append(
            ArcEvent(
                start=s_t,
                end=e_t,
                x1=at.x,
                x2=at.x,
                easing="s",
                y1=at.y,
                y2=at.y,
                color=0,
                fx="none",
                is_skyline=True,
                skyline_raw="true",
                arctaps=(at.time,),
            )
        )

    idx = 0
    n_times = len(sorted_times)
    while idx < n_times:
        t = sorted_times[idx]
        group = by_time[t]
        if len(group) > 1:
            for at in group:
                _emit_stub(at)
            idx += 1
            continue

        # Try to greedily extend a collinear single-tap chain
        chain: list[CleanArcTap] = [group[0]]
        j = idx + 1
        while j < n_times:
            t_nxt = sorted_times[j]
            grp_nxt = by_time[t_nxt]
            if len(grp_nxt) != 1:
                break
            if not (0 < t_nxt - chain[-1].time <= max_skyline_link_ms):
                break
            if split_cross_timing and _crosses_timing(chain[0].time, t_nxt):
                break
            cand_chain = chain + [grp_nxt[0]]
            if not _is_collinear_arctap_chain(cand_chain):
                break
            chain = cand_chain
            j += 1

        if len(chain) >= 2:
            first, last = chain[0], chain[-1]
            aff.arcs.append(
                ArcEvent(
                    start=first.time,
                    end=last.time,
                    x1=first.x,
                    x2=last.x,
                    easing="s",
                    y1=first.y,
                    y2=last.y,
                    color=0,
                    fx="none",
                    is_skyline=True,
                    skyline_raw="true",
                    arctaps=tuple(pt.time for pt in chain),
                )
            )
            idx = j
            continue

        # Single tap not collinear with 3+ chain: visually link to next close single tap if valid
        if (
            idx + 1 < n_times
            and len(by_time[sorted_times[idx + 1]]) == 1
            and 0 < sorted_times[idx + 1] - t <= max_skyline_link_ms
            and not (split_cross_timing and _crosses_timing(t, sorted_times[idx + 1]))
        ):
            cur = group[0]
            nxt = by_time[sorted_times[idx + 1]][0]
            aff.arcs.append(
                ArcEvent(
                    start=cur.time,
                    end=nxt.time,
                    x1=cur.x,
                    x2=nxt.x,
                    easing="s",
                    y1=cur.y,
                    y2=nxt.y,
                    color=0,
                    fx="none",
                    is_skyline=True,
                    skyline_raw="true",
                    arctaps=(cur.time,),
                )
            )
        else:
            _emit_stub(group[0])
        idx += 1

    return aff


def clean_chart_to_aff_text(
    chart: CleanChart,
    grid: BeatGrid,
    **kwargs,
) -> str:
    return serialize_aff(clean_chart_to_aff(chart, grid, **kwargs))
