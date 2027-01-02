"""Generic token-sequence parsing shared by STRUCT label computation.

Parses a full-song token sequence into onset events, arc chains, and per-bar
token tuples. Pure chart-structure parsing with no evaluation logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

_TICKS_PER_BAR = 96


def _coarse_x3(x_bin: int) -> int:
    """Mirror-symmetric 3-zone X discretization on 49 bins (0..48, center=24 at x=0.50)."""
    if x_bin <= 20:  # x <= ~0.333
        return 0
    if x_bin >= 28:  # x >= ~0.667
        return 2
    return 1


@dataclass(frozen=True)
class ChartOnsetEvent:
    bar: int
    pos: int
    tick: int
    kind: str  # "TAP" | "HOLD" | "ARCTAP" | "ARC"
    exact_key: tuple[Any, ...]
    exact_mirror_key: tuple[Any, ...]
    coarse_key: tuple[Any, ...]
    coarse_mirror_key: tuple[Any, ...]


@dataclass(frozen=True)
class ParsedArcChain:
    start_bar: int
    end_bar: int
    color: int
    knots: tuple[tuple[int, int, int, str], ...]  # (tick, x_bin, y_bin, ease_in)


@dataclass(frozen=True)
class ParsedChartEvents:
    num_bars: int
    onsets: tuple[ChartOnsetEvent, ...]
    arc_chains: tuple[ParsedArcChain, ...]
    bar_tokens: tuple[tuple[int, ...], ...]  # per-bar token IDs (starting with BAR)
    bar_tokens_mirrored: tuple[tuple[int, ...], ...]


def extract_chart_events(
    token_ids: Sequence[int],
    vocab: "WindowVocab",
    *,
    num_bars: int | None = None,
) -> ParsedChartEvents:
    """Parse a full-song token sequence into onset events, arc chains, and per-bar token tuples."""
    toks = [int(t) for t in token_ids if t not in vocab.struct_ids]
    rev = vocab.id_to_token
    max_x = vocab.tokenizer.cfg.num_x_bins - 1

    onsets: list[ChartOnsetEvent] = []
    arc_chains: list[ParsedArcChain] = []
    bar_lists: list[list[int]] = []

    active_arcs: dict[int, list[tuple[int, int, int, str]]] = {}
    bar = -1
    pos = 0
    i = 0
    n = len(toks)

    while i < n:
        tid = toks[i]
        name = rev[tid]
        if name in ("PAD", "BOS", "EOS", "CONST_UNK") or name.startswith(("CONST_", "BPM_")):
            i += 1
            continue
        if name == "BAR":
            bar += 1
            pos = 0
            bar_lists.append([tid])
            i += 1
            continue
        if bar < 0:
            i += 1
            continue
        if name.startswith("POS_"):
            pos = int(name[4:])
            bar_lists[bar].append(tid)
            i += 1
            continue

        tick = bar * _TICKS_PER_BAR + pos
        if name.startswith("TAP_"):
            lane = int(name[4:])
            bar_lists[bar].append(tid)
            onsets.append(
                ChartOnsetEvent(
                    bar=bar,
                    pos=pos,
                    tick=tick,
                    kind="TAP",
                    exact_key=("TAP", lane),
                    exact_mirror_key=("TAP", 5 - lane),
                    coarse_key=("TAP", 0 if lane <= 2 else 1),
                    coarse_mirror_key=("TAP", 1 if lane <= 2 else 0),
                )
            )
            i += 1
        elif name.startswith("HOLD_START_"):
            lane = int(name[11:])
            bar_lists[bar].append(tid)
            onsets.append(
                ChartOnsetEvent(
                    bar=bar,
                    pos=pos,
                    tick=tick,
                    kind="HOLD",
                    exact_key=("HOLD", lane),
                    exact_mirror_key=("HOLD", 5 - lane),
                    coarse_key=("HOLD", 0 if lane <= 2 else 1),
                    coarse_mirror_key=("HOLD", 1 if lane <= 2 else 0),
                )
            )
            i += 1
        elif name.startswith("HOLD_END_"):
            bar_lists[bar].append(tid)
            i += 1
        elif name == "ARCTAP":
            if i + 2 >= n:
                raise ValueError(f"Truncated ARCTAP at index {i}")
            x_name = rev[toks[i + 1]]
            y_name = rev[toks[i + 2]]
            if not (x_name.startswith("X_") and y_name.startswith("Y_")):
                raise ValueError(f"Malformed ARCTAP coords at {i}: {x_name}, {y_name}")
            xi = int(x_name[2:])
            yi = int(y_name[2:])
            bar_lists[bar].extend(toks[i : i + 3])
            cx = _coarse_x3(xi)
            onsets.append(
                ChartOnsetEvent(
                    bar=bar,
                    pos=pos,
                    tick=tick,
                    kind="ARCTAP",
                    exact_key=("ARCTAP", xi, yi),
                    exact_mirror_key=("ARCTAP", max_x - xi, yi),
                    coarse_key=("ARCTAP", cx),
                    coarse_mirror_key=("ARCTAP", 2 - cx),
                )
            )
            i += 3
        elif name.startswith("ARC_START_"):
            if i + 2 >= n:
                raise ValueError(f"Truncated ARC_START at index {i}")
            c = int(name[10:])
            x_name = rev[toks[i + 1]]
            y_name = rev[toks[i + 2]]
            if not (x_name.startswith("X_") and y_name.startswith("Y_")):
                raise ValueError(f"Malformed ARC_START coords at {i}: {x_name}, {y_name}")
            xi = int(x_name[2:])
            yi = int(y_name[2:])
            bar_lists[bar].extend(toks[i : i + 3])
            cx = _coarse_x3(xi)
            onsets.append(
                ChartOnsetEvent(
                    bar=bar,
                    pos=pos,
                    tick=tick,
                    kind="ARC",
                    exact_key=("ARC", c, xi, yi),
                    exact_mirror_key=("ARC", 1 - c, max_x - xi, yi),
                    coarse_key=("ARC", c, cx),
                    coarse_mirror_key=("ARC", 1 - c, 2 - cx),
                )
            )
            active_arcs[c] = [(tick, xi, yi, "START")]
            i += 3
        elif name.startswith("ARC_MOVE_"):
            if i + 3 >= n:
                raise ValueError(f"Truncated ARC_MOVE at index {i}")
            c = int(name[9:])
            e_name = rev[toks[i + 1]]
            x_name = rev[toks[i + 2]]
            y_name = rev[toks[i + 3]]
            if not (e_name.startswith("EASE_") and x_name.startswith("X_") and y_name.startswith("Y_")):
                raise ValueError(f"Malformed ARC_MOVE args at {i}: {e_name}, {x_name}, {y_name}")
            ease = e_name[5:]
            xi = int(x_name[2:])
            yi = int(y_name[2:])
            bar_lists[bar].extend(toks[i : i + 4])
            if c in active_arcs:
                active_arcs[c].append((tick, xi, yi, ease))
            i += 4
        elif name.startswith("ARC_END_"):
            c = int(name[8:])
            bar_lists[bar].append(tid)
            if c in active_arcs:
                knots = active_arcs.pop(c)
                if len(knots) >= 2:
                    arc_chains.append(
                        ParsedArcChain(
                            start_bar=knots[0][0] // _TICKS_PER_BAR,
                            end_bar=knots[-1][0] // _TICKS_PER_BAR,
                            color=c,
                            knots=tuple(knots),
                        )
                    )
            i += 1
        else:
            bar_lists[bar].append(tid)
            i += 1

    # Close any trailing unclosed arc chains without failing extraction
    for c, knots in active_arcs.items():
        if len(knots) >= 2:
            arc_chains.append(
                ParsedArcChain(
                    start_bar=knots[0][0] // _TICKS_PER_BAR,
                    end_bar=knots[-1][0] // _TICKS_PER_BAR,
                    color=c,
                    knots=tuple(knots),
                )
            )

    inferred_bars = len(bar_lists)
    eff_bars = inferred_bars if num_bars is None else int(num_bars)
    while len(bar_lists) < eff_bars:
        bar_lists.append([vocab.bar_id])
    bar_tuples = tuple(tuple(bl) for bl in bar_lists[:eff_bars])
    mir_tuples = tuple(tuple(vocab.tokenizer.mirror_token_ids(bl)) for bl in bar_tuples)
    return ParsedChartEvents(
        num_bars=eff_bars,
        onsets=tuple(onsets),
        arc_chains=tuple(arc_chains),
        bar_tokens=bar_tuples,
        bar_tokens_mirrored=mir_tuples,
    )
