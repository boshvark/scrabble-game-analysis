"""Per-ply Macondo simulation details, board hotspot detection, and strategic context."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scrabble_analysis.analyze import find_macondo_binary
from scrabble_analysis.board import (
    BOARD_SIZE,
    DOUBLE_WORD,
    TRIPLE_WORD,
    Board,
    format_coord,
)
from scrabble_analysis.render_board import apply_move_to_board, compute_unseen_tiles

_VOWELS = frozenset("AEIOU")
_POWER_TILES = ("?", "S", "J", "Q", "X", "Z")

_STATIC_ROW_RE = re.compile(
    r"^\s*\d+:\s+(.+?)\s{2,}([A-Z?]*)\s+(-?\d+)\s+(-?\d+(?:\.\d+)?)\s*$"
)
_SUMMARY_ROW_RE = re.compile(
    r"^\s*(.+?)\s{2,}([A-Z?]*)\s+(-?\d+)\s+(\d+(?:\.\d+)?)±\d+(?:\.\d+)?\s+"
    r"(-?\d+(?:\.\d+)?)±\d+(?:\.\d+)?\s+(\d+)\s*$"
)
_PLY_ROW_RE = re.compile(
    r"^\s*(.+?)\s{2,}([A-Z?]*)\s+(\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+"
    r"(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+)\s*$"
)
_HEATMAP_CELL_RE = re.compile(r"\x1b\[48;5;(\d+)m.{2}\x1b\[0m")
_HEATMAP_MARKER_RE = re.compile(r"^__HEATMAP__\s+(.+?)\s*$")


@dataclass(frozen=True)
class MoveSimStats:
    """Static and 2-ply simulation statistics for one candidate move."""

    move: str
    leave: str = ""
    score: int = 0
    static_equity: Optional[float] = None
    leave_value: Optional[float] = None
    sim_win_pct: Optional[float] = None
    sim_equity: Optional[float] = None
    iterations: int = 0
    opp_mean_score: Optional[float] = None
    opp_bingo_pct: Optional[float] = None
    your_mean_score: Optional[float] = None
    your_bingo_pct: Optional[float] = None
    opp_heatmap: Optional[Tuple[Tuple[float, ...], ...]] = None
    heatmaps_by_ply: Optional[Tuple[Tuple[Tuple[float, ...], ...], ...]] = None


@dataclass(frozen=True)
class TurnDeepContext:
    """Quantitative per-ply simulation and board-context facts for one turn."""

    turn: int
    score_before: str
    unseen_summary: str
    move_stats: Dict[str, MoveSimStats] = field(default_factory=dict)
    hotspots_by_move: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    opponent_endgame_rack: Optional[str] = None


def _to_macondo_add_move(move_desc: str) -> Optional[str]:
    """Convert a display move like 'F9 AKE(B)IA' or '(exch IIU)' into Macondo `add` syntax."""
    cleaned = move_desc.strip().rstrip("*")
    if not cleaned:
        return None
    if cleaned.lower() in ("(pass)", "pass", "-"):
        return "pass"
    exch_m = re.match(r"^\(exch\s+([A-Za-z?]+)\)$", cleaned, flags=re.IGNORECASE)
    if exch_m:
        return f"exch {exch_m.group(1).upper()}"
    parts = cleaned.split(None, 1)
    if len(parts) != 2:
        return None
    coord, word = parts
    # Replace each parenthesized play-through letter with a dot for Macondo `add`.
    dotted = re.sub(r"\(([^)]+)\)", lambda m: "." * len(m.group(1)), word)
    return f"{coord} {dotted}"


def _canonical_key(move_desc: str) -> str:
    """Normalize a move description for matching Macondo output rows back to caller keys."""
    cleaned = move_desc.strip().rstrip("*")
    exch_m = re.match(r"^\(?exch\s+([A-Za-z?]+)\)?$", cleaned, flags=re.IGNORECASE)
    if exch_m:
        return f"exch {exch_m.group(1).upper()}"
    if cleaned.lower() in ("(pass)", "pass", "-"):
        return "pass"
    cleaned = re.sub(r"[()]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned)


def parse_macondo_sim_details_output(raw_output: str) -> Dict[str, MoveSimStats]:
    """Parse Macondo `add` static equities and `sim details` Ply 1 / Ply 2 tables."""
    static_by_key: Dict[str, Tuple[str, str, int, float]] = {}
    summary_by_key: Dict[str, Tuple[str, str, int, float, float, int]] = {}
    ply1_by_key: Dict[str, Tuple[float, float]] = {}
    ply2_by_key: Dict[str, Tuple[float, float]] = {}

    section = "static"
    for line in raw_output.splitlines():
        stripped = line.strip()
        if stripped.startswith("Play") and "Win%" in stripped and "Equity" in stripped:
            section = "summary"
            continue
        if stripped.startswith("**Ply 1"):
            section = "ply1"
            continue
        if stripped.startswith("**Ply 2"):
            section = "ply2"
            continue
        if stripped.startswith("Iterations:") or stripped.startswith("---"):
            continue

        if section == "static":
            m = _STATIC_ROW_RE.match(line)
            if m:
                mv = m.group(1).strip()
                lv = m.group(2).strip()
                sc = int(m.group(3))
                eq = float(m.group(4))
                static_by_key[_canonical_key(mv)] = (mv, lv, sc, eq)
        elif section == "summary":
            m = _SUMMARY_ROW_RE.match(line)
            if m:
                mv = m.group(1).strip()
                lv = m.group(2).strip()
                sc = int(m.group(3))
                wp = float(m.group(4))
                eq = float(m.group(5))
                iters = int(m.group(6))
                summary_by_key[_canonical_key(mv)] = (mv, lv, sc, wp, eq, iters)
        elif section == "ply1":
            m = _PLY_ROW_RE.match(line)
            if m:
                mv = m.group(1).strip()
                mean_sc = float(m.group(4))
                bingo_pct = float(m.group(6))
                ply1_by_key[_canonical_key(mv)] = (mean_sc, bingo_pct)
        elif section == "ply2":
            m = _PLY_ROW_RE.match(line)
            if m:
                mv = m.group(1).strip()
                mean_sc = float(m.group(4))
                bingo_pct = float(m.group(6))
                ply2_by_key[_canonical_key(mv)] = (mean_sc, bingo_pct)

    results: Dict[str, MoveSimStats] = {}
    all_keys = set(static_by_key) | set(summary_by_key)
    for key in all_keys:
        st = static_by_key.get(key)
        sm = summary_by_key.get(key)
        p1 = ply1_by_key.get(key)
        p2 = ply2_by_key.get(key)
        move_name = (sm[0] if sm else (st[0] if st else key))
        leave = (sm[1] if sm and sm[1] else (st[1] if st else ""))
        score = sm[2] if sm else (st[2] if st else 0)
        static_eq = st[3] if st else None
        leave_val = round(static_eq - score, 2) if static_eq is not None else None
        results[key] = MoveSimStats(
            move=move_name,
            leave=leave,
            score=score,
            static_equity=static_eq,
            leave_value=leave_val,
            sim_win_pct=sm[3] if sm else None,
            sim_equity=sm[4] if sm else None,
            iterations=sm[5] if sm else 0,
            opp_mean_score=p1[0] if p1 else None,
            opp_bingo_pct=p1[1] if p1 else None,
            your_mean_score=p2[0] if p2 else None,
            your_bingo_pct=p2[1] if p2 else None,
        )
    return results


def parse_macondo_heatmaps(
    raw_output: str,
    ordered_moves: Sequence[str],
    *,
    plies: int = 3,
) -> Dict[str, Tuple[Tuple[Tuple[float, ...], ...], ...]]:
    """Parse 15x15 ANSI grayscale heat maps emitted by `sim heatmap` grouped per move across plies."""
    blocks: List[Tuple[Tuple[float, ...], ...]] = []
    cur_rows: List[Tuple[float, ...]] = []
    for line in raw_output.splitlines():
        codes = _HEATMAP_CELL_RE.findall(line)
        if len(codes) == BOARD_SIZE:
            cur_rows.append(tuple(max(0.0, min(1.0, (int(c) - 232) / 23.0)) for c in codes))
            if len(cur_rows) == BOARD_SIZE:
                blocks.append(tuple(cur_rows))
                cur_rows = []
        else:
            cur_rows = []

    heatmaps: Dict[str, Tuple[Tuple[Tuple[float, ...], ...], ...]] = {}
    for idx, mv in enumerate(ordered_moves):
        start = idx * plies
        chunk = blocks[start : start + plies]
        if chunk:
            heatmaps[_canonical_key(mv)] = tuple(chunk)
    return heatmaps


def run_macondo_turn_sim_details(
    gcg_path: Path,
    turn_index_0based: int,
    moves: Sequence[str],
    *,
    sim_seconds: float = 1.2,
    plies: int = 3,
    threads: Optional[int] = None,
    include_heatmaps: bool = True,
    macondo_bin: Optional[Path] = None,
) -> Dict[str, MoveSimStats]:
    """Run a brief Macondo multi-ply simulation comparing moves at turn_index_0based and parse per-ply stats and heat maps."""
    add_cmds: List[str] = []
    ordered_moves: List[str] = []
    seen_cmds = set()
    for mv in moves:
        cmd = _to_macondo_add_move(mv)
        if cmd and cmd not in seen_cmds:
            seen_cmds.add(cmd)
            add_cmds.append(cmd)
            ordered_moves.append(mv)
    if not add_cmds:
        return {}

    worker_threads = threads if threads is not None else min(8, os.cpu_count() or 4)
    binary = find_macondo_binary(macondo_bin)
    # Use a subshell pipeline with a bounded sleep so Macondo runs for sim_seconds then prints sim details and heat maps.
    lines = [
        f"load {gcg_path.resolve()}",
        f"turn {turn_index_0based}",
        *[f"add {cmd}" for cmd in add_cmds],
        f"sim -plies {plies} -threads {worker_threads}",
    ]
    post_lines = ["sim stop", "sim details"]
    if include_heatmaps:
        # Macondo sim heatmap ply argument is 0-indexed: 0 = Opp1, 1 = You2, 2 = Opp3.
        for cmd in add_cmds:
            for p_idx in range(plies):
                post_lines.append(f'sim heatmap "{cmd}" {p_idx}')
    shell_script = (
        "(\n"
        + "\n".join(f"printf '%s\\n' {subprocess.list2cmdline([ln])}" for ln in lines)
        + f"\nsleep {sim_seconds:.2f}\n"
        + "\n".join(f"printf '%s\\n' {subprocess.list2cmdline([ln])}" for ln in post_lines)
        + f"\n) | {subprocess.list2cmdline([str(binary)])}"
    )
    proc = subprocess.run(
        ["/bin/sh", "-c", shell_script],
        text=True,
        capture_output=True,
        timeout=max(20, int(sim_seconds) + 20),
        check=False,
    )
    raw_out = proc.stdout or ""
    stats = parse_macondo_sim_details_output(raw_out)
    if include_heatmaps and stats:
        heatmaps = parse_macondo_heatmaps(raw_out, ordered_moves, plies=plies)
        for key, st in list(stats.items()):
            hm_tuple = heatmaps.get(key)
            if hm_tuple:
                stats[key] = MoveSimStats(
                    move=st.move,
                    leave=st.leave,
                    score=st.score,
                    static_equity=st.static_equity,
                    leave_value=st.leave_value,
                    sim_win_pct=st.sim_win_pct,
                    sim_equity=st.sim_equity,
                    iterations=st.iterations,
                    opp_mean_score=st.opp_mean_score,
                    opp_bingo_pct=st.opp_bingo_pct,
                    your_mean_score=st.your_mean_score,
                    your_bingo_pct=st.your_bingo_pct,
                    opp_heatmap=hm_tuple[0],
                    heatmaps_by_ply=hm_tuple,
                )
    return stats


def summarize_unseen_pool(pre_board: Board, rack: str) -> str:
    """Summarize the unseen tile distribution, V/C/? balance, and remaining power tiles."""
    unseen = compute_unseen_tiles(pre_board, rack)
    n_total = len(unseen)
    n_vowels = sum(1 for ch in unseen if ch in _VOWELS)
    n_blanks = unseen.count("?")
    n_cons = n_total - n_vowels - n_blanks
    bag_cnt = max(0, n_total - 7)
    opp_cnt = min(7, n_total)
    counts = Counter(unseen)
    power_parts = [
        f"{t}x{counts[t]}" if counts[t] > 1 else t
        for t in _POWER_TILES
        if counts[t] > 0
    ]
    power_str = f" | Power tiles: {', '.join(power_parts)}" if power_parts else ""
    return (
        f"{n_total} unseen ({bag_cnt} bag, {opp_cnt} opp): "
        f"{n_vowels}V/{n_cons}C" + (f"/{n_blanks}?" if n_blanks else "") + power_str
    )


def analyze_move_hotspots(pre_board: Board, move_desc: str) -> Tuple[str, ...]:
    """Identify concrete board-geometry facts such as opening or claiming 3W/2W squares."""
    new_board, placed = apply_move_to_board(pre_board, move_desc)
    if not placed:
        return ()

    notes: List[str] = []
    claimed_3w = sorted(
        f"{chr(65 + c)}{r + 1}" for (r, c) in placed if (r, c) in TRIPLE_WORD
    )
    if claimed_3w:
        notes.append(f"claims 3W ({', '.join(claimed_3w)})")

    # Find empty 3W squares that now have a newly placed adjacent tile (especially vowels).
    opened_3w: List[str] = []
    opened_2w_vowels: List[str] = []
    seen_3w = set()
    seen_2w = set()
    for r, c in sorted(placed):
        ch = (new_board.get(r, c) or "").upper()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                continue
            if new_board.get(nr, nc) is not None:
                continue
            sq_name = f"{chr(65 + nc)}{nr + 1}"
            if (nr, nc) in TRIPLE_WORD and (nr, nc) not in seen_3w:
                seen_3w.add((nr, nc))
                vowel_tag = " (vowel next to 3W)" if ch in _VOWELS else ""
                opened_3w.append(f"{sq_name}{vowel_tag}")
            elif (
                (nr, nc) in DOUBLE_WORD
                and ch in _VOWELS
                and (nr, nc) not in seen_2w
            ):
                seen_2w.add((nr, nc))
                opened_2w_vowels.append(sq_name)

    if opened_3w:
        notes.append(f"opens adjacent 3W: {', '.join(opened_3w)}")
    if opened_2w_vowels:
        notes.append(f"exposes vowel next to 2W: {', '.join(opened_2w_vowels[:3])}")
    return tuple(notes)


def format_sim_comparison_table(
    played_move: str,
    optimal_moves: Sequence[Tuple[str, str]],
    move_stats: Dict[str, MoveSimStats],
) -> Optional[str]:
    """Render a clean Markdown comparison table of 2-ply simulation metrics for Played vs. Optimal move(s)."""
    p_st = move_stats.get(_canonical_key(played_move))
    if p_st is None or p_st.opp_mean_score is None:
        return None

    # Deduplicate optimal moves that have valid sim stats.
    opt_cols: List[Tuple[str, str, MoveSimStats]] = []
    seen_keys = {_canonical_key(played_move)}
    for label, mv in optimal_moves:
        key = _canonical_key(mv)
        if key in seen_keys:
            continue
        st = move_stats.get(key)
        if st is not None and st.opp_mean_score is not None:
            seen_keys.add(key)
            opt_cols.append((label, mv, st))
    if not opt_cols:
        return None

    def _col_hdr(prefix: str, mv: str, st: MoveSimStats) -> str:
        lv = f" (`{st.leave}`)" if st.leave else ""
        return f"{prefix}: `{mv}`{lv}"

    def _fmt_opp(st: MoveSimStats) -> str:
        if st.opp_mean_score is None:
            return "-"
        bp = f" ({st.opp_bingo_pct:.1f}%)" if st.opp_bingo_pct is not None else ""
        return f"{st.opp_mean_score:.1f}{bp}"

    def _fmt_your(st: MoveSimStats) -> str:
        if st.your_mean_score is None:
            return "-"
        bp = f" ({st.your_bingo_pct:.1f}%)" if st.your_bingo_pct is not None else ""
        return f"{st.your_mean_score:.1f}{bp}"

    def _fmt_wp_eq(st: MoveSimStats) -> str:
        if st.sim_win_pct is None or st.sim_equity is None:
            return "-"
        return f"{st.sim_win_pct:.1f}% / {st.sim_equity:+.1f}"

    if len(opt_cols) == 1:
        opt_label, opt_mv, o_st = opt_cols[0]
        score_diff = p_st.score - o_st.score
        lv_diff = (
            f"{p_st.leave_value - o_st.leave_value:+.1f}"
            if p_st.leave_value is not None and o_st.leave_value is not None
            else "-"
        )
        # Positive opponent diff means Played held the opponent to fewer points (better defense).
        opp_pts_diff = o_st.opp_mean_score - p_st.opp_mean_score
        opp_bp_diff = (
            p_st.opp_bingo_pct - o_st.opp_bingo_pct
            if p_st.opp_bingo_pct is not None and o_st.opp_bingo_pct is not None
            else None
        )
        opp_diff_str = f"{opp_pts_diff:+.1f} pts" + (
            f" ({opp_bp_diff:+.1f}% bingo)" if opp_bp_diff is not None else ""
        )
        if p_st.your_mean_score is not None and o_st.your_mean_score is not None:
            your_pts_diff = p_st.your_mean_score - o_st.your_mean_score
            your_bp_diff = (
                p_st.your_bingo_pct - o_st.your_bingo_pct
                if p_st.your_bingo_pct is not None and o_st.your_bingo_pct is not None
                else None
            )
            your_diff_str = f"{your_pts_diff:+.1f} pts" + (
                f" ({your_bp_diff:+.1f}% bingo)" if your_bp_diff is not None else ""
            )
        else:
            your_diff_str = "-"
        if (
            p_st.sim_win_pct is not None
            and o_st.sim_win_pct is not None
            and p_st.sim_equity is not None
            and o_st.sim_equity is not None
        ):
            wp_eq_diff = (
                f"{p_st.sim_win_pct - o_st.sim_win_pct:+.1f}% / "
                f"{p_st.sim_equity - o_st.sim_equity:+.1f}"
            )
        else:
            wp_eq_diff = "-"

        lines = [
            f"| 2-Ply Sim Metric | {_col_hdr('Played', played_move, p_st)} | "
            f"{_col_hdr(opt_label, opt_mv, o_st)} | Diff (Played vs. Opt) |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Immediate Score** | {p_st.score} | {o_st.score} | {score_diff:+d} |",
            f"| **Static Leave Value** | "
            f"{f'{p_st.leave_value:+.1f}' if p_st.leave_value is not None else '-'} | "
            f"{f'{o_st.leave_value:+.1f}' if o_st.leave_value is not None else '-'} | {lv_diff} |",
            f"| **Opp Next Turn (Bingo %)** | {_fmt_opp(p_st)} | {_fmt_opp(o_st)} | {opp_diff_str} |",
            f"| **Your Next Turn (Bingo %)** | {_fmt_your(p_st)} | {_fmt_your(o_st)} | {your_diff_str} |",
            f"| **2-Ply Win % / Equity** | {_fmt_wp_eq(p_st)} | {_fmt_wp_eq(o_st)} | {wp_eq_diff} |",
        ]
        return "\n".join(lines)

    # Multiple distinct optimal moves (e.g. Macondo vs MAGPIE disagreement): show all columns side-by-side.
    headers = ["2-Ply Sim Metric", _col_hdr("Played", played_move, p_st)] + [
        _col_hdr(lbl, mv, st) for lbl, mv, st in opt_cols
    ]
    aligns = [":---"] + [":---:"] * (1 + len(opt_cols))
    all_sts = [p_st] + [st for _, _, st in opt_cols]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
        "| **Immediate Score** | " + " | ".join(str(st.score) for st in all_sts) + " |",
        "| **Static Leave Value** | "
        + " | ".join(
            f"{st.leave_value:+.1f}" if st.leave_value is not None else "-"
            for st in all_sts
        )
        + " |",
        "| **Opp Next Turn (Bingo %)** | "
        + " | ".join(_fmt_opp(st) for st in all_sts)
        + " |",
        "| **Your Next Turn (Bingo %)** | "
        + " | ".join(_fmt_your(st) for st in all_sts)
        + " |",
        "| **2-Ply Win % / Equity** | "
        + " | ".join(_fmt_wp_eq(st) for st in all_sts)
        + " |",
    ]
    return "\n".join(lines)
