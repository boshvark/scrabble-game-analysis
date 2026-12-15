"""MAGPIE Scrabble engine integration for strict .gcg validation and game analysis."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

from scrabble_analysis.analyze import (
    CandidatePlay,
    GameAnalysis,
    PlayerSummary,
    TurnAnalysis,
    _normalize_phase,
)
from scrabble_analysis.board import sort_rack
from scrabble_analysis.gcg import GcgGame

_EVENT_HEADER_RE = re.compile(
    r"^---\s+Event\s+(\d+):\s+(.+?)\s+([A-Z?]*)\s+\(([^)]+)\)\s+---\s*$"
)
_UNSEEN_RE = re.compile(r"Unseen:\s*(\d+)")
_SIM_CAND_RE = re.compile(
    r"^\s*(\d+):\s+((?:\(exch\s+[A-Z?]+\)|\(pass\)|\S+\s+\S+))\s+"
    r"(?:([A-Z?]+)\s+)?(\d+)\s+(?:[A-Za-z*]+\s+)?"
    r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(\d+)"
)
_COMPLETE_RE = re.compile(
    r"^===\s+Analysis Complete:\s+player=(\d+)\s+turns=(\d+)\s+"
    r"wpl=([-\d.]+)\s+eql=([-\d.]+)\s+aeql=([-\d.]+)\s+"
    r"small=(\d+)\s+medium=(\d+)\s+large=(\d+)\s+mi=([-\d.]+)\s+===$"
)
_MIST_MAP = {
    "sm": "SMALL",
    "small": "SMALL",
    "md": "MEDIUM",
    "med": "MEDIUM",
    "medium": "MEDIUM",
    "lg": "LARGE",
    "large": "LARGE",
}


def find_magpie_binary(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Locate the local MAGPIE executable from explicit path, env var, PATH, or standard build path."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    env_bin = os.environ.get("MAGPIE_BIN")
    if env_bin:
        candidates.append(Path(env_bin).expanduser())
    which_bin = shutil.which("magpie")
    if which_bin:
        candidates.append(Path(which_bin))
    candidates.extend(
        [
            Path.home() / "src" / "jvc56" / "MAGPIE" / "bin" / "magpie",
            Path.home() / "bin" / "magpie",
        ]
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def find_magpie_data_dir(
    magpie_bin: Path,
    explicit_data_dir: Optional[str] = None,
) -> Optional[Path]:
    """Locate MAGPIE's data directory from explicit path, env var, or relative to the binary."""
    candidates: List[Path] = []
    if explicit_data_dir:
        candidates.append(Path(explicit_data_dir).expanduser())
    env_data = os.environ.get("MAGPIE_DATA_DIR")
    if env_data:
        candidates.append(Path(env_data).expanduser())
    candidates.extend(
        [
            magpie_bin.parent.parent / "data",
            Path.home() / "src" / "jvc56" / "MAGPIE" / "data",
        ]
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def validate_gcg_with_magpie(
    gcg_path: Path,
    *,
    magpie_bin: Optional[str] = None,
    data_dir: Optional[str] = None,
    timeout: int = 30,
) -> List[str]:
    """Validate a .gcg file using MAGPIE's strict parser and return any error lines."""
    binary = find_magpie_binary(magpie_bin)
    if binary is None:
        raise FileNotFoundError(
            "Could not find magpie binary. Set MAGPIE_BIN or pass --magpie-bin."
        )
    data = find_magpie_data_dir(binary, data_dir)
    cmd = [
        str(binary),
        "set",
        "-mode",
        "sync",
        "-savesettings",
        "false",
        "-hr",
        "false",
        "-shprompt",
        "false",
    ]
    if data is not None:
        cmd.extend(["-path", str(data)])

    proc = subprocess.run(
        cmd,
        input=f"load {gcg_path.resolve()}\nquit\n",
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return [line.strip() for line in combined.splitlines() if "(error " in line]


def _parse_aligned_table(header_line: str, row_lines: Sequence[str]) -> Dict[str, Dict[str, str]]:
    """Parse MAGPIE's fixed-width Best/Actual/Diff summary table by column header positions."""
    cols: List[Tuple[str, int]] = [
        (m.group(0), m.start()) for m in re.finditer(r"\S+", header_line)
    ]
    parsed: Dict[str, Dict[str, str]] = {}
    for line in row_lines:
        stripped = line.strip()
        if not stripped:
            continue
        label_m = re.match(r"^(Best|Actual|Diff)\b", stripped)
        if not label_m:
            continue
        label = label_m.group(1)
        row_dict: Dict[str, str] = {}
        for idx, (col_name, start_pos) in enumerate(cols):
            end_pos = cols[idx + 1][1] if idx + 1 < len(cols) else len(line)
            val = line[start_pos:end_pos].strip() if start_pos < len(line) else ""
            row_dict[col_name] = val
        parsed[label] = row_dict
    return parsed


def _parse_float(raw: Optional[str]) -> Optional[float]:
    """Parse a float value from a MAGPIE table cell, returning None for dashes or blanks."""
    if not raw or raw == "-":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _parse_int(raw: Optional[str], default: int = 0) -> int:
    """Parse an integer value from a MAGPIE table cell, falling back to default."""
    if not raw or raw == "-":
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def _parse_mistake_label(raw: str) -> str:
    """Normalize a MAGPIE Mist cell like 'Lg (1.00)' or 'Sm (0.20)' into NONE/SMALL/MEDIUM/LARGE."""
    if not raw or raw.startswith("-"):
        return "NONE"
    token = raw.split()[0].lower()
    return _MIST_MAP.get(token, "NONE")


def parse_magpie_report(
    report_text: str,
    *,
    clock_by_turn: Optional[Dict[int, Optional[int]]] = None,
    game: Optional[GcgGame] = None,
) -> GameAnalysis:
    """Parse a MAGPIE human-readable _report.txt file into a structured GameAnalysis."""
    clock_lookup = clock_by_turn or {}
    last_clock_by_player: Dict[str, int] = {}
    turns: List[TurnAnalysis] = []

    lines = report_text.splitlines()
    # Split the report into per-event blocks starting at '--- Event N: ... ---'.
    event_starts: List[int] = [
        idx for idx, line in enumerate(lines) if _EVENT_HEADER_RE.match(line)
    ]

    for block_idx, start in enumerate(event_starts):
        end = event_starts[block_idx + 1] if block_idx + 1 < len(event_starts) else len(lines)
        block = lines[start:end]
        header_m = _EVENT_HEADER_RE.match(block[0])
        if not header_m:
            continue
        turn_num = int(header_m.group(1))
        header_actual = header_m.group(2).strip()
        rack = sort_rack(header_m.group(3).strip())
        player = header_m.group(4).strip()

        # Locate the Best/Actual/Diff header and rows right under the event header.
        summary_table: Dict[str, Dict[str, str]] = {}
        for i in range(1, min(12, len(block))):
            if re.search(r"\bR\s+Mv\s+Lv\s+S\b", block[i]):
                summary_table = _parse_aligned_table(block[i], block[i + 1 : i + 5])
                break

        best_row = summary_table.get("Best", {})
        actual_row = summary_table.get("Actual", {})
        diff_row = summary_table.get("Diff", {})

        is_endgame_table = "Spr" in best_row or "Spr" in actual_row
        unseen_count: Optional[int] = None
        for line in block:
            um = _UNSEEN_RE.search(line)
            if um:
                unseen_count = int(um.group(1))
                break
        if unseen_count is not None:
            tiles_in_bag = max(0, unseen_count - 7) if unseen_count > 0 else 0
        else:
            tiles_in_bag = 0 if is_endgame_table else 50
        phase = _normalize_phase("ENDGAME" if is_endgame_table else None, tiles_in_bag)

        played_move = actual_row.get("Mv") or header_actual
        optimal_move = best_row.get("Mv") or played_move
        played_score = _parse_int(actual_row.get("S"), 0)
        optimal_score = _parse_int(best_row.get("S"), played_score)

        wpl_pct = _parse_float(diff_row.get("Wp"))
        win_prob_loss = (wpl_pct / 100.0) if wpl_pct is not None else None
        spread_loss: Optional[int] = None
        if is_endgame_table:
            spr_diff = _parse_float(diff_row.get("Spr"))
            if spr_diff is not None:
                spread_loss = int(round(abs(spr_diff)))

        mistake_size = _parse_mistake_label(diff_row.get("Mist", ""))
        was_optimal = mistake_size == "NONE" and (
            played_move == optimal_move
            or (
                (spread_loss is None or spread_loss == 0)
                and win_prob_loss is not None
                and win_prob_loss <= 1e-6
            )
        )

        # Parse top simulated candidates (midgame) or Best/Actual rows (endgame/PEG).
        candidates: List[CandidatePlay] = []
        for line in block:
            cm = _SIM_CAND_RE.match(line)
            if not cm:
                continue
            cand_move = cm.group(2).strip()
            cand_leave = sort_rack((cm.group(3) or "").strip())
            cand_score = int(cm.group(4))
            cand_wp = float(cm.group(5)) / 100.0
            cand_eq = float(cm.group(6))
            cand_iters = int(cm.group(8))
            candidates.append(
                CandidatePlay(
                    move=cand_move,
                    score=cand_score,
                    leave=cand_leave,
                    win_prob=cand_wp,
                    equity=cand_eq,
                    is_played=(cand_move == played_move),
                    iterations=cand_iters,
                )
            )
            if len(candidates) >= 8:
                break

        if not candidates:
            # Synthesize candidate entries from Best and Actual summary rows.
            best_wp = _parse_float(best_row.get("Wp"))
            best_eq = _parse_float(best_row.get("Eq"))
            candidates.append(
                CandidatePlay(
                    move=optimal_move,
                    score=optimal_score,
                    leave=sort_rack(best_row.get("Lv", "")),
                    win_prob=(best_wp / 100.0) if best_wp is not None else None,
                    equity=best_eq,
                    is_played=(optimal_move == played_move),
                )
            )
            if played_move != optimal_move:
                act_wp = _parse_float(actual_row.get("Wp"))
                act_eq = _parse_float(actual_row.get("Eq"))
                candidates.append(
                    CandidatePlay(
                        move=played_move,
                        score=played_score,
                        leave=sort_rack(actual_row.get("Lv", "")),
                        win_prob=(act_wp / 100.0) if act_wp is not None else None,
                        equity=act_eq,
                        is_played=True,
                    )
                )

        # Parse endgame principal variation lines if present.
        pv_moves: List[str] = []
        in_pv = False
        for line in block:
            if line.startswith("PV 1 "):
                in_pv = True
                continue
            if in_pv:
                if line.startswith("Player ") or not line.strip():
                    if not line.strip() and pv_moves:
                        break
                    continue
                if line.startswith("===") or line.startswith("---"):
                    break
                parts = line.split()
                if len(parts) >= 3:
                    # Format: '<Player> <Coord> <Word> <Score> ...'
                    pv_moves.append(" ".join(parts[1:4]))

        clock_rem = clock_lookup.get(turn_num)
        time_spent: Optional[int] = None
        if clock_rem is not None:
            prev_clock = last_clock_by_player.get(player)
            if prev_clock is not None and prev_clock >= clock_rem:
                time_spent = prev_clock - clock_rem
            last_clock_by_player[player] = clock_rem

        turns.append(
            TurnAnalysis(
                turn_number=turn_num,
                player=player,
                rack=rack,
                tiles_in_bag=tiles_in_bag,
                phase=phase,
                played_move=played_move,
                played_score=played_score,
                optimal_move=optimal_move,
                optimal_score=optimal_score,
                was_optimal=was_optimal,
                win_prob_loss=win_prob_loss,
                spread_loss=spread_loss,
                mistake_size=mistake_size,
                top_plays=tuple(candidates),
                endgame_pv=tuple(pv_moves),
                clock_remaining_seconds=clock_rem,
                time_spent_seconds=time_spent,
            )
        )

    # Parse per-player summary trailer lines from MAGPIE.
    summaries: List[PlayerSummary] = []
    player_names_by_idx: Dict[int, str] = {}
    if game is not None:
        player_names_by_idx[0] = game.player1_nick
        player_names_by_idx[1] = game.player2_nick
    # Also collect player names observed in analyzed turns.
    seen_players: List[str] = []
    for t in turns:
        if t.player not in seen_players:
            seen_players.append(t.player)

    for line in lines:
        cm = _COMPLETE_RE.match(line.strip())
        if not cm:
            continue
        p_idx = int(cm.group(1))
        turns_played = int(cm.group(2))
        total_wpl = float(cm.group(3))
        small = int(cm.group(6))
        medium = int(cm.group(7))
        large = int(cm.group(8))
        mi = float(cm.group(9))
        pname = player_names_by_idx.get(p_idx) or (
            seen_players[0] if len(seen_players) == 1 else f"Player{p_idx + 1}"
        )
        p_turns = [t for t in turns if t.player == pname]
        opt_count = sum(1 for t in p_turns if t.was_optimal)
        avg_wpl = (total_wpl / 100.0) / turns_played if turns_played > 0 else 0.0
        summaries.append(
            PlayerSummary(
                player=pname,
                turns_played=turns_played,
                optimal_moves=opt_count,
                avg_win_prob_loss=avg_wpl,
                small_mistakes=small,
                medium_mistakes=medium,
                large_mistakes=large,
                mistake_index=mi,
                estimated_elo=None,
                available_bingos=None,
            )
        )

    return GameAnalysis(
        turns=tuple(turns),
        summaries=tuple(summaries),
        analyzer_version="MAGPIE",
    )


def run_magpie_analysis(
    gcg_path: Path,
    *,
    player: Optional[str] = None,
    clock_by_turn: Optional[Dict[int, Optional[int]]] = None,
    game: Optional[GcgGame] = None,
    magpie_bin: Optional[str] = None,
    data_dir: Optional[str] = None,
    tlim: float = 3.0,
    threads: int = 4,
    save_report_path: Optional[Path] = None,
    timeout: int = 300,
) -> GameAnalysis:
    """Run MAGPIE analyze on a .gcg file in a temp directory and parse its report."""
    binary = find_magpie_binary(magpie_bin)
    if binary is None:
        raise FileNotFoundError(
            "Could not find magpie binary. Set MAGPIE_BIN or pass --magpie-bin."
        )
    data = find_magpie_data_dir(binary, data_dir)

    with tempfile.TemporaryDirectory(prefix="magpie_analyze_") as tmp:
        tmp_dir = Path(tmp)
        tmp_gcg = tmp_dir / gcg_path.name
        shutil.copy2(gcg_path, tmp_gcg)
        report_path = tmp_dir / f"{gcg_path.stem}_report.txt"

        cmd = [
            str(binary),
            "set",
            "-mode",
            "sync",
            "-savesettings",
            "false",
            "-threads",
            str(threads),
            "-shprompt",
            "false",
        ]
        if data is not None:
            cmd.extend(["-path", str(data)])

        player_arg = f" {player}" if player else ""
        analyze_cmd = (
            f"analyze {tmp_gcg}{player_arg} "
            f"-mistakes true -aegspread true -tlim {tlim} -etlim 15 -pegtlim 15\nquit\n"
        )
        proc = subprocess.run(
            cmd,
            input=analyze_cmd,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if not report_path.exists():
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            raise RuntimeError(f"MAGPIE failed to produce report:\n{combined}")

        report_text = report_path.read_text(encoding="utf-8")
        if save_report_path is not None:
            save_report_path.parent.mkdir(parents=True, exist_ok=True)
            save_report_path.write_text(report_text, encoding="utf-8")

    return parse_magpie_report(report_text, clock_by_turn=clock_by_turn, game=game)
