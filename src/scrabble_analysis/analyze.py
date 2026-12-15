"""Macondo engine integration and structured game analysis models."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from scrabble_analysis.extract import parse_clock_seconds, parse_game_sheet_json
from scrabble_analysis.gcg import GcgGame

TIME_TROUBLE_THRESHOLD_SECONDS = 180


@dataclass(frozen=True)
class CandidatePlay:
    """A single candidate play evaluated by the Scrabble engine."""

    move: str
    score: int
    leave: str = ""
    win_prob: Optional[float] = None
    equity: Optional[float] = None
    avg_spread: Optional[float] = None
    is_played: bool = False
    is_bingo: bool = False
    iterations: int = 0


@dataclass(frozen=True)
class TurnAnalysis:
    """Engine evaluation and optional clock-time context for a single turn."""

    turn_number: int
    player: str
    rack: str
    tiles_in_bag: int
    phase: str
    played_move: str
    played_score: int
    optimal_move: str
    optimal_score: int
    was_optimal: bool
    win_prob_loss: Optional[float] = None
    spread_loss: Optional[float] = None
    mistake_size: str = "NONE"
    played_is_bingo: bool = False
    optimal_is_bingo: bool = False
    top_plays: Tuple[CandidatePlay, ...] = ()
    endgame_pv: Tuple[str, ...] = ()
    clock_remaining_seconds: Optional[int] = None
    time_spent_seconds: Optional[int] = None

    @property
    def in_time_trouble(self) -> bool:
        """Return True if the player had under 3 minutes remaining on this turn."""
        return (
            self.clock_remaining_seconds is not None
            and self.clock_remaining_seconds <= TIME_TROUBLE_THRESHOLD_SECONDS
        )


@dataclass(frozen=True)
class PlayerSummary:
    """Aggregate game-level accuracy metrics for one player."""

    player: str
    turns_played: int = 0
    optimal_moves: int = 0
    avg_win_prob_loss: float = 0.0
    small_mistakes: int = 0
    medium_mistakes: int = 0
    large_mistakes: int = 0
    mistake_index: float = 0.0
    estimated_elo: Optional[int] = None
    available_bingos: Optional[int] = None


@dataclass(frozen=True)
class GameAnalysis:
    """Complete structured engine analysis for a Scrabble game."""

    turns: Tuple[TurnAnalysis, ...]
    summaries: Tuple[PlayerSummary, ...]
    analyzer_version: str = ""
    raw_json: Dict[str, Any] = field(default_factory=dict)

    def summary_for(self, player: str) -> Optional[PlayerSummary]:
        """Return the PlayerSummary matching player, if available."""
        for summary in self.summaries:
            if summary.player == player:
                return summary
        return None


def find_macondo_binary(explicit_path: Optional[Path] = None) -> Path:
    """Locate the local Macondo shell executable."""
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        if path.exists():
            return path
        raise FileNotFoundError(f"Macondo binary not found at {path}.")

    env_bin = os.environ.get("MACONDO_BIN")
    if env_bin:
        path = Path(env_bin).expanduser()
        if path.exists():
            return path

    which_bin = shutil.which("macondo")
    if which_bin:
        return Path(which_bin)

    home_bin = Path.home() / "bin" / "macondo"
    if home_bin.exists():
        return home_bin

    raise FileNotFoundError(
        "Could not locate Macondo executable. Set MACONDO_BIN or add macondo to PATH."
    )


def _normalize_phase(raw_phase: Optional[str], tiles_in_bag: int) -> str:
    """Map Macondo's phase string and bag count into a concise human-readable label."""
    if raw_phase == "PHASE_ENDGAME" or tiles_in_bag == 0:
        return "Endgame"
    if raw_phase == "PHASE_PREENDGAME" or tiles_in_bag == 1:
        return "PEG"
    if raw_phase == "PHASE_EARLY_PREENDGAME" or tiles_in_bag <= 7:
        return "EarlyPE"
    if tiles_in_bag >= 50:
        return "Early"
    return "Middle"


def format_clock_mmss(seconds: Optional[int]) -> str:
    """Format a clock time in seconds as M:SS (or '-' when unknown)."""
    if seconds is None:
        return "-"
    sign = "-" if seconds < 0 else ""
    abs_s = abs(seconds)
    return f"{sign}{abs_s // 60}:{abs_s % 60:02d}"


def extract_clock_map_from_sheet_json(sheet_json_path: Path) -> Dict[int, Optional[int]]:
    """Map 1-based .gcg turn indices to remaining clock seconds from extracted sheet JSON."""
    raw = json.loads(Path(sheet_json_path).read_text(encoding="utf-8"))
    sheet = parse_game_sheet_json(raw)
    staggered_second = (
        not sheet.went_first
        and len(sheet.rows) > 0
        and sheet.rows[0].player_move is None
    )

    clock_map: Dict[int, Optional[int]] = {}
    turn_num = 0
    running = {"player": 0, "opponent": 0}
    for row in sheet.rows:
        order = (
            (("player", row.player_move), ("opponent", row.opponent_move))
            if (sheet.went_first or staggered_second)
            else (("opponent", row.opponent_move), ("player", row.player_move))
        )
        for side, move in order:
            if move is None:
                continue
            turn_num += 1
            secs = parse_clock_seconds(move.clock_remaining)
            if secs is not None:
                clock_map[turn_num] = secs
            if move.action == "play":
                bonus = move.challenge_bonus
                if not move.is_phony_withdrawn and move.cumulative is not None:
                    diff = move.cumulative - (running[side] + move.score)
                    if diff == 5:
                        bonus = 5
                    elif diff == 0:
                        bonus = 0
                if move.is_phony_withdrawn:
                    turn_num += 1
                elif bonus:
                    turn_num += 1
                    running[side] += move.score + bonus
                else:
                    running[side] += move.score
    return clock_map


def parse_macondo_json(
    data: Dict[str, Any],
    *,
    clock_by_turn: Optional[Dict[int, Optional[int]]] = None,
) -> GameAnalysis:
    """Parse Macondo's analyze -json output into a structured GameAnalysis object."""
    clock_lookup = clock_by_turn or {}
    last_clock_by_player: Dict[str, int] = {}
    turns: List[TurnAnalysis] = []

    for item in data.get("turns", []):
        turn_num = int(item["turnNumber"])
        player = str(item["playerName"])
        tiles_in_bag = int(item.get("tilesInBag", 0))
        phase = _normalize_phase(item.get("phase"), tiles_in_bag)

        candidates: List[CandidatePlay] = []
        for play in item.get("topSimPlays", []):
            candidates.append(
                CandidatePlay(
                    move=str(play["moveDescription"]),
                    score=int(play.get("score", 0)),
                    leave=str(play.get("leave", "")),
                    win_prob=(
                        float(play["winProb"]) if play.get("winProb") is not None else None
                    ),
                    equity=(
                        float(play["equity"]) if play.get("equity") is not None else None
                    ),
                    is_played=bool(play.get("isPlayedMove", False)),
                    is_bingo=bool(play.get("isBingo", False)),
                    iterations=int(play.get("iterations", 0)),
                )
            )
        for play in item.get("topPegPlays", []):
            candidates.append(
                CandidatePlay(
                    move=str(play["moveDescription"]),
                    score=int(play.get("score", 0)),
                    leave=str(play.get("leave", "")),
                    avg_spread=(
                        float(play["avgSpread"])
                        if play.get("avgSpread") is not None
                        else None
                    ),
                    is_played=bool(play.get("isPlayedMove", False)),
                )
            )

        pv_moves: List[str] = []
        pv = item.get("principalVariation")
        if isinstance(pv, dict):
            for step in pv.get("moves", []):
                desc = step.get("moveDescription")
                sc = step.get("score")
                if desc:
                    pv_moves.append(f"{desc} (+{sc})" if sc is not None else str(desc))

        clock_rem = clock_lookup.get(turn_num)
        time_spent: Optional[int] = None
        if clock_rem is not None:
            prev_clock = last_clock_by_player.get(player)
            if prev_clock is not None and prev_clock >= clock_rem:
                time_spent = prev_clock - clock_rem
            last_clock_by_player[player] = clock_rem

        mistake_size = str(item.get("mistakeSize", "NONE")).upper()
        was_optimal = bool(item.get("wasOptimal", False)) or mistake_size == "NONE"

        turns.append(
            TurnAnalysis(
                turn_number=turn_num,
                player=player,
                rack=str(item.get("rack", "")),
                tiles_in_bag=tiles_in_bag,
                phase=phase,
                played_move=str(item.get("playedMove", "")),
                played_score=int(item.get("playedScore", 0)),
                optimal_move=str(item.get("optimalMove", "")),
                optimal_score=int(item.get("optimalScore", 0)),
                was_optimal=was_optimal,
                win_prob_loss=(
                    float(item["winProbLoss"])
                    if item.get("winProbLoss") is not None
                    else None
                ),
                spread_loss=(
                    float(item["spreadLoss"])
                    if item.get("spreadLoss") is not None
                    else None
                ),
                mistake_size="NONE" if was_optimal else mistake_size,
                played_is_bingo=bool(item.get("playedIsBingo", False)),
                optimal_is_bingo=bool(item.get("optimalIsBingo", False)),
                top_plays=tuple(candidates),
                endgame_pv=tuple(pv_moves),
                clock_remaining_seconds=clock_rem,
                time_spent_seconds=time_spent,
            )
        )

    summaries: List[PlayerSummary] = []
    for item in data.get("playerSummaries", []):
        if not item.get("turnsPlayed"):
            continue
        summaries.append(
            PlayerSummary(
                player=str(item["playerName"]),
                turns_played=int(item.get("turnsPlayed", 0)),
                optimal_moves=int(item.get("optimalMoves", 0)),
                avg_win_prob_loss=float(item.get("avgWinProbLoss", 0.0)),
                small_mistakes=int(item.get("smallMistakes", 0)),
                medium_mistakes=int(item.get("mediumMistakes", 0)),
                large_mistakes=int(item.get("largeMistakes", 0)),
                mistake_index=float(item.get("mistakeIndex", 0.0)),
                estimated_elo=(
                    int(item["estimatedElo"])
                    if item.get("estimatedElo") is not None
                    else None
                ),
                available_bingos=int(item.get("availableBingos", 0)),
            )
        )

    return GameAnalysis(
        turns=tuple(turns),
        summaries=tuple(summaries),
        analyzer_version=str(data.get("analyzerVersion", "")),
        raw_json=dict(data),
    )


def run_macondo_analysis(
    gcg_path: Path,
    *,
    player: Optional[str] = None,
    macondo_bin: Optional[Path] = None,
    output_json_path: Optional[Path] = None,
    clock_by_turn: Optional[Dict[int, Optional[int]]] = None,
    timeout_seconds: int = 300,
) -> GameAnalysis:
    """Run Macondo's built-in game analyzer on a .gcg file and return structured results."""
    gcg_path = Path(gcg_path).resolve()
    binary = find_macondo_binary(macondo_bin)

    cleanup_tmp = False
    if output_json_path is None:
        tmp_file = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp_file.close()
        json_path = Path(tmp_file.name)
        cleanup_tmp = True
    else:
        json_path = Path(output_json_path).resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)

    player_flag = f' -player "{player}"' if player else ""
    script = f'load {gcg_path}\nanalyze{player_flag} -force -json {json_path}\n'

    try:
        proc = subprocess.run(
            [str(binary)],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if not json_path.exists() or json_path.stat().st_size == 0:
            raise RuntimeError(
                f"Macondo did not produce analysis JSON (exit={proc.returncode}).\n"
                f"Stdout tail: {proc.stdout[-800:]}\nStderr tail: {proc.stderr[-800:]}"
            )
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return parse_macondo_json(data, clock_by_turn=clock_by_turn)
    finally:
        if cleanup_tmp:
            json_path.unlink(missing_ok=True)
