"""Combine Macondo and MAGPIE reports into a single dual-engine Markdown analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scrabble_analysis.coach import (
    CoachingNarrative,
    _COACHING_SCHEMA,
    _repair_mangled_playthrough_words,
)
from scrabble_analysis.extract import GeminiClient
from scrabble_analysis.gcg import EventKind, GcgGame, parse_gcg
from scrabble_analysis.render_board import (
    build_score_header,
    build_sim_metrics_card,
    compute_move_leave,
    compute_unseen_tiles,
    ensure_position_board_svg,
    ensure_turn_board_svg,
    format_move_legend_label,
    render_board_svg,
    replay_board_and_score_states,
)
from scrabble_analysis.sim_details import (
    TurnDeepContext,
    _canonical_key as _sim_canonical_key,
    analyze_move_hotspots,
    format_sim_comparison_table,
    run_macondo_turn_sim_details,
    summarize_unseen_pool,
)

DEFAULT_COMBINED_COACH_MODEL = "gemini-3.5-flash"

_COMBINED_COACH_PROMPT = """You are an expert tournament Scrabble coach (2000+ CSW/NWL/WOW level) writing a single unified post-game analysis that synthesizes evaluations from BOTH Macondo and MAGPIE for an experienced tournament player.
Avoid beginner advice. Focus on concrete, quantitative Scrabble strategy:
- Whenever `sim_details` is provided for a turn, use its exact numbers to explain WHY the optimal play beats the played move—NEVER guess! Distinguish clearly between:
  1. Immediate scoring (`score` difference),
  2. Leave quality & tile turnover (`leave_value`, plus `your_mean_score` and `your_bingo_pct` on Ply 2), and
  3. Opponent counterplay / defense (`opp_mean_score` and `opp_bingo_pct` on Ply 1, plus any `board_hotspots` like opening a 3W lane or exposing a vowel next to a 3W/2W).
  For example, if the played move actually gives the opponent a LOWER average score on Ply 1, state that it is NOT a defensive mistake and explain the real cause (such as a worse leave/turnover on Ply 2).
- Use `score_before`, `unseen_pool` (vowel/consonant ratio and remaining power tiles), and `opponent_endgame_rack` (when bag=0) to ground strategic explanations in the actual game state.
- Time management: whenever clock_remaining is present, explicitly note whether mistakes occurred in time trouble (<= 3:00 left).
- Engine synthesis: when Macondo and MAGPIE agree, give one unified strategic explanation without repeating yourself. When they disagree on the optimal move or mistake severity, briefly explain the contrast (e.g., spread/equity vs. win-probability focus, or different preferred leaves/placements).
- Unchallenged phonies in MAGPIE: if a played move ends with an asterisk (e.g., "N1 SuNSAFE*") and MAGPIE scores it as 0 while Macondo scores it at face value, explain that it was an unchallenged phony that stayed on the board, which MAGPIE penalizes as if challenged off.

Tone and calibration:
- Be candid, objective, and matter-of-fact, like a peer reviewing a game over the board.
- Avoid flattery, hype, and sports-commentator praise. Do NOT use words like "brilliant", "exceptional", "mastery", "commanding", "impressive", "sharp", "superb", or "strong performance".
- Calibrate your assessment strictly to the engine metrics (mistake index, average win% loss, estimated ELO, and medium/large mistake counts). If either engine flags medium or large mistakes, state plainly that the game had costly inaccuracies—even if the player won.
- Readability over raw numbers: the reader ALREADY sees all exact scores, leaves, win% losses, equity deltas, and 2-ply sim averages in the bullets and table right next to your text. Do NOT clutter the coaching prose by repeating raw scores, win percentages, equity decimals, or leave-value decimals unless a specific figure is genuinely essential to make a point (for example, a dramatic opponent bingo-rate swing or a large score deficit). Focus on clear, human-readable strategic reasoning (WHY the leave is weak/strong, WHY the board lane is dangerous, WHY the tile turnover or defense matters).
- Do not over-praise routine or forced optimal plays; keep optimal turn notes crisp (1 sentence), and give 2-3 specific, insightful sentences on Small, Medium, and Large mistakes explaining the exact strategic tradeoff.

Use ONLY the exact moves, scores, leaves, win probabilities, equities, sim stats, hotspots, unseen counts, and clock times provided in the JSON data below. Do not invent coordinates, threats, or moves not in the data.
Move notation: whenever you refer to a move from the JSON (played or optimal), copy its word spelling VERBATIM, preserving parentheses around play-through tiles and lowercase blank letters (for example, write "15F pI(C)A(Y)UNES", "13I JEF(E)S", "3B jANnIES"). NEVER strip parentheses, drop parenthesized letters, or re-spell move words.

Return JSON with:
- high_level_summary: 3-4 concise, objective sentences summarizing the final result, overall accuracy calibrated to both engines' numbers, and the main errors or turning points.
- key_takeaways: list of 3 concrete, actionable strategic takeaways grounded in the specific mistakes from this game (each 1-2 sentences).
- clock_review: 2-3 matter-of-fact sentences reviewing clock usage and any time-trouble mistakes (or noting no clock times were recorded).
- turn_notes: one coherent coaching note for EVERY turn in the input turns list (1 sentence on optimal turns; 2-3 concrete sentences on mistake turns citing the actual driving factors from sim_details, leaves, pool balance, or board hotspots).
"""

_MOVE_CELL_RE = re.compile(
    r"^`([^`]+)`\s*\((-?\d+)(?:,\s*lv\s*`([^`]*)`)?\)$"
)
_PHASE_BAG_RE = re.compile(r"^(.+?)\s*\((\d+)\)$")
_COACH_LINE_RE = re.compile(
    r"^-\s+\*\*Turn\s+(\d+)\s+\(`([^`]*)`\s+—\s+(.+?)\):\*\*\s+Played\s+`[^`]+`\s+\(-?\d+\)\s+vs\.\s+Optimal\s+`[^`]+`\s+\(-?\d+\)\.\s*(.*)$"
)
_EQ_DELTA_RE = re.compile(r"([+-]\d+(?:\.\d+)?\s*eq)")


@dataclass(frozen=True)
class ParsedSummaryRow:
    """One row parsed from an engine's Engine Summary Markdown table."""

    player: str
    turns: str
    optimal: str
    avg_win_loss: str
    mistakes_sml: str
    mistake_index: str
    est_elo: str
    available_bingos: str


@dataclass(frozen=True)
class ParsedEngineTurn:
    """One turn row parsed from an engine's Markdown report."""

    turn: int
    player: str
    phase: str
    tiles_in_bag: int
    rack: str
    played_move: str
    played_score: int
    played_leave: str
    optimal_move: str
    optimal_score: int
    optimal_leave: str
    loss: str
    mistake: str
    was_optimal: bool
    equity_delta: Optional[str] = None
    clock: Optional[str] = None
    coaching_note: Optional[str] = None

    @property
    def severity(self) -> str:
        """Return normalized severity label: OPTIMAL, SUBOPTIMAL, SMALL, MEDIUM, or LARGE."""
        if self.was_optimal:
            return "OPTIMAL"
        upper = self.mistake.strip().upper()
        if upper in ("-", "OPTIMAL"):
            return "OPTIMAL"
        if upper in ("NONE", "SUBOPTIMAL", ""):
            return "SUBOPTIMAL"
        return upper


@dataclass(frozen=True)
class ParsedEngineReport:
    """Structured representation parsed from a single engine's Markdown coaching file."""

    engine_key: str
    engine_label: str
    engine_version: str
    summaries: Tuple[ParsedSummaryRow, ...] = ()
    turns: Tuple[ParsedEngineTurn, ...] = ()
    high_level_summary: str = ""
    key_takeaways: Tuple[str, ...] = ()
    clock_review: str = ""


def severity_emoji(severity: str) -> str:
    """Map a normalized severity string to its visual status emoji."""
    upper = severity.strip().upper()
    if upper in ("OPTIMAL", "-"):
        return "✅"
    if upper == "LARGE":
        return "❌"
    if upper == "MEDIUM":
        return "🟠"
    return "🟡"


def severity_display_name(severity: str) -> str:
    """Return a clean human-readable severity name."""
    upper = severity.strip().upper()
    if upper in ("OPTIMAL", "-"):
        return "Optimal"
    if upper in ("NONE", "SUBOPTIMAL", ""):
        return "Suboptimal"
    return upper.title()


def format_severity_badge(turn: ParsedEngineTurn) -> str:
    """Format an emoji-prefixed mistake rating such as '✅ Optimal' or '❌ Large'."""
    sev = turn.severity
    return f"{severity_emoji(sev)} {severity_display_name(sev)}"


def _canonical_move_key(move_desc: str) -> str:
    """Normalize a move string for comparing whether two engines chose the same move."""
    cleaned = move_desc.strip().rstrip("*")
    cleaned = re.sub(r"[()]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _parse_move_cell(cell: str) -> Tuple[str, int, str]:
    """Parse a Markdown table move cell like '`J8 (A)DZ` (33, lv `EELMT`)'."""
    m = _MOVE_CELL_RE.match(cell.strip())
    if not m:
        return cell.strip().strip("`"), 0, ""
    move = m.group(1).strip()
    score = int(m.group(2))
    leave = (m.group(3) or "").strip()
    return move, score, leave


def parse_engine_markdown(md_text: str, *, engine_key: Optional[str] = None) -> ParsedEngineReport:
    """Parse an existing Macondo or MAGPIE Markdown report into structured data."""
    lines = md_text.splitlines()
    engine_version = ""
    for line in lines[:20]:
        if line.startswith("- **Engine:**"):
            engine_version = line.split(":**", 1)[1].strip().replace("`", "")
            break

    inferred_key = engine_key
    if not inferred_key:
        inferred_key = "magpie" if "magpie" in engine_version.lower() else "macondo"
    engine_label = "MAGPIE" if inferred_key == "magpie" else "Macondo"

    # Parse Engine Summary table rows.
    summaries: List[ParsedSummaryRow] = []
    section = ""
    for line in lines:
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if section == "Engine Summary" and line.startswith("|") and not line.startswith("| :---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 8 and cells[0] != "Player":
                summaries.append(
                    ParsedSummaryRow(
                        player=cells[0],
                        turns=cells[1],
                        optimal=cells[2],
                        avg_win_loss=cells[3],
                        mistakes_sml=cells[4],
                        mistake_index=cells[5],
                        est_elo=cells[6],
                        available_bingos=cells[7],
                    )
                )

    # Parse Turn-by-Turn Coaching Notes first so equity deltas and notes can be attached.
    note_by_turn: Dict[int, str] = {}
    eq_by_turn: Dict[int, str] = {}
    high_level_lines: List[str] = []
    takeaways: List[str] = []
    clock_lines: List[str] = []
    section = ""
    for line in lines:
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        stripped = line.strip()
        if section == "High-Level Summary" and stripped:
            high_level_lines.append(stripped)
        elif section == "Key Mistake Patterns & Top Takeaways" and stripped:
            m_tk = re.match(r"^\d+\.\s+(.*)$", stripped)
            if m_tk:
                takeaways.append(m_tk.group(1).strip())
        elif section == "Clock & Time-Trouble Review" and stripped:
            clock_lines.append(stripped)
        elif section == "Turn-by-Turn Coaching Notes" and stripped.startswith("- **Turn "):
            m_note = _COACH_LINE_RE.match(stripped)
            if m_note:
                turn_num = int(m_note.group(1))
                header_meta = m_note.group(3)
                note_text = m_note.group(4).strip()
                note_by_turn[turn_num] = note_text
                m_eq = _EQ_DELTA_RE.search(header_meta)
                if m_eq:
                    eq_by_turn[turn_num] = m_eq.group(1)

    # Parse Turn-by-Turn Engine Breakdown table rows.
    turns: List[ParsedEngineTurn] = []
    section = ""
    for line in lines:
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if (
            section == "Turn-by-Turn Engine Breakdown"
            and line.startswith("|")
            and not line.startswith("| :---:")
        ):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 8 or cells[0] == "Turn":
                continue
            turn_num = int(cells[0])
            player = cells[1]
            m_pb = _PHASE_BAG_RE.match(cells[2])
            phase = m_pb.group(1).strip() if m_pb else cells[2]
            bag = int(m_pb.group(2)) if m_pb else 0
            rack = cells[3].strip("`")
            played_move, played_score, played_leave = _parse_move_cell(cells[4])
            opt_move, opt_score, opt_leave = _parse_move_cell(cells[5])
            loss = cells[6]
            mistake = cells[7]
            clock = cells[8] if len(cells) >= 9 and cells[8] not in ("", "-") else None
            was_optimal = mistake.strip() == "-"
            turns.append(
                ParsedEngineTurn(
                    turn=turn_num,
                    player=player,
                    phase=phase,
                    tiles_in_bag=bag,
                    rack=rack,
                    played_move=played_move,
                    played_score=played_score,
                    played_leave=played_leave,
                    optimal_move=opt_move,
                    optimal_score=opt_score,
                    optimal_leave=opt_leave,
                    loss=loss,
                    mistake=mistake,
                    was_optimal=was_optimal,
                    equity_delta=eq_by_turn.get(turn_num),
                    clock=clock,
                    coaching_note=note_by_turn.get(turn_num),
                )
            )

    return ParsedEngineReport(
        engine_key=inferred_key,
        engine_label=engine_label,
        engine_version=engine_version or engine_label,
        summaries=tuple(summaries),
        turns=tuple(turns),
        high_level_summary=" ".join(high_level_lines),
        key_takeaways=tuple(takeaways),
        clock_review=" ".join(clock_lines),
    )


def _player_turn_to_ply_map(game: GcgGame) -> Dict[Tuple[str, int], int]:
    """Map (player_nick, display_turn_number) to 1-based ply index in the GCG event stream."""
    mapping: Dict[Tuple[str, int], int] = {}
    ply = 0
    player_turns: Dict[str, int] = {}
    for ev in game.events:
        if ev.kind in (
            EventKind.PLAY,
            EventKind.EXCHANGE,
            EventKind.PASS,
            EventKind.CHALLENGE_BONUS,
            EventKind.PHONY_WITHDRAWAL,
        ):
            ply += 1
            if ev.kind in (EventKind.PLAY, EventKind.EXCHANGE, EventKind.PASS):
                player_turns[ev.player] = player_turns.get(ev.player, 0) + 1
                mapping[(ev.player, player_turns[ev.player])] = ply
    return mapping


def _align_turns(
    macondo: Optional[ParsedEngineReport],
    magpie: Optional[ParsedEngineReport],
) -> List[Tuple[int, str, Optional[ParsedEngineTurn], Optional[ParsedEngineTurn]]]:
    """Align turns across Macondo and MAGPIE by (turn_number, player)."""
    mac_map: Dict[Tuple[int, str], ParsedEngineTurn] = {}
    mag_map: Dict[Tuple[int, str], ParsedEngineTurn] = {}
    order: List[Tuple[int, str]] = []
    seen = set()

    if macondo is not None:
        for t in macondo.turns:
            key = (t.turn, t.player)
            mac_map[key] = t
            if key not in seen:
                seen.add(key)
                order.append(key)
    if magpie is not None:
        for t in magpie.turns:
            key = (t.turn, t.player)
            mag_map[key] = t
            if key not in seen:
                seen.add(key)
                order.append(key)

    order.sort(key=lambda pair: (pair[0], pair[1]))
    return [(turn, player, mac_map.get((turn, player)), mag_map.get((turn, player))) for turn, player in order]


def collect_turn_deep_contexts(
    gcg_path: Path,
    game: GcgGame,
    *,
    macondo: Optional[ParsedEngineReport] = None,
    magpie: Optional[ParsedEngineReport] = None,
    run_sim: bool = True,
    sim_seconds: float = 1.5,
) -> Dict[int, TurnDeepContext]:
    """Gather score context, unseen pool, board hotspots, and Macondo 2-ply sim details for mistake turns."""
    _fb, _lc, pre_turn_boards, _fs, pre_turn_scores = replay_board_and_score_states(game)
    ply_map = _player_turn_to_ply_map(game)
    contexts: Dict[int, TurnDeepContext] = {}

    for turn_num, player, mac_t, mag_t in _align_turns(macondo, magpie):
        ref = mac_t or mag_t
        if ref is None:
            continue
        ply = ply_map.get((player, turn_num))
        if ply is None or ply not in pre_turn_boards:
            continue
        pre_board = pre_turn_boards[ply]
        left_nm, left_sc, right_nm, right_sc = build_score_header(
            game, pre_turn_scores.get(ply, {}), left_player_nick=player
        )
        diff = left_sc - right_sc
        diff_str = f"{diff:+d}" if diff != 0 else "Tied"
        score_before = f"{left_nm} {left_sc} – {right_nm} {right_sc} ({diff_str})"
        unseen_summary = summarize_unseen_pool(pre_board, ref.rack)
        opp_endgame = (
            compute_unseen_tiles(pre_board, ref.rack) if ref.tiles_in_bag == 0 else None
        )

        is_mistake = any(
            t is not None and (not t.was_optimal) for t in (mac_t, mag_t)
        )
        cand_moves: List[str] = [ref.played_move]
        for t in (mac_t, mag_t):
            if t is not None and _canonical_move_key(t.optimal_move) not in {
                _canonical_move_key(m) for m in cand_moves
            }:
                cand_moves.append(t.optimal_move)

        hotspots: Dict[str, Tuple[str, ...]] = {}
        move_stats: Dict[str, Any] = {}
        if is_mistake or len(cand_moves) >= 2:
            for mv in cand_moves:
                hs = analyze_move_hotspots(pre_board, mv)
                if hs:
                    hotspots[mv] = hs
        if run_sim and ref.tiles_in_bag > 0:
            dur = sim_seconds if len(cand_moves) >= 2 else min(0.5, sim_seconds)
            try:
                move_stats = run_macondo_turn_sim_details(
                    gcg_path,
                    ply - 1,
                    cand_moves,
                    sim_seconds=dur,
                )
            except Exception:
                move_stats = {}

        contexts[turn_num] = TurnDeepContext(
            turn=turn_num,
            score_before=score_before,
            unseen_summary=unseen_summary,
            move_stats=move_stats,
            hotspots_by_move=hotspots,
            opponent_endgame_rack=opp_endgame,
        )
    return contexts


def _build_combined_coaching_context(
    game: GcgGame,
    macondo: Optional[ParsedEngineReport],
    magpie: Optional[ParsedEngineReport],
    *,
    deep_contexts: Optional[Dict[int, TurnDeepContext]] = None,
) -> Dict[str, Any]:
    """Build a compact JSON payload of both engines' metrics and turns for Gemini synthesis."""
    final_scores = {game.player1_nick: 0, game.player2_nick: 0}
    for ev in game.events:
        final_scores[ev.player] = ev.cumulative

    engines_summary: Dict[str, Any] = {}
    for report in (macondo, magpie):
        if report is None:
            continue
        engines_summary[report.engine_label] = {
            "version": report.engine_version,
            "summaries": [s.__dict__ for s in report.summaries],
        }

    turns_payload: List[Dict[str, Any]] = []
    for turn_num, player, mac_t, mag_t in _align_turns(macondo, magpie):
        ref = mac_t or mag_t
        assert ref is not None
        entry: Dict[str, Any] = {
            "turn": turn_num,
            "player": player,
            "phase": ref.phase,
            "tiles_in_bag": ref.tiles_in_bag,
            "rack": ref.rack,
            "played": ref.played_move,
            "played_score": ref.played_score,
            "played_leave": ref.played_leave or (mag_t.played_leave if mag_t else ""),
        }
        if ref.clock or (mag_t and mag_t.clock):
            entry["clock_remaining"] = ref.clock or (mag_t.clock if mag_t else None)
        if mac_t is not None:
            entry["macondo"] = {
                "optimal": mac_t.optimal_move,
                "optimal_score": mac_t.optimal_score,
                "optimal_leave": mac_t.optimal_leave,
                "loss": mac_t.loss,
                "equity_delta": mac_t.equity_delta,
                "severity": mac_t.severity,
            }
        if mag_t is not None:
            entry["magpie"] = {
                "played": mag_t.played_move,
                "played_score": mag_t.played_score,
                "optimal": mag_t.optimal_move,
                "optimal_score": mag_t.optimal_score,
                "optimal_leave": mag_t.optimal_leave,
                "loss": mag_t.loss,
                "equity_delta": mag_t.equity_delta,
                "severity": mag_t.severity,
            }
        if mac_t is not None and mag_t is not None:
            entry["engines_agree_on_optimal"] = (
                _canonical_move_key(mac_t.optimal_move)
                == _canonical_move_key(mag_t.optimal_move)
            )
        dc = (deep_contexts or {}).get(turn_num)
        if dc is not None:
            entry["score_before"] = dc.score_before
            entry["unseen_pool"] = dc.unseen_summary
            if dc.opponent_endgame_rack is not None:
                entry["opponent_endgame_rack"] = dc.opponent_endgame_rack
            if dc.hotspots_by_move:
                entry["board_hotspots"] = {
                    mv: list(notes) for mv, notes in dc.hotspots_by_move.items()
                }
            if dc.move_stats:
                entry["sim_details"] = {
                    st.move: {
                        "leave": st.leave,
                        "score": st.score,
                        "leave_value": st.leave_value,
                        "sim_win_pct": st.sim_win_pct,
                        "sim_equity": st.sim_equity,
                        "opp_mean_score": st.opp_mean_score,
                        "opp_bingo_pct": st.opp_bingo_pct,
                        "your_mean_score": st.your_mean_score,
                        "your_bingo_pct": st.your_bingo_pct,
                        "iterations": st.iterations,
                    }
                    for st in dc.move_stats.values()
                }
        turns_payload.append(entry)

    return {
        "game": {
            "lexicon": game.lexicon,
            "player1": game.player1_name,
            "player2": game.player2_name,
            "final_scores": final_scores,
        },
        "engines": engines_summary,
        "turns": turns_payload,
    }


def generate_combined_coaching(
    game: GcgGame,
    client: GeminiClient,
    *,
    macondo: Optional[ParsedEngineReport] = None,
    magpie: Optional[ParsedEngineReport] = None,
    deep_contexts: Optional[Dict[int, TurnDeepContext]] = None,
) -> CoachingNarrative:
    """Call Gemini once to synthesize a unified coaching narrative across both engines."""
    context = _build_combined_coaching_context(
        game, macondo, magpie, deep_contexts=deep_contexts
    )
    prompt = (
        f"{_COMBINED_COACH_PROMPT}\n\n"
        f"Structured dual-engine game analysis JSON:\n```json\n"
        f"{json.dumps(context, indent=2)}\n```\n"
    )
    data = client.generate_json_from_text(prompt, _COACHING_SCHEMA, temperature=0.2)

    moves_by_turn: Dict[int, List[str]] = {}
    for turn_num, _player, mac_t, mag_t in _align_turns(macondo, magpie):
        descs: List[str] = []
        for t in (mac_t, mag_t):
            if t is not None:
                descs.extend([t.played_move, t.optimal_move])
        moves_by_turn[turn_num] = descs

    turn_notes: Dict[int, str] = {}
    for item in data.get("turn_notes", []):
        note_text = str(item.get("note", "")).strip()
        if not note_text:
            continue
        t_num = int(item["turn"])
        turn_notes[t_num] = _repair_mangled_playthrough_words(
            note_text, moves_by_turn.get(t_num, [])
        )

    return CoachingNarrative(
        high_level_summary=str(data.get("high_level_summary", "")).strip(),
        key_takeaways=tuple(
            str(t).strip() for t in data.get("key_takeaways", []) if str(t).strip()
        ),
        clock_review=str(data.get("clock_review", "")).strip(),
        turn_notes=turn_notes,
    )


def _deterministic_fallback_coaching(
    macondo: Optional[ParsedEngineReport],
    magpie: Optional[ParsedEngineReport],
) -> CoachingNarrative:
    """Combine existing single-engine coaching notes without calling Gemini."""
    primary = macondo or magpie
    assert primary is not None
    turn_notes: Dict[int, str] = {}
    for turn_num, _player, mac_t, mag_t in _align_turns(macondo, magpie):
        parts: List[str] = []
        if mac_t and mac_t.coaching_note:
            if mag_t and mag_t.coaching_note:
                parts.append(f"Macondo: {mac_t.coaching_note}")
            else:
                parts.append(mac_t.coaching_note)
        if mag_t and mag_t.coaching_note:
            if mac_t and mac_t.coaching_note:
                parts.append(f"MAGPIE: {mag_t.coaching_note}")
            else:
                parts.append(mag_t.coaching_note)
        if parts:
            turn_notes[turn_num] = " ".join(parts)

    return CoachingNarrative(
        high_level_summary=primary.high_level_summary,
        key_takeaways=primary.key_takeaways,
        clock_review=primary.clock_review,
        turn_notes=turn_notes,
    )


def parse_existing_combined_coaching(md_text: str) -> Optional[CoachingNarrative]:
    """Extract an existing unified CoachingNarrative from a previously rendered analysis.md."""
    lines = md_text.splitlines()
    section = ""
    high_level: List[str] = []
    takeaways: List[str] = []
    clock_lines: List[str] = []
    turn_notes: Dict[int, str] = {}
    current_turn: Optional[int] = None

    for line in lines:
        if line.startswith("## "):
            section = line[3:].strip()
            current_turn = None
            continue
        stripped = line.strip()
        if section == "High-Level Summary" and stripped:
            high_level.append(stripped)
        elif section == "Key Mistake Patterns & Top Takeaways" and stripped:
            m_tk = re.match(r"^\d+\.\s+(.*)$", stripped)
            if m_tk:
                takeaways.append(m_tk.group(1).strip())
        elif section == "Clock & Time-Trouble Review" and stripped:
            clock_lines.append(stripped)
        elif section == "Turn-by-Turn Coaching Notes":
            m_hdr = re.match(r"^###\s+Turn\s+(\d+)\b", stripped)
            if m_hdr:
                current_turn = int(m_hdr.group(1))
            elif current_turn is not None and stripped.startswith("- **Coaching:**"):
                note_val = stripped.split("**Coaching:**", 1)[1].strip()
                if note_val:
                    turn_notes[current_turn] = note_val

    if not high_level and not turn_notes:
        return None
    return CoachingNarrative(
        high_level_summary=" ".join(high_level),
        key_takeaways=tuple(takeaways),
        clock_review=" ".join(clock_lines),
        turn_notes=turn_notes,
    )


_SEVERITY_RANK = {
    "OPTIMAL": 0,
    "SUBOPTIMAL": 1,
    "SMALL": 2,
    "MEDIUM": 3,
    "LARGE": 4,
}


def _worst_severity(
    mac_t: Optional[ParsedEngineTurn],
    mag_t: Optional[ParsedEngineTurn],
) -> str:
    """Return the most severe rating across available engines for coloring the Played move."""
    severities = [t.severity for t in (mac_t, mag_t) if t is not None]
    if not severities:
        return "OPTIMAL"
    return max(severities, key=lambda s: _SEVERITY_RANK.get(s, 1))


def ensure_combined_board_svgs(
    game: GcgGame,
    boards_dir: Path,
    *,
    macondo: Optional[ParsedEngineReport] = None,
    magpie: Optional[ParsedEngineReport] = None,
    deep_contexts: Optional[Dict[int, TurnDeepContext]] = None,
    include_severities: Optional[Sequence[str]] = None,
    relative_prefix: str = "./boards",
    overwrite: bool = False,
) -> Tuple[str, Dict[int, List[Tuple[str, str, int, str]]], Dict[int, str]]:
    """Ensure final, spoiler-free position, severity-colored Played, and Green Optimal heatmap SVGs exist."""
    boards_dir.mkdir(parents=True, exist_ok=True)
    final_board, _last_coords, pre_turn_boards, final_scores, pre_turn_scores = (
        replay_board_and_score_states(game)
    )
    aligned = _align_turns(macondo, magpie)
    focus_nick = aligned[0][1] if aligned else game.player1_nick

    final_svg_path = boards_dir / "final.svg"
    if overwrite or not final_svg_path.exists():
        final_svg_path.write_text(
            render_board_svg(
                final_board,
                score_header=build_score_header(
                    game, final_scores, left_player_nick=focus_nick
                ),
            ),
            encoding="utf-8",
        )
    final_rel = f"{relative_prefix}/final.svg"

    ply_map = _player_turn_to_ply_map(game)
    sev_set = (
        {s.upper() for s in include_severities} if include_severities is not None else None
    )
    # Map display_turn -> list of (label, move, score, svg_rel_path).
    turn_svgs: Dict[int, List[Tuple[str, str, int, str]]] = {}
    position_svgs: Dict[int, str] = {}

    for turn_num, player, mac_t, mag_t in aligned:
        if sev_set is not None:
            flagged = any(
                t is not None and (not t.was_optimal) and t.severity in sev_set
                for t in (mac_t, mag_t)
            )
            if not flagged:
                continue
        ply = ply_map.get((player, turn_num))
        if ply is None:
            continue
        pre_board = pre_turn_boards.get(ply)
        if pre_board is None:
            continue

        ref = mac_t or mag_t
        assert ref is not None
        score_hdr = build_score_header(
            game, pre_turn_scores.get(ply, {}), left_player_nick=player
        )
        position_svgs[turn_num] = ensure_position_board_svg(
            pre_board,
            ref.rack,
            turn_num,
            boards_dir,
            score_header=score_hdr,
            relative_prefix=relative_prefix,
            overwrite=overwrite,
        )

        dc = (deep_contexts or {}).get(turn_num)

        def _stat_for(mv: str):
            if dc is None:
                return None
            return dc.move_stats.get(_sim_canonical_key(mv))

        def _hm_plies_for(mv: str) -> Optional[Tuple[Tuple[Tuple[float, ...], ...], ...]]:
            st = _stat_for(mv)
            if st is None:
                return None
            if st.heatmaps_by_ply:
                return st.heatmaps_by_ply
            if st.opp_heatmap is not None:
                return (st.opp_heatmap,)
            return None

        def _card_for(mv: str, ref_moves: Sequence[str]):
            st = _stat_for(mv)
            if st is None:
                return None
            ref_sts = [rs for rm in ref_moves if (rs := _stat_for(rm)) is not None]
            lv_str = compute_move_leave(pre_board, ref.rack, mv)
            return build_sim_metrics_card(st, ref_sts, leave_str=lv_str)

        played_key = _canonical_move_key(ref.played_move)
        worst_sev = _worst_severity(mac_t, mag_t)
        entries: List[Tuple[str, str, int, str]] = []

        # Collect distinct optimal moves that differ from Played (or all if Played is optimal).
        opt_items: List[Tuple[str, ParsedEngineTurn]] = []
        if mac_t is not None and mag_t is not None:
            mac_key = _canonical_move_key(mac_t.optimal_move)
            mag_key = _canonical_move_key(mag_t.optimal_move)
            if mac_key == mag_key:
                opt_items.append(("Optimal (Macondo & MAGPIE)", mac_t))
            else:
                opt_items.append(("Macondo Optimal", mac_t))
                opt_items.append(("MAGPIE Optimal", mag_t))
        elif mac_t is not None:
            opt_items.append(("Optimal (Macondo)", mac_t))
        elif mag_t is not None:
            opt_items.append(("Optimal (MAGPIE)", mag_t))

        all_opt_same_as_played = all(
            _canonical_move_key(t.optimal_move) == played_key for _, t in opt_items
        )

        if all_opt_same_as_played and worst_sev == "OPTIMAL":
            # Single clean green SVG for an optimal turn.
            rel = ensure_turn_board_svg(
                pre_board,
                ref.rack,
                ref.played_move,
                ref.played_score,
                ref.played_move,
                ref.played_score,
                turn_num,
                boards_dir,
                score_header=score_hdr,
                highlight_severity="OPTIMAL",
                label_prefix="Optimal (Played)",
                heatmaps_by_ply=_hm_plies_for(ref.played_move),
                sim_metrics_card=_card_for(ref.played_move, []),
                show_played_overlay=False,
                include_score_leave_in_legend=True,
                relative_prefix=relative_prefix,
                overwrite=overwrite,
            )
            entries.append(("Optimal (Played)", ref.played_move, ref.played_score, rel))
        else:
            # Separate severity-colored Played SVG with dotted-green optimal overlay(s), heatmap, and delta card.
            sev_name = severity_display_name(worst_sev)
            played_label = f"Played ({sev_name})"
            opt_overlay_entries = [
                (
                    label,
                    opt_t.optimal_move,
                    format_move_legend_label(
                        pre_board, opt_t.rack, opt_t.optimal_move, opt_t.optimal_score
                    ),
                )
                for label, opt_t in opt_items
                if _canonical_move_key(opt_t.optimal_move) != played_key
            ]
            opt_ref_moves = [mv for _, mv, _ in opt_overlay_entries]
            if len(opt_overlay_entries) == 1:
                lbl_only, _mv_only, fmt_only = opt_overlay_entries[0]
                if lbl_only == "Macondo Optimal":
                    opt_overlay_legend: Optional[str] = f"Macondo: {fmt_only}"
                elif lbl_only == "MAGPIE Optimal":
                    opt_overlay_legend = f"MAGPIE: {fmt_only}"
                else:
                    opt_overlay_legend = f"Optimal: {fmt_only}"
            elif len(opt_overlay_entries) >= 2:
                parts_leg = [
                    f"{lbl.replace(' Optimal', '')}: {fmt_mv}"
                    for lbl, _mv, fmt_mv in opt_overlay_entries[:2]
                ]
                opt_overlay_legend = " / ".join(parts_leg)
            else:
                opt_overlay_legend = None

            rel_played = ensure_turn_board_svg(
                pre_board,
                ref.rack,
                ref.played_move,
                ref.played_score,
                ref.played_move,
                ref.played_score,
                turn_num,
                boards_dir,
                score_header=score_hdr,
                highlight_severity=worst_sev,
                label_prefix=played_label,
                heatmaps_by_ply=_hm_plies_for(ref.played_move),
                sim_metrics_card=_card_for(ref.played_move, opt_ref_moves),
                optimal_overlay_moves=opt_ref_moves,
                optimal_overlay_legend=opt_overlay_legend,
                show_played_overlay=False,
                include_score_leave_in_legend=True,
                filename_prefix="played",
                relative_prefix=relative_prefix,
                overwrite=overwrite,
            )
            entries.append((played_label, ref.played_move, ref.played_score, rel_played))

            # Separate green Optimal SVG(s) for any optimal move distinct from Played.
            for label, opt_t in opt_items:
                if _canonical_move_key(opt_t.optimal_move) == played_key:
                    continue
                svg_prefix = (
                    label
                    if label in ("Macondo Optimal", "MAGPIE Optimal")
                    else "Optimal"
                )
                rel_opt = ensure_turn_board_svg(
                    pre_board,
                    opt_t.rack,
                    opt_t.optimal_move,
                    opt_t.optimal_score,
                    opt_t.played_move,
                    opt_t.played_score,
                    turn_num,
                    boards_dir,
                    score_header=score_hdr,
                    highlight_severity="OPTIMAL",
                    label_prefix=svg_prefix,
                    heatmaps_by_ply=_hm_plies_for(opt_t.optimal_move),
                    sim_metrics_card=_card_for(opt_t.optimal_move, [ref.played_move]),
                    show_played_overlay=False,
                    include_score_leave_in_legend=True,
                    relative_prefix=relative_prefix,
                    overwrite=overwrite,
                )
                entries.append((label, opt_t.optimal_move, opt_t.optimal_score, rel_opt))

        if entries:
            turn_svgs[turn_num] = entries

    return final_rel, turn_svgs, position_svgs


def _format_move_with_score(move: str, score: int, leave: str = "") -> str:
    """Format a move with score and optional leave in Markdown."""
    leave_part = f", lv `{leave}`" if leave else ""
    return f"`{move}` ({score}{leave_part})"


def _format_table_engine_cell(turn: Optional[ParsedEngineTurn]) -> str:
    """Format one engine's cell in the unified Turn-by-Turn Engine Breakdown table."""
    if turn is None:
        return "-"
    badge = format_severity_badge(turn)
    if turn.was_optimal:
        if _canonical_move_key(turn.optimal_move) == _canonical_move_key(turn.played_move):
            return badge
        return f"{badge} (`{turn.optimal_move}`, {turn.optimal_score})"
    return f"{badge}: `{turn.optimal_move}` ({turn.optimal_score}, {turn.loss})"


def _format_rating_detail(turn: ParsedEngineTurn) -> str:
    """Format an engine's emoji rating with loss and optional equity delta."""
    badge = format_severity_badge(turn)
    if turn.was_optimal:
        return badge
    eq_part = f", {turn.equity_delta}" if turn.equity_delta else ""
    return f"{badge} ({turn.loss}{eq_part})"


def render_combined_markdown(
    game: GcgGame,
    *,
    macondo: Optional[ParsedEngineReport] = None,
    magpie: Optional[ParsedEngineReport] = None,
    coaching: Optional[CoachingNarrative] = None,
    final_board_svg: Optional[str] = None,
    turn_board_svgs: Optional[Dict[int, List[Tuple[str, str, int, str]]]] = None,
    turn_position_svgs: Optional[Dict[int, str]] = None,
    deep_contexts: Optional[Dict[int, TurnDeepContext]] = None,
    macondo_report_link: Optional[str] = "./analysis/macondo.md",
    magpie_report_link: Optional[str] = "./analysis/magpie.md",
) -> str:
    """Render the unified dual-engine Markdown coaching report."""
    final_scores = {game.player1_nick: 0, game.player2_nick: 0}
    for ev in game.events:
        final_scores[ev.player] = ev.cumulative

    lines: List[str] = []
    lines.append(
        f"# Scrabble Game Analysis: {game.player1_name} vs. {game.player2_name}"
    )
    lines.append("")
    lines.append(
        f"- **Final Score:** {game.player1_name} {final_scores[game.player1_nick]} – "
        f"{game.player2_name} {final_scores[game.player2_nick]}"
    )
    lines.append(f"- **Lexicon:** `{game.lexicon}`")

    engine_links: List[str] = []
    if macondo is not None:
        if macondo_report_link:
            engine_links.append(
                f"[Macondo (`{macondo.engine_version.replace('Macondo ', '')}`)]({macondo_report_link})"
            )
        else:
            engine_links.append(f"Macondo (`{macondo.engine_version.replace('Macondo ', '')}`)")
    if magpie is not None:
        if magpie_report_link:
            engine_links.append(f"[MAGPIE]({magpie_report_link})")
        else:
            engine_links.append("MAGPIE")
    if engine_links:
        lines.append(f"- **Individual Engine Reports:** {' · '.join(engine_links)}")
    lines.append("")

    # Engine Summary comparison table.
    summary_rows: List[Tuple[str, ParsedSummaryRow]] = []
    if macondo is not None:
        for s in macondo.summaries:
            summary_rows.append(("Macondo", s))
    if magpie is not None:
        for s in magpie.summaries:
            summary_rows.append(("MAGPIE", s))

    if summary_rows:
        lines.append("## Engine Summary")
        lines.append("")
        lines.append(
            "| Engine | Player | Turns | Optimal | Avg Win% Loss | Mistakes (S/M/L) | "
            "Mistake Index | Est. ELO | Available Bingos |"
        )
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for eng_name, s in summary_rows:
            lines.append(
                f"| {eng_name} | {s.player} | {s.turns} | {s.optimal} | "
                f"{s.avg_win_loss} | {s.mistakes_sml} | {s.mistake_index} | "
                f"{s.est_elo} | {s.available_bingos} |"
            )
        lines.append("")

    if final_board_svg:
        lines.append("## Final Board")
        lines.append("")
        lines.append(f"![Final Board]({final_board_svg})")
        lines.append("")

    aligned = _align_turns(macondo, magpie)
    has_clock = any(
        (mac_t and mac_t.clock) or (mag_t and mag_t.clock)
        for _turn, _player, mac_t, mag_t in aligned
    )
    has_mac = macondo is not None
    has_mag = magpie is not None

    lines.append("## Turn-by-Turn Engine Breakdown")
    lines.append("")
    header_cols = ["Turn", "Phase (Bag)", "Rack", "Played"]
    align_cols = [":---:", ":---", ":---", ":---"]
    if has_mac:
        header_cols.append("Macondo")
        align_cols.append(":---")
    if has_mag:
        header_cols.append("MAGPIE")
        align_cols.append(":---")
    if has_clock:
        header_cols.append("Clock")
        align_cols.append(":---:")
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("| " + " | ".join(align_cols) + " |")

    for turn_num, _player, mac_t, mag_t in aligned:
        ref = mac_t or mag_t
        assert ref is not None
        played_leave = ref.played_leave or (mag_t.played_leave if mag_t else "")
        played_cell = _format_move_with_score(ref.played_move, ref.played_score, played_leave)
        row_cells = [
            str(turn_num),
            f"{ref.phase} ({ref.tiles_in_bag})",
            f"`{ref.rack}`",
            played_cell,
        ]
        if has_mac:
            row_cells.append(_format_table_engine_cell(mac_t))
        if has_mag:
            row_cells.append(_format_table_engine_cell(mag_t))
        if has_clock:
            row_cells.append((mac_t.clock if mac_t and mac_t.clock else None) or (mag_t.clock if mag_t and mag_t.clock else None) or "-")
        lines.append("| " + " | ".join(row_cells) + " |")
    lines.append("")

    if coaching is not None:
        lines.append("---")
        lines.append("")
        if coaching.high_level_summary:
            lines.append("## High-Level Summary")
            lines.append("")
            lines.append(coaching.high_level_summary)
            lines.append("")
        if coaching.key_takeaways:
            lines.append("## Key Mistake Patterns & Top Takeaways")
            lines.append("")
            for idx, item in enumerate(coaching.key_takeaways, 1):
                lines.append(f"{idx}. {item}")
            lines.append("")
        if coaching.clock_review:
            lines.append("## Clock & Time-Trouble Review")
            lines.append("")
            lines.append(coaching.clock_review)
            lines.append("")

        lines.append("## Turn-by-Turn Coaching Notes")
        lines.append("")
        for turn_num, _player, mac_t, mag_t in aligned:
            ref = mac_t or mag_t
            assert ref is not None
            clock_str = (
                (mac_t.clock if mac_t and mac_t.clock else None)
                or (mag_t.clock if mag_t and mag_t.clock else None)
            )
            clock_suffix = f" | Clock: {clock_str}" if clock_str else ""
            lines.append(
                f"### Turn {turn_num} (`{ref.rack}` — {ref.phase}, Bag: {ref.tiles_in_bag}{clock_suffix})"
            )
            lines.append("")

            played_leave = ref.played_leave or (mag_t.played_leave if mag_t else "")
            played_str = _format_move_with_score(ref.played_move, ref.played_score, played_leave)

            # Build compact per-engine verdict string on the Played bullet.
            if mac_t is not None and mag_t is not None:
                if mac_t.was_optimal and mag_t.was_optimal:
                    verdict = "✅ Optimal"
                else:
                    verdict = (
                        f"Macondo: {_format_rating_detail(mac_t)} | "
                        f"MAGPIE: {_format_rating_detail(mag_t)}"
                    )
            else:
                only_t = mac_t or mag_t
                assert only_t is not None
                verdict = _format_rating_detail(only_t)
            lines.append(f"- **Played:** {played_str} — {verdict}")

            # Optimal play bullet(s): single bullet if engines agree, separate bullets if they disagree.
            if mac_t is not None and mag_t is not None:
                if _canonical_move_key(mac_t.optimal_move) == _canonical_move_key(mag_t.optimal_move):
                    opt_leave = mac_t.optimal_leave or mag_t.optimal_leave
                    opt_str = _format_move_with_score(
                        mac_t.optimal_move, mac_t.optimal_score, opt_leave
                    )
                    lines.append(f"- **Optimal:** {opt_str}")
                else:
                    mac_opt = _format_move_with_score(
                        mac_t.optimal_move, mac_t.optimal_score, mac_t.optimal_leave
                    )
                    mag_opt = _format_move_with_score(
                        mag_t.optimal_move, mag_t.optimal_score, mag_t.optimal_leave
                    )
                    lines.append(f"- **Optimal (Macondo):** {mac_opt}")
                    lines.append(f"- **Optimal (MAGPIE):** {mag_opt}")
            else:
                only_t = mac_t or mag_t
                assert only_t is not None
                opt_str = _format_move_with_score(
                    only_t.optimal_move, only_t.optimal_score, only_t.optimal_leave
                )
                lines.append(f"- **Optimal:** {opt_str}")

            note = coaching.turn_notes.get(turn_num)
            if note:
                lines.append(f"- **Coaching:** {note}")

            dc = (deep_contexts or {}).get(turn_num)
            if dc is not None and dc.move_stats:
                opt_targets: List[Tuple[str, str]] = []
                if mac_t is not None and mag_t is not None:
                    if _canonical_move_key(mac_t.optimal_move) == _canonical_move_key(
                        mag_t.optimal_move
                    ):
                        opt_targets.append(("Optimal", mac_t.optimal_move))
                    else:
                        if not mac_t.was_optimal:
                            opt_targets.append(("Macondo Opt", mac_t.optimal_move))
                        if not mag_t.was_optimal:
                            opt_targets.append(("MAGPIE Opt", mag_t.optimal_move))
                        if not opt_targets:
                            opt_targets.append(("Macondo Opt", mac_t.optimal_move))
                elif mac_t is not None:
                    opt_targets.append(("Optimal", mac_t.optimal_move))
                elif mag_t is not None:
                    opt_targets.append(("Optimal", mag_t.optimal_move))

                sim_table = format_sim_comparison_table(
                    ref.played_move, opt_targets, dc.move_stats
                )
                if sim_table:
                    lines.append("")
                    lines.append(sim_table)

            svgs = (turn_board_svgs or {}).get(turn_num)
            pos_svg = (turn_position_svgs or {}).get(turn_num)
            if svgs or pos_svg:
                lines.append("")
                lines.append("<details>")
                if svgs and len(svgs) == 1:
                    eng_label, opt_move, opt_score, svg_rel = svgs[0]
                    lines.append(
                        f"<summary>Board on Turn {turn_num} — {eng_label}: "
                        f"<code>{opt_move}</code> ({opt_score}) | Rack: <code>{ref.rack}</code></summary>"
                    )
                    if pos_svg:
                        lines.append("")
                        lines.append(
                            f"[Shareable position (no moves shown)]({pos_svg})"
                        )
                    lines.append("")
                    lines.append(f"![Turn {turn_num} Board: {opt_move}]({svg_rel})")
                elif svgs:
                    summary_parts = [
                        f"{eng_label}: <code>{opt_move}</code> ({opt_score})"
                        for eng_label, opt_move, opt_score, _svg_rel in svgs
                    ]
                    lines.append(
                        f"<summary>Boards on Turn {turn_num} — {' | '.join(summary_parts)} "
                        f"| Rack: <code>{ref.rack}</code></summary>"
                    )
                    if pos_svg:
                        lines.append("")
                        lines.append(
                            f"[Shareable position (no moves shown)]({pos_svg})"
                        )
                    for eng_label, opt_move, opt_score, svg_rel in svgs:
                        lines.append("")
                        lines.append(f"**{eng_label}:** `{opt_move}` ({opt_score})")
                        lines.append("")
                        lines.append(
                            f"![Turn {turn_num} Board ({eng_label}): {opt_move}]({svg_rel})"
                        )
                elif pos_svg:
                    lines.append(
                        f"<summary>Board on Turn {turn_num} — Rack: <code>{ref.rack}</code></summary>"
                    )
                    lines.append("")
                    lines.append(f"![Turn {turn_num} Position]({pos_svg})")
                lines.append("")
                lines.append("</details>")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def combine_game_directory(
    game_dir: Path,
    *,
    client: Optional[GeminiClient] = None,
    generate_boards: bool = True,
    overwrite_boards: bool = False,
    reuse_existing_coaching: bool = False,
    deep_analysis: bool = True,
    sim_seconds: float = 1.5,
    out_path: Optional[Path] = None,
) -> Path:
    """Combine available Macondo and MAGPIE reports in game_dir into a single analysis.md."""
    gcg_files = sorted(game_dir.glob("*.gcg"))
    if not gcg_files:
        raise FileNotFoundError(f"No .gcg file found in {game_dir}")
    gcg_path = gcg_files[0]
    game = parse_gcg(gcg_path.read_text(encoding="utf-8"))

    analysis_subdir = game_dir / "analysis"
    mac_path = (
        analysis_subdir / "macondo.md"
        if (analysis_subdir / "macondo.md").exists()
        else (game_dir / "macondo.md" if (game_dir / "macondo.md").exists() else None)
    )
    mag_path = (
        analysis_subdir / "magpie.md"
        if (analysis_subdir / "magpie.md").exists()
        else (game_dir / "magpie.md" if (game_dir / "magpie.md").exists() else None)
    )
    if mac_path is None and mag_path is None:
        raise FileNotFoundError(
            f"No macondo.md or magpie.md report found in {game_dir} or {analysis_subdir}"
        )

    macondo = (
        parse_engine_markdown(mac_path.read_text(encoding="utf-8"), engine_key="macondo")
        if mac_path is not None
        else None
    )
    magpie = (
        parse_engine_markdown(mag_path.read_text(encoding="utf-8"), engine_key="magpie")
        if mag_path is not None
        else None
    )

    deep_contexts: Optional[Dict[int, TurnDeepContext]] = None
    if deep_analysis:
        deep_contexts = collect_turn_deep_contexts(
            gcg_path,
            game,
            macondo=macondo,
            magpie=magpie,
            run_sim=True,
            sim_seconds=sim_seconds,
        )

    final_svg: Optional[str] = None
    turn_svgs: Optional[Dict[int, List[Tuple[str, str, int, str]]]] = None
    position_svgs: Optional[Dict[int, str]] = None
    if generate_boards:
        final_svg, turn_svgs, position_svgs = ensure_combined_board_svgs(
            game,
            game_dir / "boards",
            macondo=macondo,
            magpie=magpie,
            deep_contexts=deep_contexts,
            relative_prefix="./boards",
            overwrite=overwrite_boards,
        )

    target = out_path or (game_dir / "analysis.md")
    coaching: Optional[CoachingNarrative] = None
    if reuse_existing_coaching and target.exists():
        coaching = parse_existing_combined_coaching(target.read_text(encoding="utf-8"))
    if coaching is None:
        if client is not None:
            coaching = generate_combined_coaching(
                game,
                client,
                macondo=macondo,
                magpie=magpie,
                deep_contexts=deep_contexts,
            )
        else:
            coaching = _deterministic_fallback_coaching(macondo, magpie)

    mac_rel = (
        f"./{mac_path.relative_to(game_dir).as_posix()}" if mac_path is not None else None
    )
    mag_rel = (
        f"./{mag_path.relative_to(game_dir).as_posix()}" if mag_path is not None else None
    )

    report = render_combined_markdown(
        game,
        macondo=macondo,
        magpie=magpie,
        coaching=coaching,
        final_board_svg=final_svg,
        turn_board_svgs=turn_svgs,
        turn_position_svgs=position_svgs,
        deep_contexts=deep_contexts,
        macondo_report_link=mac_rel,
        magpie_report_link=mag_rel,
    )
    target.write_text(report, encoding="utf-8")
    return target
