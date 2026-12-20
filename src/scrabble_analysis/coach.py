"""Deterministic Markdown tables, Gemini coaching synthesis, and .gcg #note annotation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from scrabble_analysis.analyze import (
    CandidatePlay,
    GameAnalysis,
    TurnAnalysis,
    format_clock_mmss,
)
from scrabble_analysis.board import BOARD_SIZE, Board, Direction, Placement, parse_coord
from scrabble_analysis.extract import GeminiClient
from scrabble_analysis.gcg import EventKind, GcgGame

_STRUCTURED_COACH_PROMPT = """You are an expert tournament Scrabble coach (2000+ CSW/NWL/WOW level) writing a post-game analysis for an experienced tournament player.
Avoid beginner advice. Focus on concrete Scrabble strategy:
- Rack leave quality, vowel/consonant balance, duplicate shedding, Q/power-tile handling, and exchange vs. play decisions.
- Board geometry, opening/closing triple-word lanes, and score-aware play.
- Pre-endgame (PEG) and endgame tempo, spread preservation, and tile tracking.
- Time management: whenever clock_remaining / in_time_trouble are present, explicitly note whether mistakes occurred in time trouble (<= 3:00 left) or after burning heavy clock time.
- Unchallenged phonies in MAGPIE: if a played move ends with an asterisk (e.g., "N1 SuNSAFE*") and has a score of 0, it means the player played an unchallenged phony that stayed on the board, and MAGPIE evaluated it as if a perfect opponent had challenged it off (0 points, lost turn). Explain it as a risky unchallenged phony rather than calling it a "zero-score dead turn" or "blocked play".

Tone and calibration:
- Be candid, objective, and matter-of-fact, like a peer reviewing a game over the board.
- Avoid flattery, hype, and sports-commentator praise. Do NOT use words like "brilliant", "exceptional", "mastery", "commanding", "impressive", "sharp", "superb", or "strong performance".
- Calibrate your assessment strictly to the engine metrics (mistake index, average win% loss, estimated ELO, and medium/large mistake counts). If the player made multiple medium or large mistakes, state plainly that the game had costly inaccuracies—even if they won.
- Do not over-praise routine or forced optimal plays; simply note what made the play correct (e.g., leave, scoring, or board control).

Use ONLY the exact moves, scores, leaves, win probabilities, equities, spreads, and clock times provided in the JSON data below. Do not invent coordinates or moves not in the data.
Move notation: whenever you refer to a move from the JSON (played, optimal, or candidate), copy its word spelling VERBATIM, preserving parentheses around play-through tiles and lowercase blank letters (for example, write "15F pI(C)A(Y)UNES", "13I JEF(E)S", "3B jANnIES"). NEVER strip parentheses, drop parenthesized letters, or re-spell move words.

Return JSON with:
- high_level_summary: 3-4 concise, objective sentences summarizing the final result, overall accuracy calibrated to the engine numbers, and the main errors or turning points.
- key_takeaways: list of 3 concrete, actionable strategic takeaways grounded in the specific mistakes from this game (each 1-2 sentences).
- clock_review: 2-3 matter-of-fact sentences reviewing clock usage and any time-trouble mistakes (or noting no clock times were recorded).
- turn_notes: one concise, matter-of-fact 1-2 sentence coaching note for EVERY turn in the input turns list (referencing the turn number and explaining the concrete strategic tradeoff without hype).
"""

_COACHING_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "high_level_summary": {"type": "STRING"},
        "key_takeaways": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
        },
        "clock_review": {"type": "STRING"},
        "turn_notes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "turn": {"type": "INTEGER"},
                    "note": {"type": "STRING"},
                },
                "required": ["turn", "note"],
            },
        },
    },
    "required": ["high_level_summary", "key_takeaways", "clock_review", "turn_notes"],
}


@dataclass(frozen=True)
class CoachingNarrative:
    """Structured narrative coaching output used for both Markdown reports and .gcg #notes."""

    high_level_summary: str
    key_takeaways: Tuple[str, ...] = ()
    clock_review: str = ""
    turn_notes: Dict[int, str] = field(default_factory=dict)


def _format_loss(turn: TurnAnalysis) -> str:
    """Format win-probability or spread loss for display in a Markdown or ASCII table."""
    if turn.was_optimal:
        return "0.0%"
    if turn.phase == "Endgame" and turn.spread_loss is not None:
        return f"+{turn.spread_loss:g} pts"
    if turn.phase == "PEG" and turn.spread_loss is not None:
        wp = f"{(turn.win_prob_loss or 0.0) * 100:.1f}%"
        return f"{wp} (+{turn.spread_loss:g})"
    if turn.win_prob_loss is not None:
        return f"{turn.win_prob_loss * 100:.1f}%"
    if turn.spread_loss is not None:
        return f"+{turn.spread_loss:g} pts"
    return "-"


def _find_play(turn: TurnAnalysis, move_desc: str) -> Optional[CandidatePlay]:
    """Look up the CandidatePlay matching move_desc in turn.top_plays."""
    for play in turn.top_plays:
        if play.move == move_desc:
            return play
    return None


def _find_leave(turn: TurnAnalysis, move_desc: str) -> str:
    """Look up the leave string for move_desc in turn.top_plays."""
    play = _find_play(turn, move_desc)
    return play.leave if play is not None else ""


def _equity_loss(turn: TurnAnalysis) -> Optional[float]:
    """Compute positive equity loss (optimal equity minus played equity) when available."""
    opt = _find_play(turn, turn.optimal_move)
    played = _find_play(turn, turn.played_move)
    if opt is None or played is None:
        return None
    if opt.equity is not None and played.equity is not None:
        return opt.equity - played.equity
    if opt.avg_spread is not None and played.avg_spread is not None:
        return opt.avg_spread - played.avg_spread
    return None


def _better_alternatives(turn: TurnAnalysis, limit: int = 2) -> List[CandidatePlay]:
    """Return up to limit alternate candidate plays that outrank the played move."""
    played = _find_play(turn, turn.played_move)
    alts: List[CandidatePlay] = []
    for play in turn.top_plays:
        if play.move in (turn.optimal_move, turn.played_move):
            continue
        if played is not None:
            if play.win_prob is not None and played.win_prob is not None:
                if play.win_prob <= played.win_prob:
                    continue
            elif play.avg_spread is not None and played.avg_spread is not None:
                if play.avg_spread <= played.avg_spread:
                    continue
        alts.append(play)
        if len(alts) >= limit:
            break
    return alts


def _display_turn_numbers(
    analysis: GameAnalysis,
    game: Optional[GcgGame] = None,
) -> Dict[int, int]:
    """Map Macondo 1-based ply indices to Scrabble full-turn numbers (both players' 1st play = Turn 1)."""
    mapping: Dict[int, int] = {}
    if game is not None:
        turn_counter = 0
        player_turns: Dict[str, int] = {}
        for ev in game.events:
            if ev.kind in (
                EventKind.PLAY,
                EventKind.EXCHANGE,
                EventKind.PASS,
                EventKind.CHALLENGE_BONUS,
                EventKind.PHONY_WITHDRAWAL,
            ):
                turn_counter += 1
                if ev.kind in (EventKind.PLAY, EventKind.EXCHANGE, EventKind.PASS):
                    player_turns[ev.player] = player_turns.get(ev.player, 0) + 1
                mapping[turn_counter] = player_turns.get(ev.player, 1)
        return mapping

    # Fallback when GcgGame is unavailable: convert 1-based ply to full-turn number.
    for t in analysis.turns:
        mapping[t.turn_number] = (t.turn_number + 1) // 2
    return mapping


def _board_states_by_turn(game: Optional[GcgGame]) -> Dict[int, Board]:
    """Replay a GcgGame and snapshot the board state immediately before each Macondo turn."""
    if game is None:
        return {}
    board = Board()
    boards: Dict[int, Board] = {}
    turn_counter = 0
    last_result = None
    for ev in game.events:
        if ev.kind in (
            EventKind.PLAY,
            EventKind.EXCHANGE,
            EventKind.PASS,
            EventKind.CHALLENGE_BONUS,
            EventKind.PHONY_WITHDRAWAL,
        ):
            turn_counter += 1
            boards[turn_counter] = board.copy()
        if ev.kind == EventKind.PLAY and ev.coord and ev.word:
            try:
                row, col, direction = parse_coord(ev.coord)
                last_result = board.apply_placement(Placement(row, col, direction, ev.word))
            except ValueError:
                last_result = None
        elif ev.kind == EventKind.PHONY_WITHDRAWAL and last_result is not None:
            board.undo_placement(last_result)
            last_result = None
    return boards


def format_move_with_playthrough(move_desc: str, board: Optional[Board]) -> str:
    """Replace play-through dots with parenthesized board letters for human-readable notes."""
    if board is None or "." not in move_desc:
        return move_desc
    parts = move_desc.strip().split(None, 1)
    if len(parts) != 2:
        return move_desc
    coord, word = parts
    try:
        row, col, direction = parse_coord(coord)
    except ValueError:
        return move_desc

    dr, dc = (0, 1) if direction == Direction.ACROSS else (1, 0)
    out: List[str] = []
    through_buf: List[str] = []
    for idx, ch in enumerate(word):
        r = row + dr * idx
        c = col + dc * idx
        if ch == ".":
            existing = (
                board.get(r, c)
                if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE
                else None
            )
            if existing is not None:
                through_buf.append(existing)
            else:
                if through_buf:
                    out.append(f"({''.join(through_buf)})")
                    through_buf.clear()
                out.append(".")
        else:
            if through_buf:
                out.append(f"({''.join(through_buf)})")
                through_buf.clear()
            out.append(ch)
    if through_buf:
        out.append(f"({''.join(through_buf)})")
    return f"{coord} {''.join(out)}"


def _format_candidate_brief(play: CandidatePlay, board: Optional[Board] = None) -> str:
    """Format a candidate play compactly with score and optional leave."""
    leave_part = f", lv {play.leave}" if play.leave else ""
    move_str = format_move_with_playthrough(play.move, board)
    return f"{move_str} ({play.score}{leave_part})"


def render_deterministic_summary(
    analysis: GameAnalysis,
    *,
    game: Optional[GcgGame] = None,
    final_board_svg: Optional[str] = None,
) -> str:
    """Render exact Macondo summary metrics and turn-by-turn tables as Markdown."""
    lines: List[str] = []

    if game is not None:
        final_scores = {game.player1_nick: 0, game.player2_nick: 0}
        for ev in game.events:
            final_scores[ev.player] = ev.cumulative
        lines.append(
            f"# Scrabble Game Analysis: {game.player1_name} vs. {game.player2_name}"
        )
        lines.append("")
        lines.append(
            f"- **Final Score:** {game.player1_name} {final_scores[game.player1_nick]} – "
            f"{game.player2_name} {final_scores[game.player2_nick]}"
        )
        lines.append(f"- **Lexicon:** `{game.lexicon}`")
    else:
        lines.append("# Scrabble Game Analysis")
        lines.append("")

    if analysis.analyzer_version:
        if analysis.analyzer_version.lower().startswith("magpie"):
            lines.append(f"- **Engine:** `{analysis.analyzer_version}`")
        else:
            lines.append(f"- **Engine:** Macondo `{analysis.analyzer_version}`")
    lines.append("")

    if analysis.summaries:
        lines.append("## Engine Summary")
        lines.append("")
        lines.append(
            "| Player | Turns | Optimal | Avg Win% Loss | Mistakes (S/M/L) | "
            "Mistake Index | Est. ELO | Available Bingos |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for s in analysis.summaries:
            elo = str(s.estimated_elo) if s.estimated_elo is not None else "-"
            bingos = str(s.available_bingos) if s.available_bingos is not None else "-"
            lines.append(
                f"| {s.player} | {s.turns_played} | {s.optimal_moves} | "
                f"{s.avg_win_prob_loss * 100:.1f}% | "
                f"{s.small_mistakes}/{s.medium_mistakes}/{s.large_mistakes} | "
                f"{s.mistake_index:.2f} | {elo} | {bingos} |"
            )
        lines.append("")

    if final_board_svg:
        lines.append("## Final Board")
        lines.append("")
        lines.append(f"![Final Board]({final_board_svg})")
        lines.append("")

    has_clock = any(t.clock_remaining_seconds is not None for t in analysis.turns)
    lines.append("## Turn-by-Turn Engine Breakdown")
    lines.append("")
    if has_clock:
        lines.append(
            "| Turn | Player | Phase (Bag) | Rack | Played | Optimal | Loss | Mistake | Clock |"
        )
        lines.append("| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |")
    else:
        lines.append(
            "| Turn | Player | Phase (Bag) | Rack | Played | Optimal | Loss | Mistake |"
        )
        lines.append("| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: |")

    boards = _board_states_by_turn(game)
    display_turns = _display_turn_numbers(analysis, game)
    for t in analysis.turns:
        board = boards.get(t.turn_number)
        disp_turn = display_turns.get(t.turn_number, t.turn_number)
        played_leave = _find_leave(t, t.played_move)
        opt_leave = _find_leave(t, t.optimal_move)
        played_disp = format_move_with_playthrough(t.played_move, board)
        opt_disp = format_move_with_playthrough(t.optimal_move, board)
        played_cell = (
            f"`{played_disp}` ({t.played_score}"
            + (f", lv `{played_leave}`" if played_leave else "")
            + ")"
        )
        opt_cell = (
            f"`{opt_disp}` ({t.optimal_score}"
            + (f", lv `{opt_leave}`" if opt_leave else "")
            + ")"
        )
        sev = "-" if t.was_optimal else t.mistake_size.title()
        base = (
            f"| {disp_turn} | {t.player} | {t.phase} ({t.tiles_in_bag}) | "
            f"`{t.rack}` | {played_cell} | {opt_cell} | {_format_loss(t)} | {sev} |"
        )
        if has_clock:
            clock_str = format_clock_mmss(t.clock_remaining_seconds)
            if t.in_time_trouble:
                clock_str = f"⏱️ {clock_str}"
            base += f" {clock_str} |"
        lines.append(base)

    lines.append("")
    return "\n".join(lines)


def _build_coaching_context(
    analysis: GameAnalysis,
    *,
    game: Optional[GcgGame] = None,
    focus_player: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a compact JSON payload of engine facts and clock data for Gemini synthesis."""
    context: Dict[str, Any] = {
        "focus_player": focus_player,
        "summaries": [s.__dict__ for s in analysis.summaries],
        "turns": [],
    }
    if game is not None:
        final_scores = {game.player1_nick: 0, game.player2_nick: 0}
        for ev in game.events:
            final_scores[ev.player] = ev.cumulative
        context["game"] = {
            "lexicon": game.lexicon,
            "player1": game.player1_name,
            "player2": game.player2_name,
            "final_scores": final_scores,
        }

    boards = _board_states_by_turn(game)
    display_turns = _display_turn_numbers(analysis, game)
    for t in analysis.turns:
        board = boards.get(t.turn_number)
        disp_turn = display_turns.get(t.turn_number, t.turn_number)
        top_summary = []
        for play in t.top_plays[:4]:
            entry: Dict[str, Any] = {
                "move": format_move_with_playthrough(play.move, board),
                "score": play.score,
                "leave": play.leave,
                "is_played": play.is_played,
            }
            if play.win_prob is not None:
                entry["win_prob_pct"] = round(play.win_prob * 100, 2)
            if play.equity is not None:
                entry["equity"] = round(play.equity, 2)
            if play.avg_spread is not None:
                entry["avg_spread"] = round(play.avg_spread, 2)
            top_summary.append(entry)

        eq_loss = _equity_loss(t)
        turn_entry: Dict[str, Any] = {
            "turn": disp_turn,
            "player": t.player,
            "phase": t.phase,
            "tiles_in_bag": t.tiles_in_bag,
            "rack": t.rack,
            "played": format_move_with_playthrough(t.played_move, board),
            "played_score": t.played_score,
            "optimal": format_move_with_playthrough(t.optimal_move, board),
            "optimal_score": t.optimal_score,
            "mistake": t.mistake_size,
            "win_prob_loss_pct": (
                round(t.win_prob_loss * 100, 2) if t.win_prob_loss is not None else None
            ),
            "equity_loss": round(eq_loss, 2) if eq_loss is not None else None,
            "spread_loss": t.spread_loss,
            "top_candidates": top_summary,
        }
        if t.endgame_pv:
            turn_entry["endgame_pv"] = list(t.endgame_pv)
        if t.clock_remaining_seconds is not None:
            turn_entry["clock_remaining"] = format_clock_mmss(t.clock_remaining_seconds)
            turn_entry["clock_remaining_seconds"] = t.clock_remaining_seconds
            turn_entry["in_time_trouble"] = t.in_time_trouble
        if t.time_spent_seconds is not None:
            turn_entry["time_spent_seconds"] = t.time_spent_seconds
        context["turns"].append(turn_entry)

    return context


def _repair_mangled_playthrough_words(
    note: str,
    move_descs: List[str],
) -> str:
    """Replace any coaching-note word where the LLM accidentally dropped parenthesized play-through letters."""
    if not note or not move_descs:
        return note
    # Collect exact move words (second token of '<coord> <word>') with parenthesized segments.
    all_plain_words = set()
    parenthesized_words: List[str] = []
    for desc in move_descs:
        parts = desc.strip().split(None, 1)
        if len(parts) != 2:
            continue
        word = parts[1].rstrip("*")
        all_plain_words.add(re.sub(r"[()]", "", word).upper())
        if "(" in word and ")" in word:
            parenthesized_words.append(word)

    repaired = note
    for word in parenthesized_words:
        # Split into alternating literal and '(...)' segments.
        segments = re.split(r"(\([^)]+\))", word)
        paren_indices = [
            i for i, seg in enumerate(segments) if seg.startswith("(") and seg.endswith(")")
        ]
        if not paren_indices or len(paren_indices) > 4:
            continue
        # Generate every variant formed by dropping one or more parenthesized groups.
        for mask in range(1, 1 << len(paren_indices)):
            dropped = {
                paren_indices[bit]
                for bit in range(len(paren_indices))
                if (mask >> bit) & 1
            }
            variant = "".join(
                ""
                if idx in dropped
                else (seg[1:-1] if seg.startswith("(") and seg.endswith(")") else seg)
                for idx, seg in enumerate(segments)
            ).upper()
            if len(variant) < 4 or variant in all_plain_words:
                continue
            # Use negative lookarounds including parentheses so already-correct '(N)ITID' is never re-matched.
            repaired = re.sub(
                rf"(?<![A-Za-z()]){re.escape(variant)}(?![A-Za-z()])",
                word,
                repaired,
                flags=re.IGNORECASE,
            )
    return repaired


def generate_structured_coaching(
    analysis: GameAnalysis,
    client: GeminiClient,
    *,
    game: Optional[GcgGame] = None,
    focus_player: Optional[str] = None,
) -> CoachingNarrative:
    """Call Gemini to produce structured summary, takeaways, clock review, and per-turn notes."""
    context = _build_coaching_context(analysis, game=game, focus_player=focus_player)
    prompt = (
        f"{_STRUCTURED_COACH_PROMPT}\n\n"
        f"Structured game analysis JSON:\n```json\n"
        f"{json.dumps(context, indent=2)}\n```\n"
    )
    data = client.generate_json_from_text(prompt, _COACHING_SCHEMA, temperature=0.2)
    display_turns = _display_turn_numbers(analysis, game)
    # Map full-turn numbers returned by Gemini back to Macondo's internal ply keys.
    display_to_plies: Dict[int, List[int]] = {}
    for t in analysis.turns:
        disp = display_turns.get(t.turn_number, t.turn_number)
        display_to_plies.setdefault(disp, []).append(t.turn_number)
    boards = _board_states_by_turn(game)
    moves_by_ply: Dict[int, List[str]] = {}
    for t in analysis.turns:
        board = boards.get(t.turn_number)
        descs = [
            format_move_with_playthrough(t.played_move, board),
            format_move_with_playthrough(t.optimal_move, board),
        ]
        descs.extend(
            format_move_with_playthrough(p.move, board) for p in t.top_plays[:4]
        )
        moves_by_ply[t.turn_number] = descs

    turn_notes: Dict[int, str] = {}
    for item in data.get("turn_notes", []):
        note_text = str(item.get("note", "")).strip()
        if not note_text:
            continue
        disp = int(item["turn"])
        plies = display_to_plies.get(disp)
        if plies:
            ply = plies.pop(0)
            turn_notes[ply] = _repair_mangled_playthrough_words(
                note_text, moves_by_ply.get(ply, [])
            )
        else:
            turn_notes[disp] = note_text
    return CoachingNarrative(
        high_level_summary=str(data.get("high_level_summary", "")).strip(),
        key_takeaways=tuple(
            str(t).strip() for t in data.get("key_takeaways", []) if str(t).strip()
        ),
        clock_review=str(data.get("clock_review", "")).strip(),
        turn_notes=turn_notes,
    )


def render_coaching_markdown(
    analysis: GameAnalysis,
    *,
    game: Optional[GcgGame] = None,
    coaching: Optional[CoachingNarrative] = None,
    final_board_svg: Optional[str] = None,
    turn_board_svgs: Optional[Dict[int, str]] = None,
) -> str:
    """Render the complete Markdown coaching report from deterministic stats and narrative."""
    deterministic = render_deterministic_summary(
        analysis,
        game=game,
        final_board_svg=final_board_svg,
    )
    if coaching is None:
        return deterministic

    lines = [deterministic, "---", ""]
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
    boards = _board_states_by_turn(game)
    display_turns = _display_turn_numbers(analysis, game)
    for t in analysis.turns:
        disp_turn = display_turns.get(t.turn_number, t.turn_number)
        note = coaching.turn_notes.get(t.turn_number)
        if not note:
            continue
        board = boards.get(t.turn_number)
        played_disp = format_move_with_playthrough(t.played_move, board)
        opt_disp = format_move_with_playthrough(t.optimal_move, board)
        loss_str = _format_loss(t)
        eq_loss = _equity_loss(t)
        eq_str = (
            f", {-eq_loss:+.1f} eq"
            if eq_loss is not None and not t.was_optimal and abs(eq_loss) >= 0.05
            else ""
        )
        clock_part = (
            f" | Clock: {format_clock_mmss(t.clock_remaining_seconds)}"
            + (" (Time Trouble)" if t.in_time_trouble else "")
            if t.clock_remaining_seconds is not None
            else ""
        )
        sev_label = "Suboptimal" if t.mistake_size == "NONE" else t.mistake_size.title()
        sev = "Optimal" if t.was_optimal else f"{sev_label} ({loss_str}{eq_str})"
        lines.append(
            f"- **Turn {disp_turn} (`{t.rack}` — {sev}{clock_part}):** "
            f"Played `{played_disp}` ({t.played_score}) vs. Optimal `{opt_disp}` ({t.optimal_score}). {note}"
        )
        svg_rel = (turn_board_svgs or {}).get(t.turn_number)
        if svg_rel:
            lines.append("")
            lines.append("  <details>")
            lines.append(
                f"  <summary>Board on Turn {disp_turn} — Optimal: <code>{opt_disp}</code> "
                f"({t.optimal_score}) | Rack: <code>{t.rack}</code></summary>"
            )
            lines.append("")
            lines.append(f"  ![Turn {disp_turn} Board: {opt_disp}]({svg_rel})")
            lines.append("")
            lines.append("  </details>")
            lines.append("")
    lines.append("")
    return "\n".join(lines)


def generate_coaching_report(
    analysis: GameAnalysis,
    *,
    game: Optional[GcgGame] = None,
    client: Optional[GeminiClient] = None,
    focus_player: Optional[str] = None,
) -> str:
    """Combine deterministic Macondo tables with optional Gemini coaching commentary."""
    coaching = (
        generate_structured_coaching(
            analysis,
            client,
            game=game,
            focus_player=focus_player,
        )
        if client is not None
        else None
    )
    return render_coaching_markdown(analysis, game=game, coaching=coaching)


def _format_turn_clock_note(turn: TurnAnalysis) -> Optional[str]:
    """Format the standalone [Clock: ...] #note line for a turn, or None if unavailable."""
    if turn.clock_remaining_seconds is None:
        return None
    clock_str = format_clock_mmss(turn.clock_remaining_seconds)
    if turn.in_time_trouble:
        return f"[Clock: {clock_str}, TIME TROUBLE]"
    return f"[Clock: {clock_str}]"


def _format_turn_engine_notes(
    turn: TurnAnalysis,
    tag: str,
    *,
    board: Optional[Board] = None,
    coaching_note: Optional[str] = None,
) -> List[str]:
    """Format multi-line per-turn #note lines for one engine without clock info."""
    lines: List[str] = [f"[{tag}]"]
    played_disp = format_move_with_playthrough(turn.played_move, board)
    if turn.was_optimal:
        lines.append(
            f"Optimal. Played {played_disp} ({turn.played_score}, 0.0% win% loss)."
        )
    else:
        metrics: List[str] = []
        if turn.win_prob_loss is not None and turn.phase != "Endgame":
            metrics.append(f"-{turn.win_prob_loss * 100:.1f}% win%")
        eq_loss = _equity_loss(turn)
        if eq_loss is not None and turn.phase not in ("Endgame", "PEG") and abs(eq_loss) >= 0.05:
            metrics.append(f"{-eq_loss:+.1f} eq")
        if turn.spread_loss is not None and turn.spread_loss > 0:
            metrics.append(f"-{turn.spread_loss:g} spread")
        metric_str = f" ({', '.join(metrics)})" if metrics else ""

        opt_play = _find_play(turn, turn.optimal_move)
        opt_disp = format_move_with_playthrough(turn.optimal_move, board)
        best_str = (
            _format_candidate_brief(opt_play, board=board)
            if opt_play is not None
            else f"{opt_disp} ({turn.optimal_score})"
        )

        if turn.mistake_size == "NONE":
            lines.append(f"Suboptimal{metric_str}.")
        else:
            lines.append(f"{turn.mistake_size.title()} mistake{metric_str}.")
        lines.append(f"Best: {best_str}.")

        alts = _better_alternatives(turn, limit=2)
        if alts:
            alt_list = ", ".join(_format_candidate_brief(a, board=board) for a in alts)
            lines.append(f"Alt: {alt_list}.")

    if coaching_note:
        lines.append(coaching_note)
    return lines


def _strip_turn_auto_notes(notes: List[str], tag: str) -> List[str]:
    """Remove previously generated [tag] per-turn notes while preserving manual notes, clock, and other engines."""
    tag_header = f"[{tag}]"
    legacy_prefix = f"[{tag}] "
    cleaned: List[str] = []
    in_tag_section = False
    for line in notes:
        stripped = line.strip()
        if stripped == tag_header:
            while cleaned and not cleaned[-1].strip():
                cleaned.pop()
            in_tag_section = True
            continue
        if stripped.startswith(legacy_prefix):
            continue
        if in_tag_section:
            if not stripped:
                in_tag_section = False
                continue
            if stripped.startswith("[") and stripped.endswith("]"):
                in_tag_section = False
                if cleaned and cleaned[-1].strip():
                    cleaned.append("")
                cleaned.append(line)
                continue
            continue
        if not stripped and (not cleaned or not cleaned[-1].strip()):
            continue
        cleaned.append(line)
    while cleaned and not cleaned[-1].strip():
        cleaned.pop()
    return cleaned


def _upsert_turn_clock_note(notes: List[str], clock_note: Optional[str]) -> List[str]:
    """Place a single [Clock: ...] #note ahead of engine sections when clock info is available."""
    if clock_note is None:
        return notes
    # Remove any prior [Clock: ...] line and collapse orphaned blank lines.
    without_clock: List[str] = []
    for line in notes:
        stripped = line.strip()
        if stripped.startswith("[Clock:"):
            continue
        if not stripped and (not without_clock or not without_clock[-1].strip()):
            continue
        without_clock.append(line)
    while without_clock and not without_clock[-1].strip():
        without_clock.pop()

    # Insert [Clock: ...] immediately before the first [Engine] section, or at the end.
    first_engine_idx = next(
        (
            i
            for i, line in enumerate(without_clock)
            if line.strip().startswith("[") and line.strip().endswith("]")
        ),
        len(without_clock),
    )
    before = list(without_clock[:first_engine_idx])
    while before and not before[-1].strip():
        before.pop()
    after = list(without_clock[first_engine_idx:])
    while after and not after[0].strip():
        after.pop(0)

    result = before + [clock_note]
    if after:
        result.append("")
        result.extend(after)
    return result


def _is_summary_block_line(stripped: str) -> bool:
    """Return True if a note line belongs to an auto-generated end-of-game summary block."""
    if not stripped:
        return True
    if stripped.startswith(("===", "---", "Summary:", "Clock:")):
        return True
    if re.match(r"^Takeaway\s+\d+:", stripped):
        return True
    if re.match(r"^(Turn|Player|\d+)\s+", stripped):
        return True
    # Match a player summary row such as "MikeThelen       12     4     4.7% ...".
    if re.match(r"^\S+\s+\d+\s+\d+\s+[\d.]+%", stripped):
        return True
    return False


def _engine_label_from_tag(tag: str) -> str:
    """Extract the engine display label (e.g. 'Macondo' or 'MAGPIE') from a #note tag."""
    return tag.split("+", 1)[0].strip()


def _matches_engine_summary_header(stripped: str, engine_label: str) -> bool:
    """Return True if a Game Summary header belongs to the specified engine."""
    low = stripped.lower()
    target = engine_label.lower()
    if low == f"=== game summary ({target}) ===":
        return True
    # Treat legacy unlabeled '=== Game Summary ===' headers as belonging to Macondo.
    if target == "macondo" and low == "=== game summary ===":
        return True
    return False


def _strip_auto_notes(notes: List[str], tag: str) -> List[str]:
    """Remove previously generated [tag] notes and matching engine summary blocks while preserving other notes."""
    tag_prefix = f"[{tag}]"
    engine_label = _engine_label_from_tag(tag)
    cleaned: List[str] = []
    skip_summary_block = False
    for line in notes:
        stripped = line.strip()
        if stripped.startswith("=== Game Summary"):
            if _matches_engine_summary_header(stripped, engine_label):
                # Remove any blank separator line immediately preceding the matching summary block.
                while cleaned and not cleaned[-1].strip():
                    cleaned.pop()
                skip_summary_block = True
                continue
            if skip_summary_block:
                skip_summary_block = False
                if cleaned and cleaned[-1].strip():
                    cleaned.append("")
            cleaned.append(line)
            continue
        if stripped == tag_prefix:
            while cleaned and not cleaned[-1].strip():
                cleaned.pop()
            skip_summary_block = True
            continue
        if stripped.startswith(tag_prefix):
            if "=== Game Summary" in stripped:
                while cleaned and not cleaned[-1].strip():
                    cleaned.pop()
                skip_summary_block = True
            continue
        if skip_summary_block:
            if _is_summary_block_line(stripped):
                continue
            skip_summary_block = False
        cleaned.append(line)
    return cleaned


def _build_end_summary_notes(
    analysis: GameAnalysis,
    *,
    coaching: Optional[CoachingNarrative] = None,
    boards: Optional[Dict[int, Board]] = None,
    display_turns: Optional[Dict[int, int]] = None,
    engine_label: Optional[str] = None,
) -> List[str]:
    """Format end-of-game #note lines with blank #note separators between sections."""
    has_clock = any(t.clock_remaining_seconds is not None for t in analysis.turns)
    summary_title = (
        f"=== Game Summary ({engine_label}) ==="
        if engine_label
        else "=== Game Summary ==="
    )
    breakdown_title = (
        f"=== Turn-by-Turn Engine Breakdown ({engine_label}) ==="
        if engine_label
        else "=== Turn-by-Turn Engine Breakdown ==="
    )
    lines: List[str] = [
        summary_title,
    ]

    if analysis.summaries:
        lines.append(
            f"{'Player':<16} {'Turns':<6} {'Opt':<5} {'AvgWinLoss':<11} "
            f"{'S/M/L':<8} {'MistIdx':<8} {'EstELO':<7} {'Bingos'}"
        )
        lines.append("-" * 74)
        for s in analysis.summaries:
            elo = str(s.estimated_elo) if s.estimated_elo is not None else "-"
            bingos = str(s.available_bingos) if s.available_bingos is not None else "-"
            sml = f"{s.small_mistakes}/{s.medium_mistakes}/{s.large_mistakes}"
            avg_loss = f"{s.avg_win_prob_loss * 100:.1f}%"
            lines.append(
                f"{s.player:<16} {s.turns_played:<6} {s.optimal_moves:<5} "
                f"{avg_loss:<11} {sml:<8} "
                f"{s.mistake_index:<8.2f} {elo:<7} {bingos}"
            )

    lines.append("")
    lines.append(breakdown_title)
    header = (
        f"{'Turn':<5} {'Player':<14} {'Rack':<8} {'Played':<16} "
        f"{'Optimal':<16} {'Diff':<10} {'Phase':<8} {'Mistake':<8}"
    )
    if has_clock:
        header += " Clock"
    lines.append(header)
    lines.append("-" * len(header))

    board_map = boards or {}
    turn_map = display_turns or {}
    for t in analysis.turns:
        board = board_map.get(t.turn_number)
        disp_turn = turn_map.get(t.turn_number, t.turn_number)
        played_disp = format_move_with_playthrough(t.played_move, board)
        opt_disp = format_move_with_playthrough(t.optimal_move, board)
        sev = "-" if t.was_optimal else t.mistake_size.title()
        row = (
            f"{disp_turn:<5} {t.player:<14} {t.rack:<8} "
            f"{played_disp:<16} {opt_disp:<16} {_format_loss(t):<10} "
            f"{t.phase:<8} {sev:<8}"
        )
        if has_clock:
            row += f" {format_clock_mmss(t.clock_remaining_seconds)}"
        lines.append(row)

    if coaching is not None:
        if coaching.high_level_summary:
            lines.append("")
            lines.append(f"Summary: {coaching.high_level_summary}")
        for idx, takeaway in enumerate(coaching.key_takeaways, 1):
            lines.append("")
            lines.append(f"Takeaway {idx}: {takeaway}")
        if coaching.clock_review:
            lines.append("")
            lines.append(f"Clock: {coaching.clock_review}")

    return lines


def annotate_gcg_with_analysis(
    game: GcgGame,
    analysis: GameAnalysis,
    *,
    tag: str = "Macondo + Gemini",
    coaching: Optional[CoachingNarrative] = None,
) -> None:
    """Attach inline per-turn and end-of-game #note annotations to a GcgGame in place."""
    boards = _board_states_by_turn(game)
    # Map Macondo's 1-based turn numbers to GcgGame event indices (skipping non-turn events).
    turn_to_event_idx: Dict[int, int] = {}
    turn_counter = 0
    for idx, ev in enumerate(game.events):
        if ev.kind in (
            EventKind.PLAY,
            EventKind.EXCHANGE,
            EventKind.PASS,
            EventKind.CHALLENGE_BONUS,
            EventKind.PHONY_WITHDRAWAL,
        ):
            turn_counter += 1
            turn_to_event_idx[turn_counter] = idx
        # Strip any prior auto-generated notes with this tag while keeping manual notes.
        ev.notes = _strip_turn_auto_notes(ev.notes, tag)

    for turn in analysis.turns:
        ev_idx = turn_to_event_idx.get(turn.turn_number)
        if ev_idx is None:
            continue
        ev = game.events[ev_idx]
        board = boards.get(turn.turn_number)
        clock_note = _format_turn_clock_note(turn)
        ev.notes = _upsert_turn_clock_note(ev.notes, clock_note)
        if ev.notes and ev.notes[-1].strip():
            # Insert an empty #note separator before each engine section when prior notes exist.
            ev.notes.append("")
        coaching_note = (
            coaching.turn_notes.get(turn.turn_number)
            if coaching is not None
            else None
        )
        ev.notes.extend(
            _format_turn_engine_notes(
                turn,
                tag,
                board=board,
                coaching_note=coaching_note,
            )
        )

    game.notes = _strip_auto_notes(game.notes, tag)
    if game.notes and game.notes[-1].strip():
        # Insert an empty #note separator before the game summary when prior notes exist.
        game.notes.append("")
    game.notes.extend(
        _build_end_summary_notes(
            analysis,
            coaching=coaching,
            boards=boards,
            display_turns=_display_turn_numbers(analysis, game),
            engine_label=_engine_label_from_tag(tag),
        )
    )
