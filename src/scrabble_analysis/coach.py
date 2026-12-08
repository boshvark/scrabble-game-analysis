"""Deterministic Markdown tables and Gemini-powered Scrabble coaching report synthesis."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from scrabble_analysis.analyze import (
    GameAnalysis,
    TurnAnalysis,
    format_clock_mmss,
)
from scrabble_analysis.extract import GeminiClient
from scrabble_analysis.gcg import GcgGame

_COACH_SYSTEM_INSTRUCTIONS = """You are an expert tournament Scrabble coach (2000+ CSW/NWL level) writing a post-game analysis for an experienced tournament player.
Avoid beginner advice. Focus on concrete Scrabble strategy:
- Rack leave quality, vowel/consonant balance, duplicate shedding, Q/power-tile handling, and exchange vs. play decisions.
- Board geometry, opening/closing triple-word lanes, and score-aware play (playing loose when behind vs. tight when ahead).
- Pre-endgame (PEG) and endgame tempo, spread preservation, and tile tracking.
- Time management: whenever clock_remaining_seconds / time_spent_seconds are provided, explicitly note whether mistakes occurred in time trouble (<= 3:00 left) or after burning heavy clock time earlier in the game.

Use ONLY the exact moves, scores, leaves, win probabilities, spreads, and clock times provided in the JSON data below. Do not invent board coordinates or moves that are not in the data.

Structure your Markdown response with these sections:
## High-Level Summary
(3-5 sentences summarizing overall performance, turning points, and strengths.)

## Key Mistake Patterns & Top 3 Takeaways
(Group the player's errors into recurring themes with concrete, actionable study or decision-making advice.)

## Clock & Time-Trouble Review
(Include this section if clock data is present; otherwise briefly note that no clock times were recorded.)

## Turn-by-Turn Coaching Notes
(Cover every LARGE and MEDIUM mistake in depth—explaining why Macondo's top 1-2 alternatives outperform the played move—plus concise notes on notable SMALL mistakes and key optimal plays.)
"""


def _format_loss(turn: TurnAnalysis) -> str:
    """Format win-probability or spread loss for display in a Markdown table."""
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


def _find_leave(turn: TurnAnalysis, move_desc: str) -> str:
    """Look up the leave string for move_desc in turn.top_plays."""
    for play in turn.top_plays:
        if play.move == move_desc:
            return play.leave
    return ""


def render_deterministic_summary(
    analysis: GameAnalysis,
    *,
    game: Optional[GcgGame] = None,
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
            lines.append(
                f"| {s.player} | {s.turns_played} | {s.optimal_moves} | "
                f"{s.avg_win_prob_loss * 100:.1f}% | "
                f"{s.small_mistakes}/{s.medium_mistakes}/{s.large_mistakes} | "
                f"{s.mistake_index:.2f} | {elo} | {s.available_bingos} |"
            )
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

    for t in analysis.turns:
        played_leave = _find_leave(t, t.played_move)
        opt_leave = _find_leave(t, t.optimal_move)
        played_cell = (
            f"`{t.played_move}` ({t.played_score}"
            + (f", lv `{played_leave}`" if played_leave else "")
            + ")"
        )
        opt_cell = (
            f"`{t.optimal_move}` ({t.optimal_score}"
            + (f", lv `{opt_leave}`" if opt_leave else "")
            + ")"
        )
        sev = "-" if t.was_optimal else t.mistake_size.title()
        base = (
            f"| {t.turn_number} | {t.player} | {t.phase} ({t.tiles_in_bag}) | "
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

    for t in analysis.turns:
        top_summary = []
        for play in t.top_plays[:4]:
            entry: Dict[str, Any] = {
                "move": play.move,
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

        turn_entry: Dict[str, Any] = {
            "turn": t.turn_number,
            "player": t.player,
            "phase": t.phase,
            "tiles_in_bag": t.tiles_in_bag,
            "rack": t.rack,
            "played": t.played_move,
            "played_score": t.played_score,
            "optimal": t.optimal_move,
            "optimal_score": t.optimal_score,
            "mistake": t.mistake_size,
            "win_prob_loss_pct": (
                round(t.win_prob_loss * 100, 2) if t.win_prob_loss is not None else None
            ),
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


def generate_coaching_report(
    analysis: GameAnalysis,
    *,
    game: Optional[GcgGame] = None,
    client: Optional[GeminiClient] = None,
    focus_player: Optional[str] = None,
) -> str:
    """Combine deterministic Macondo tables with optional Gemini coaching commentary."""
    deterministic = render_deterministic_summary(analysis, game=game)
    if client is None:
        return deterministic

    context = _build_coaching_context(analysis, game=game, focus_player=focus_player)
    prompt = (
        f"{_COACH_SYSTEM_INSTRUCTIONS}\n\n"
        f"Here is the structured game analysis JSON:\n```json\n"
        f"{json.dumps(context, indent=2)}\n```\n"
    )
    narrative = client.generate_text(prompt, temperature=0.2)
    return f"{deterministic}\n---\n\n{narrative}\n"
