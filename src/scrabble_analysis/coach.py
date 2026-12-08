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
from scrabble_analysis.extract import GeminiClient
from scrabble_analysis.gcg import EventKind, GcgGame

_STRUCTURED_COACH_PROMPT = """You are an expert tournament Scrabble coach (2000+ CSW/NWL/WOW level) writing a post-game analysis for an experienced tournament player.
Avoid beginner advice. Focus on concrete Scrabble strategy:
- Rack leave quality, vowel/consonant balance, duplicate shedding, Q/power-tile handling, and exchange vs. play decisions.
- Board geometry, opening/closing triple-word lanes, and score-aware play.
- Pre-endgame (PEG) and endgame tempo, spread preservation, and tile tracking.
- Time management: whenever clock_remaining / in_time_trouble are present, explicitly note whether mistakes occurred in time trouble (<= 3:00 left) or after burning heavy clock time.

Use ONLY the exact moves, scores, leaves, win probabilities, equities, spreads, and clock times provided in the JSON data below. Do not invent coordinates or moves not in the data.

Return JSON with:
- high_level_summary: 3-5 sentences summarizing overall play quality, turning points, and strengths.
- key_takeaways: list of 3 concrete, actionable strategic takeaways (each 1-2 sentences).
- clock_review: 2-3 sentences reviewing clock usage and time-trouble mistakes (or noting no clock times were recorded).
- turn_notes: one concise 1-2 sentence coaching note for EVERY turn in the input turns list (referencing the turn number and explaining why the optimal play or played move matters).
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


def _format_candidate_brief(play: CandidatePlay) -> str:
    """Format a candidate play compactly with score and optional leave."""
    leave_part = f", lv {play.leave}" if play.leave else ""
    return f"{play.move} ({play.score}{leave_part})"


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

        eq_loss = _equity_loss(t)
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
    turn_notes = {
        int(item["turn"]): str(item["note"]).strip()
        for item in data.get("turn_notes", [])
        if str(item.get("note", "")).strip()
    }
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
) -> str:
    """Render the complete Markdown coaching report from deterministic stats and narrative."""
    deterministic = render_deterministic_summary(analysis, game=game)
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
    for t in analysis.turns:
        note = coaching.turn_notes.get(t.turn_number)
        if not note:
            continue
        loss_str = _format_loss(t)
        eq_loss = _equity_loss(t)
        eq_str = f", -{eq_loss:.1f} eq" if eq_loss is not None and not t.was_optimal else ""
        clock_part = (
            f" | Clock: {format_clock_mmss(t.clock_remaining_seconds)}"
            + (" (Time Trouble)" if t.in_time_trouble else "")
            if t.clock_remaining_seconds is not None
            else ""
        )
        sev = "Optimal" if t.was_optimal else f"{t.mistake_size.title()} ({loss_str}{eq_str})"
        lines.append(
            f"- **Turn {t.turn_number} (`{t.rack}` — {sev}{clock_part}):** "
            f"Played `{t.played_move}` ({t.played_score}) vs. Optimal `{t.optimal_move}` ({t.optimal_score}). {note}"
        )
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


def _format_turn_engine_note(turn: TurnAnalysis, tag: str) -> str:
    """Format the concise inline engine-metrics #note line for a single turn."""
    prefix = f"[{tag}]"
    clock_suffix = ""
    if turn.clock_remaining_seconds is not None:
        clock_str = format_clock_mmss(turn.clock_remaining_seconds)
        clock_suffix = (
            f" [Clock: {clock_str}, TIME TROUBLE]"
            if turn.in_time_trouble
            else f" [Clock: {clock_str}]"
        )

    if turn.was_optimal:
        return (
            f"{prefix} Optimal! Played {turn.played_move} ({turn.played_score}, 0.0% win% loss)."
            f"{clock_suffix}"
        )

    metrics: List[str] = []
    if turn.win_prob_loss is not None and turn.phase != "Endgame":
        metrics.append(f"-{turn.win_prob_loss * 100:.1f}% win%")
    eq_loss = _equity_loss(turn)
    if eq_loss is not None and turn.phase not in ("Endgame", "PEG"):
        metrics.append(f"-{eq_loss:.1f} eq")
    if turn.spread_loss is not None:
        metrics.append(f"-{turn.spread_loss:g} spread")
    metric_str = f" ({', '.join(metrics)})" if metrics else ""

    opt_play = _find_play(turn, turn.optimal_move)
    best_str = (
        _format_candidate_brief(opt_play)
        if opt_play is not None
        else f"{turn.optimal_move} ({turn.optimal_score})"
    )

    alts = _better_alternatives(turn, limit=2)
    alt_str = ""
    if alts:
        alt_str = "; Alt: " + ", ".join(_format_candidate_brief(a) for a in alts)

    return (
        f"{prefix} {turn.mistake_size.title()} mistake{metric_str}. "
        f"Best: {best_str}{alt_str}.{clock_suffix}"
    )


def _strip_auto_notes(notes: List[str], tag: str) -> List[str]:
    """Remove previously generated [tag] notes while preserving manual user notes."""
    tag_prefix = f"[{tag}]"
    cleaned: List[str] = []
    skip_summary_block = False
    for line in notes:
        stripped = line.strip()
        if stripped.startswith(tag_prefix):
            if "=== Game Summary ===" in stripped:
                skip_summary_block = True
            continue
        if skip_summary_block:
            # Stop skipping once a non-table manual note is encountered, or stay inside table.
            if stripped == "" or stripped.startswith("===") or stripped.startswith("---") or re.match(r"^(Turn|Player|\d+)\s+", stripped):
                continue
            skip_summary_block = False
        cleaned.append(line)
    return cleaned


def _build_end_summary_notes(
    analysis: GameAnalysis,
    *,
    tag: str,
    coaching: Optional[CoachingNarrative] = None,
) -> List[str]:
    """Format end-of-game #note lines containing engine summary and turn-by-turn breakdown."""
    prefix = f"[{tag}]"
    has_clock = any(t.clock_remaining_seconds is not None for t in analysis.turns)
    lines: List[str] = [
        f"{prefix} === Game Summary ===",
    ]

    if analysis.summaries:
        lines.append(
            f"{prefix} {'Player':<16} {'Turns':<6} {'Opt':<5} {'AvgWinLoss':<11} "
            f"{'S/M/L':<8} {'MistIdx':<8} {'EstELO':<7} {'Bingos'}"
        )
        lines.append(f"{prefix} " + "-" * 74)
        for s in analysis.summaries:
            elo = str(s.estimated_elo) if s.estimated_elo is not None else "-"
            sml = f"{s.small_mistakes}/{s.medium_mistakes}/{s.large_mistakes}"
            avg_loss = f"{s.avg_win_prob_loss * 100:.1f}%"
            lines.append(
                f"{prefix} {s.player:<16} {s.turns_played:<6} {s.optimal_moves:<5} "
                f"{avg_loss:<11} {sml:<8} "
                f"{s.mistake_index:<8.2f} {elo:<7} {s.available_bingos}"
            )

    lines.append(f"{prefix} === Turn-by-Turn Engine Breakdown ===")
    header = (
        f"{prefix} {'Turn':<5} {'Player':<14} {'Rack':<8} {'Played':<16} "
        f"{'Optimal':<16} {'Diff':<10} {'Phase':<8} {'Mistake':<8}"
    )
    if has_clock:
        header += " Clock"
    lines.append(header)
    lines.append(f"{prefix} " + "-" * (len(header) - len(prefix) - 1))

    for t in analysis.turns:
        sev = "-" if t.was_optimal else t.mistake_size.title()
        row = (
            f"{prefix} {t.turn_number:<5} {t.player:<14} {t.rack:<8} "
            f"{t.played_move:<16} {t.optimal_move:<16} {_format_loss(t):<10} "
            f"{t.phase:<8} {sev:<8}"
        )
        if has_clock:
            row += f" {format_clock_mmss(t.clock_remaining_seconds)}"
        lines.append(row)

    if coaching is not None:
        if coaching.high_level_summary:
            lines.append(f"{prefix} Summary: {coaching.high_level_summary}")
        for idx, takeaway in enumerate(coaching.key_takeaways, 1):
            lines.append(f"{prefix} Takeaway {idx}: {takeaway}")
        if coaching.clock_review:
            lines.append(f"{prefix} Clock: {coaching.clock_review}")

    return lines


def annotate_gcg_with_analysis(
    game: GcgGame,
    analysis: GameAnalysis,
    *,
    tag: str = "Macondo + Gemini",
    coaching: Optional[CoachingNarrative] = None,
) -> None:
    """Attach inline per-turn and end-of-game #note annotations to a GcgGame in place."""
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
        ev.notes = _strip_auto_notes(ev.notes, tag)

    for turn in analysis.turns:
        ev_idx = turn_to_event_idx.get(turn.turn_number)
        if ev_idx is None:
            continue
        ev = game.events[ev_idx]
        ev.notes.append(_format_turn_engine_note(turn, tag))
        if coaching is not None and turn.turn_number in coaching.turn_notes:
            ev.notes.append(f"[{tag}] {coaching.turn_notes[turn.turn_number]}")

    game.notes = _strip_auto_notes(game.notes, tag)
    game.notes.extend(_build_end_summary_notes(analysis, tag=tag, coaching=coaching))
