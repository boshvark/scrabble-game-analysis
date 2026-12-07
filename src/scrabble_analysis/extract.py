"""Gemini-powered visual extraction of Scrabble tournament scorecards and game scoresheets."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import mimetypes
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

from scrabble_analysis.board import BOARD_SIZE, Board, rack_value
from scrabble_analysis.gcg import EventKind
from scrabble_analysis.solver import ObservedTurn

DEFAULT_GEMINI_MODEL = "gemini-2.5-pro"

_PAGE_CLASSIFY_PROMPT = """Classify this scanned page from a Scrabble tournament packet.
Return JSON with:
- page_type: one of "tournament_scorecard", "game_scoresheet", or "other".
  - "tournament_scorecard": a multi-round tournament summary sheet listing rounds, opponents, wins/losses, scores, and spread.
  - "game_scoresheet": an individual Scrabble game scoresheet with a turn-by-turn Rack/Play/Score table (and optionally a 15x15 board grid).
  - "other": blank page, notes-only page, or unrelated document.
"""

_SCORECARD_PROMPT = """Extract all tournament metadata and round results from this Scrabble tournament scorecard.
Rules:
- Identify the event name, player name, lexicon (e.g. "CSW24" if CSW is indicated, "NWL23" if NWL/TWL is indicated, or "" if not shown).
- For each round row, extract round_number (integer), went_first (true if 1st is circled/marked, false if 2nd is circled/marked, null if unclear), opponent_name, player_score, and opponent_score.
- Ignore cumulative spread rows; only record the per-round scores.
"""

_GAME_SHEET_PROMPT = """Transcribe this handwritten Scrabble game scoresheet into structured JSON with extreme care.

Layout conventions on these scoresheets:
1. Header:
   - "1st" or "2nd" is circled at top left to show whether the player (left column) went first or second.
   - Player name (may be initials like "MT"), Opponent name, Event, Round number, Date, and optional Lexicon (CSW/NWL).
2. Turn table:
   - Left side is the Player (Rack | Play | Score). Center column is row numbers 1..23. Right side is the Opponent (Score | Play).
   - If the player went 2nd, Row 1 of the Player column has an X / blank because Opponent played first on Row 1, and Player's first play is on Row 2.
   - IGNORE small clock times written next to scores (like "24.-", "18.-", "2.55", "0.10") and IGNORE scratchpad notes in the left margin!
   - In the Rack column, a dot separating drawn and kept tiles (like "DHM·PEIT") should be concatenated into just the letters and "?" blanks (e.g. "DHMPEIT").
   - In the Play column:
     - Circled letters represent BLANKS: write circled letters in LOWERCASE and all natural tiles in UPPERCASE (e.g. "EYElIAD", "DELAPsE", "VAGUEsT").
     - Underlined letters represent play-through tiles already on the board: record their 0-based indices in playthrough_indices (empty list if none are underlined or unclear).
     - Exchanges are written like "X-LIUOO" or "-III": set action="exchange", exchanged="LIUOO", score=0.
     - Passes have action="pass", score=0.
     - Crossed-out plays (challenged off as phony) have is_phony_withdrawn=true with the score that was crossed out!
     - A "+5" circled next to a score is an unsuccessful challenge bonus: set challenge_bonus=5 (do NOT fold +5 into the play's base score; keep play score as the base play score, and cumulative as the post-bonus cumulative total!).
   - In the Score column, each row usually has two numbers stacked: the turn score on top, and the running cumulative score below.
3. End of game:
   - "Unplayed": a "+N" in either player's score column is the unplayed-tile bonus awarded to the player who went out. Record unplayed_bonus_to ("player" or "opponent"), unplayed_bonus_score (integer), and unplayed_tiles (the leftover tiles written in the Rack column below the last play, e.g. "RRT").
   - "Overtime": record any negative overtime penalty for player or opponent (0 if none).
   - "Total Score": record total_player and total_opponent.
4. Bottom-left 15x15 Board Grid:
   - Rows are numbered 1..15 (top to bottom) and columns are labeled a..o (left to right).
   - If the board grid is filled out (partially or completely), transcribe all 15 rows as 15-character strings where "." is an empty square, UPPERCASE A-Z is a natural tile, and lowercase a-z is a circled blank tile.
   - Set board_grid_status to "complete" if the full game board is written in, "partial" if only some plays were written in, or "empty" if the grid is blank.
"""

_CLASSIFY_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "page_type": {
            "type": "STRING",
            "enum": ["tournament_scorecard", "game_scoresheet", "other"],
        }
    },
    "required": ["page_type"],
}

_SCORECARD_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "event": {"type": "STRING"},
        "player_name": {"type": "STRING"},
        "lexicon": {"type": "STRING"},
        "rounds": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "round_number": {"type": "INTEGER"},
                    "went_first": {"type": "BOOLEAN", "nullable": True},
                    "opponent_name": {"type": "STRING"},
                    "player_score": {"type": "INTEGER"},
                    "opponent_score": {"type": "INTEGER"},
                },
                "required": [
                    "round_number",
                    "opponent_name",
                    "player_score",
                    "opponent_score",
                ],
            },
        },
    },
    "required": ["event", "player_name", "lexicon", "rounds"],
}

_SIDE_MOVE_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "nullable": True,
    "properties": {
        "action": {
            "type": "STRING",
            "enum": ["play", "exchange", "pass"],
        },
        "rack": {"type": "STRING"},
        "word": {"type": "STRING"},
        "playthrough_indices": {
            "type": "ARRAY",
            "items": {"type": "INTEGER"},
        },
        "exchanged": {"type": "STRING"},
        "score": {"type": "INTEGER"},
        "cumulative": {"type": "INTEGER", "nullable": True},
        "challenge_bonus": {"type": "INTEGER"},
        "is_phony_withdrawn": {"type": "BOOLEAN"},
    },
    "required": ["action", "score"],
}

_GAME_SHEET_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "went_first": {"type": "BOOLEAN"},
        "player_name": {"type": "STRING"},
        "opponent_name": {"type": "STRING"},
        "event": {"type": "STRING"},
        "round_number": {"type": "INTEGER", "nullable": True},
        "date": {"type": "STRING"},
        "lexicon": {"type": "STRING"},
        "rows": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "row_number": {"type": "INTEGER"},
                    "player_move": _SIDE_MOVE_SCHEMA,
                    "opponent_move": _SIDE_MOVE_SCHEMA,
                },
                "required": ["row_number"],
            },
        },
        "unplayed_tiles": {"type": "STRING"},
        "unplayed_bonus_to": {
            "type": "STRING",
            "enum": ["player", "opponent", "none"],
        },
        "unplayed_bonus_score": {"type": "INTEGER"},
        "overtime_player": {"type": "INTEGER"},
        "overtime_opponent": {"type": "INTEGER"},
        "total_player": {"type": "INTEGER", "nullable": True},
        "total_opponent": {"type": "INTEGER", "nullable": True},
        "board_grid_status": {
            "type": "STRING",
            "enum": ["complete", "partial", "empty"],
        },
        "board_grid": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
        },
    },
    "required": [
        "went_first",
        "player_name",
        "opponent_name",
        "rows",
        "board_grid_status",
    ],
}


@dataclass(frozen=True)
class ScorecardRound:
    """Single round summary from a tournament scorecard cover page."""

    round_number: int
    went_first: Optional[bool]
    opponent_name: str
    player_score: int
    opponent_score: int


@dataclass(frozen=True)
class TournamentScorecard:
    """Tournament-level metadata extracted from a scorecard cover page."""

    event: str
    player_name: str
    lexicon: str
    rounds: Tuple[ScorecardRound, ...]

    def round_by_number(self, round_number: int) -> Optional[ScorecardRound]:
        """Return the ScorecardRound matching round_number, if present."""
        for item in self.rounds:
            if item.round_number == round_number:
                return item
        return None


@dataclass(frozen=True)
class ExtractedSideMove:
    """One player's entry on a single scoresheet row."""

    action: str
    rack: str = ""
    word: str = ""
    playthrough_indices: Tuple[int, ...] = ()
    exchanged: str = ""
    score: int = 0
    cumulative: Optional[int] = None
    challenge_bonus: int = 0
    is_phony_withdrawn: bool = False


@dataclass(frozen=True)
class ExtractedRow:
    """One numbered row from the scoresheet move table."""

    row_number: int
    player_move: Optional[ExtractedSideMove] = None
    opponent_move: Optional[ExtractedSideMove] = None


@dataclass(frozen=True)
class ExtractedGameSheet:
    """Complete structured transcription of an individual game scoresheet."""

    went_first: bool
    player_name: str
    opponent_name: str
    event: str = ""
    round_number: Optional[int] = None
    date: str = ""
    lexicon: str = ""
    rows: Tuple[ExtractedRow, ...] = ()
    unplayed_tiles: str = ""
    unplayed_bonus_to: str = "none"
    unplayed_bonus_score: int = 0
    overtime_player: int = 0
    overtime_opponent: int = 0
    total_player: Optional[int] = None
    total_opponent: Optional[int] = None
    board_grid_status: str = "empty"
    board_grid: Tuple[str, ...] = ()
    raw_json: Dict[str, Any] = field(default_factory=dict)


class GeminiClient:
    """Lightweight Gemini API client using stdlib urllib with structured JSON output."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_seconds: int = 180,
    ) -> None:
        resolved_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "Gemini API key not found. Set GEMINI_API_KEY or pass api_key explicitly."
            )
        self.api_key = resolved_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate_json_from_image(
        self,
        image_path: Path,
        prompt: str,
        response_schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Send an image and prompt to Gemini and parse the structured JSON response."""
        image_bytes = Path(image_path).read_bytes()
        mime_type, _ = mimetypes.guess_type(str(image_path))
        if not mime_type:
            mime_type = "image/png"

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": base64.b64encode(image_bytes).decode("ascii"),
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": response_schema,
            },
        }

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc

        try:
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Unexpected Gemini API response structure: {body!r}") from exc


def normalize_nick(name: str) -> str:
    """Convert a display name into a whitespace-free .gcg player nickname."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", name)
    return cleaned or "Player"


def _clean_rack(rack: str) -> str:
    """Strip separator dots and whitespace from a transcribed rack string."""
    return "".join(ch for ch in rack.upper() if ch.isalpha() or ch == "?")


def _clean_word(word: str) -> str:
    """Keep only A-Z natural tiles and a-z blank tiles from a transcribed play."""
    return "".join(ch for ch in word if ch.isalpha())


def parse_scorecard_json(data: Dict[str, Any]) -> TournamentScorecard:
    """Parse structured JSON into a TournamentScorecard instance."""
    rounds = tuple(
        ScorecardRound(
            round_number=int(item["round_number"]),
            went_first=item.get("went_first"),
            opponent_name=str(item["opponent_name"]).strip(),
            player_score=int(item["player_score"]),
            opponent_score=int(item["opponent_score"]),
        )
        for item in data.get("rounds", [])
    )
    return TournamentScorecard(
        event=str(data.get("event", "")).strip(),
        player_name=str(data.get("player_name", "")).strip(),
        lexicon=str(data.get("lexicon", "")).strip(),
        rounds=rounds,
    )


def _parse_side_move(data: Optional[Dict[str, Any]]) -> Optional[ExtractedSideMove]:
    """Parse one side's move dict from Gemini JSON into an ExtractedSideMove."""
    if not data:
        return None
    action = str(data.get("action", "play")).strip().lower()
    raw_pt = data.get("playthrough_indices") or []
    return ExtractedSideMove(
        action=action,
        rack=_clean_rack(str(data.get("rack", ""))),
        word=_clean_word(str(data.get("word", ""))),
        playthrough_indices=tuple(int(i) for i in raw_pt),
        exchanged=_clean_rack(str(data.get("exchanged", ""))),
        score=int(data.get("score", 0)),
        cumulative=int(data["cumulative"]) if data.get("cumulative") is not None else None,
        challenge_bonus=int(data.get("challenge_bonus", 0)),
        is_phony_withdrawn=bool(data.get("is_phony_withdrawn", False)),
    )


def parse_game_sheet_json(data: Dict[str, Any]) -> ExtractedGameSheet:
    """Parse structured JSON into an ExtractedGameSheet instance."""
    rows = tuple(
        ExtractedRow(
            row_number=int(row["row_number"]),
            player_move=_parse_side_move(row.get("player_move")),
            opponent_move=_parse_side_move(row.get("opponent_move")),
        )
        for row in sorted(data.get("rows", []), key=lambda r: int(r["row_number"]))
    )
    return ExtractedGameSheet(
        went_first=bool(data.get("went_first", True)),
        player_name=str(data.get("player_name", "")).strip(),
        opponent_name=str(data.get("opponent_name", "")).strip(),
        event=str(data.get("event", "")).strip(),
        round_number=(
            int(data["round_number"]) if data.get("round_number") is not None else None
        ),
        date=str(data.get("date", "")).strip(),
        lexicon=str(data.get("lexicon", "")).strip(),
        rows=rows,
        unplayed_tiles=_clean_rack(str(data.get("unplayed_tiles", ""))),
        unplayed_bonus_to=str(data.get("unplayed_bonus_to", "none")).strip().lower(),
        unplayed_bonus_score=int(data.get("unplayed_bonus_score", 0)),
        overtime_player=int(data.get("overtime_player", 0)),
        overtime_opponent=int(data.get("overtime_opponent", 0)),
        total_player=(
            int(data["total_player"]) if data.get("total_player") is not None else None
        ),
        total_opponent=(
            int(data["total_opponent"]) if data.get("total_opponent") is not None else None
        ),
        board_grid_status=str(data.get("board_grid_status", "empty")).strip().lower(),
        board_grid=tuple(str(line) for line in data.get("board_grid", [])),
        raw_json=dict(data),
    )


def classify_page(image_path: Path, client: GeminiClient) -> str:
    """Classify a scanned page image as tournament_scorecard, game_scoresheet, or other."""
    data = client.generate_json_from_image(
        image_path,
        _PAGE_CLASSIFY_PROMPT,
        _CLASSIFY_SCHEMA,
    )
    return str(data["page_type"])


def extract_scorecard(image_path: Path, client: GeminiClient) -> TournamentScorecard:
    """Extract tournament metadata and round summary rows from a scorecard image."""
    data = client.generate_json_from_image(
        image_path,
        _SCORECARD_PROMPT,
        _SCORECARD_SCHEMA,
    )
    return parse_scorecard_json(data)


def extract_game_sheet(image_path: Path, client: GeminiClient) -> ExtractedGameSheet:
    """Extract structured turn data and optional board grid from a game scoresheet image."""
    data = client.generate_json_from_image(
        image_path,
        _GAME_SHEET_PROMPT,
        _GAME_SHEET_SCHEMA,
    )
    return parse_game_sheet_json(data)


def parse_board_grid(
    grid_lines: Tuple[str, ...],
    status: str,
) -> Tuple[Optional[Board], bool]:
    """Convert extracted 15-row grid strings into a Board and completeness flag."""
    if status == "empty" or len(grid_lines) != BOARD_SIZE:
        return None, False

    board = Board()
    non_empty = 0
    for r, line in enumerate(grid_lines):
        cleaned = line.strip()
        if len(cleaned) != BOARD_SIZE:
            return None, False
        for c, ch in enumerate(cleaned):
            if ch.isalpha():
                board.set(r, c, ch)
                non_empty += 1

    if non_empty == 0:
        return None, False
    return board, (status == "complete")


def sheet_to_observed_turns(
    sheet: ExtractedGameSheet,
    *,
    player_name_override: Optional[str] = None,
    opponent_name_override: Optional[str] = None,
    use_playthrough_hints: bool = False,
) -> Tuple[str, str, str, str, List[ObservedTurn], Optional[Board], bool]:
    """Convert an ExtractedGameSheet into ordered solver inputs and optional Board."""
    player_full = player_name_override or sheet.player_name or "Player"
    opponent_full = opponent_name_override or sheet.opponent_name or "Opponent"
    player_nick = normalize_nick(player_full)
    opponent_nick = normalize_nick(opponent_full)

    if sheet.went_first:
        p1_nick, p1_name = player_nick, player_full
        p2_nick, p2_name = opponent_nick, opponent_full
    else:
        p1_nick, p1_name = opponent_nick, opponent_full
        p2_nick, p2_name = player_nick, player_full

    turns: List[ObservedTurn] = []

    def append_side(nick: str, move: Optional[ExtractedSideMove]) -> None:
        if move is None:
            return
        if move.action == "exchange":
            exchanged = move.exchanged or "I"
            rack = move.rack or exchanged
            turns.append(
                ObservedTurn(
                    player=nick,
                    kind=EventKind.EXCHANGE,
                    rack=rack,
                    exchanged=exchanged,
                    score=0,
                    cumulative=move.cumulative,
                )
            )
            return
        if move.action == "pass":
            turns.append(
                ObservedTurn(
                    player=nick,
                    kind=EventKind.PASS,
                    rack=move.rack,
                    score=0,
                    cumulative=move.cumulative,
                )
            )
            return

        # For a standard play, separate any +5 challenge bonus into its own .gcg event.
        play_cumulative = (
            move.cumulative - move.challenge_bonus
            if move.cumulative is not None and move.challenge_bonus
            else move.cumulative
        )
        pt_hints = (
            move.playthrough_indices
            if use_playthrough_hints and move.playthrough_indices
            else None
        )
        turns.append(
            ObservedTurn(
                player=nick,
                kind=EventKind.PLAY,
                rack=move.rack,
                word=move.word,
                score=move.score,
                cumulative=None if move.is_phony_withdrawn else play_cumulative,
                playthrough_indices=pt_hints,
            )
        )
        if move.is_phony_withdrawn:
            turns.append(
                ObservedTurn(
                    player=nick,
                    kind=EventKind.PHONY_WITHDRAWAL,
                    rack=move.rack,
                    score=-move.score,
                    cumulative=move.cumulative,
                )
            )
        elif move.challenge_bonus:
            turns.append(
                ObservedTurn(
                    player=nick,
                    kind=EventKind.CHALLENGE_BONUS,
                    rack=move.rack,
                    score=move.challenge_bonus,
                    cumulative=move.cumulative,
                )
            )

    # Handle both staggered (Row 1 Player empty) and aligned Row 1 layouts when going 2nd.
    staggered_second = (
        not sheet.went_first
        and len(sheet.rows) > 0
        and sheet.rows[0].player_move is None
    )
    for row in sheet.rows:
        if sheet.went_first or staggered_second:
            append_side(player_nick, row.player_move)
            append_side(opponent_nick, row.opponent_move)
        else:
            append_side(opponent_nick, row.opponent_move)
            append_side(player_nick, row.player_move)

    # Append end-of-game unplayed tile bonus when recorded.
    if sheet.unplayed_bonus_to in ("player", "opponent") and sheet.unplayed_tiles:
        winner_nick = (
            player_nick if sheet.unplayed_bonus_to == "player" else opponent_nick
        )
        bonus = sheet.unplayed_bonus_score or (2 * rack_value(sheet.unplayed_tiles))
        turns.append(
            ObservedTurn(
                player=winner_nick,
                kind=EventKind.END_RACK_BONUS,
                unplayed=sheet.unplayed_tiles,
                score=bonus,
            )
        )

    # Append any overtime penalties.
    if sheet.overtime_player < 0:
        turns.append(
            ObservedTurn(
                player=player_nick,
                kind=EventKind.TIME_PENALTY,
                score=sheet.overtime_player,
            )
        )
    if sheet.overtime_opponent < 0:
        turns.append(
            ObservedTurn(
                player=opponent_nick,
                kind=EventKind.TIME_PENALTY,
                score=sheet.overtime_opponent,
            )
        )

    final_board, board_complete = parse_board_grid(
        sheet.board_grid,
        sheet.board_grid_status,
    )
    return p1_nick, p1_name, p2_nick, p2_name, turns, final_board, board_complete
