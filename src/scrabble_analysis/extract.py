"""Gemini-powered visual extraction of Scrabble tournament scorecards and game scoresheets."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import difflib
import json
import mimetypes
import os
from pathlib import Path
import re
import socket
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import urllib.error
import urllib.request

from scrabble_analysis.board import BOARD_SIZE, Board, rack_value
from scrabble_analysis.gcg import EventKind
from scrabble_analysis.pdf import crop_scoresheet_row_band
from scrabble_analysis.solver import ObservedTurn

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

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
Scoresheet layouts vary across designs (for example, the 15x15 board grid may appear at the top left, bottom left, or elsewhere, and some fields may be omitted). Identify each section by its content and labels rather than assuming fixed page positions.

What to extract:
1. Header metadata (if present):
   - Whether the scoresheet owner ("player") went 1st or 2nd ("1st" or "2nd" circled or marked).
   - Player name (may be initials like "MT", or omitted entirely on personal scoresheets—return "" if absent).
   - Opponent name (strip any seed/rating suffix like "#1 (2152)" if convenient, or keep the name clearly).
   - Event name, Round number, Date, and Lexicon (such as "CSW", "CSW24", "NWL", "NWL23"; return "" if not written).
2. Move table:
   - Contains columns for the player (Rack, Play, Score), a center turn-number column (which may have a header like "86" and handwritten bag counts alongside row numbers—ignore bag counts), and the opponent (Score, Play, and an optional narrow Rack column on the far right).
   - Handwriting convention: ALL tile letters on the scoresheet (racks, plays, unplayed tiles, and the board grid) are written in UPPERCASE block letters (blanks are uppercase letters with a circle drawn around them, never lowercase script). In particular, a single vertical stroke is ALWAYS the letter "I" (never lowercase "l"); the letter "L" always has a horizontal bottom bar.
   - If the player went 2nd ("2nd" circled) and Row 1 of the player's column is blank or marked with an "X" in the Score box, Row 1 MUST have player_move=null and the player's first turn MUST stay on Row 2 (aligned with its printed row number). NEVER shift the left column up by one row!
   - IGNORE scratchpad notes, anagram attempts, or tile-tracking grids anywhere on the page.
   - Clock time: if a remaining clock time is written in or near the Play box (such as "24.-", "18.-", "2.55", "1.03", "0.10"), record it in clock_remaining (null if absent), and NEVER include digits or clock times inside word, score, or cumulative.
   - Rack column (player, and optional opponent Rack column on the far right): transcribe all letters and "?" blanks in the rack for that row, stripping any dot or space separating newly drawn tiles from kept tiles. IMPORTANT: players often write a single rack across TWO stacked lines inside ONE row's Rack box (kept leave tiles on the upper line, newly drawn tiles on the lower line; or a narrow opponent Rack box wrapped onto two lines). Put the upper line (or full single-line rack) in `rack` and put the lower line in `rack_drawn` (empty string if single line or blank). NEVER split a two-line rack across two consecutive rows and NEVER drop the upper line!
   - Play column:
     - Circled letters represent BLANKS: write circled letters in LOWERCASE and all natural tiles in UPPERCASE (for example, "EYElIAD", "DELAPsE", "VAGUEsT").
     - Underlined letters represent play-through tiles already on the board: record their 0-based indices in playthrough_indices (empty list if none are underlined or unclear).
     - Exchanges (such as "X-LIUOO" or "-III"): set action="exchange", exchanged="LIUOO", score=0.
     - Passes: set action="pass", score=0.
     - Crossed-out plays (challenged off as phony): when a word and its tentative score are crossed out and the previous cumulative score is repeated below it, set is_phony_withdrawn=true, score=0, and cumulative to the kept cumulative score.
   - Score column:
     - Each row cell typically contains TWO stacked numbers inside the same row box: the turn score on top and the running cumulative total on the bottom (for example, Row 1 has "34", Row 2 has "76" above "110" -> Row 2 has score=76, cumulative=110; Row 3 has "40" above "150" -> Row 3 has score=40, cumulative=150). NEVER treat the top turn score as a cumulative score or shift cumulative scores down to the next row! Always double-check that prev_cumulative + score + challenge_bonus == cumulative for every row on both sides.
     - Unsuccessful +5 challenges may be denoted EITHER by "+5" written/circled next to the score OR by circling the turn score itself and adding 5 to the cumulative total. In either case, keep score as the base play score, set challenge_bonus=5, and keep cumulative as the post-bonus cumulative total.
3. End of game (Overtime, Unplayed, Total Score):
   - Unplayed: a "+N" in either player's score column is the unplayed-tile bonus awarded to the player who went out. Record unplayed_bonus_to ("player" or "opponent"), unplayed_bonus_score (integer), and unplayed_tiles — check BOTH the Rack column after the last play AND the opponent's Play column on the "Unplayed" row itself for leftover tile letters (such as "A", "C", "OT", or "RRT").
   - Overtime: ONLY record a negative overtime penalty if a number is written on the "Overtime" row itself (0 if the Overtime row is blank; IGNORE any game spread like "-85" or "+31" written below "Total Score").
   - Total Score: record total_player and total_opponent.
4. Optional 15x15 Board Grid (may be located anywhere on the page, with or without printed 1..15 / a..o labels):
   - Rows are 1..15 from top to bottom and columns are A..O from left to right.
   - If the board grid has tiles written in (partially or completely), transcribe all 15 rows as EXACTLY 15-character strings with NO spaces and NO parentheses: "." for an empty square, UPPERCASE A-Z for a natural tile, and lowercase a-z for a circled blank tile.
   - Set board_grid_status to "complete" if the full final board is filled in, "partial" if only some plays are filled in, or "empty" if the grid is blank.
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
        "rack_drawn": {"type": "STRING"},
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
        "clock_remaining": {"type": "STRING", "nullable": True},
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
                "required": ["row_number", "player_move", "opponent_move"],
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
    clock_remaining: Optional[str] = None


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
        max_retries: int = 4,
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
        self.max_retries = max_retries

    def generate_json_from_image(
        self,
        image_path: Path,
        prompt: str,
        response_schema: Dict[str, Any],
        *,
        thinking_level: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send an image and prompt to Gemini and parse the structured JSON response."""
        image_bytes = Path(image_path).read_bytes()
        mime_type, _ = mimetypes.guess_type(str(image_path))
        if not mime_type:
            mime_type = "image/png"

        gen_config: Dict[str, Any] = {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
        }
        if thinking_level is not None:
            gen_config["thinkingConfig"] = {"thinkingLevel": thinking_level}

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
            "generationConfig": gen_config,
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
        body: Optional[Dict[str, Any]] = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in (429, 500, 503, 504) and attempt < self.max_retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
                if attempt < self.max_retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(f"Gemini API network/timeout error: {exc}") from exc

        assert body is not None

        try:
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Unexpected Gemini API response structure: {body!r}") from exc

    def generate_text(
        self,
        prompt: str,
        *,
        temperature: float = 0.2,
    ) -> str:
        """Send a text prompt to Gemini and return the generated Markdown or text response."""
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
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
        body: Optional[Dict[str, Any]] = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in (429, 500, 503, 504) and attempt < self.max_retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
                if attempt < self.max_retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(f"Gemini API network/timeout error: {exc}") from exc

        assert body is not None
        try:
            return str(body["candidates"][0]["content"]["parts"][0]["text"]).strip()
        except (KeyError, IndexError) as exc:
            raise RuntimeError(f"Unexpected Gemini API response structure: {body!r}") from exc

    def generate_json_from_text(
        self,
        prompt: str,
        response_schema: Dict[str, Any],
        *,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Send a text prompt to Gemini and parse a structured JSON response."""
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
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
        body: Optional[Dict[str, Any]] = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in (429, 500, 503, 504) and attempt < self.max_retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
                if attempt < self.max_retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(f"Gemini API network/timeout error: {exc}") from exc

        assert body is not None
        try:
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Unexpected Gemini API response structure: {body!r}") from exc


def normalize_nick(name: str) -> str:
    """Convert a display name into a whitespace-free .gcg player nickname."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", name)
    return cleaned or "Player"


def load_known_opponents(games_dir: Optional[Path] = None) -> Set[str]:
    """Collect known opponent display names from existing .gcg files in scrabble-games."""
    root = games_dir or (Path.home() / "src" / "boshvark" / "scrabble-games")
    names: Set[str] = set()
    if not root.is_dir():
        return names
    for cat in ("Club", "Friendly", "Tournament"):
        cat_dir = root / cat
        if not cat_dir.is_dir():
            continue
        for gcg_path in cat_dir.rglob("*.gcg"):
            try:
                with open(gcg_path, encoding="utf-8", errors="ignore") as fh:
                    for _ in range(12):
                        line = fh.readline()
                        if not line:
                            break
                        if line.startswith("#player1 ") or line.startswith("#player2 "):
                            parts = line.strip().split(None, 2)
                            if len(parts) == 3 and parts[2].strip():
                                names.add(parts[2].strip())
            except OSError:
                continue
    return names


def resolve_known_opponent(
    raw_name: str,
    known_names: Iterable[str],
    *,
    cutoff: float = 0.8,
) -> str:
    """Disambiguate a handwritten opponent name against previously recorded opponents."""
    cleaned = raw_name.strip()
    if not cleaned:
        return cleaned
    known_list = sorted({n.strip() for n in known_names if n.strip()})
    if not known_list:
        return cleaned
    lower_map = {n.lower(): n for n in known_list}
    if cleaned.lower() in lower_map:
        return lower_map[cleaned.lower()]
    matches = difflib.get_close_matches(cleaned.lower(), list(lower_map.keys()), n=1, cutoff=cutoff)
    if matches:
        return lower_map[matches[0]]
    return cleaned


def parse_clock_seconds(raw: Optional[str]) -> Optional[int]:
    """Parse a handwritten remaining clock time (e.g. '24.-', '2.55', '0:10') into seconds."""
    if not raw:
        return None
    text = raw.strip().replace(" ", "")
    if not text:
        return None

    negative = text.startswith("-")
    if negative:
        text = text[1:]

    # Match minutes-only notation such as '24.-', '24-', or '18.'.
    m_min_only = re.match(r"^(\d+)[.:-]*-?$", text)
    if m_min_only and not re.search(r"[.:]\d", text):
        secs = int(m_min_only.group(1)) * 60
        return -secs if negative else secs

    # Match minutes and seconds separated by ':' or '.', such as '2.55', '1:03', or '0.10'.
    m_mmss = re.match(r"^(\d*)[.:](\d{1,2})\.?$", text)
    if m_mmss:
        mins = int(m_mmss.group(1)) if m_mmss.group(1) else 0
        rem_secs = int(m_mmss.group(2))
        if rem_secs < 60:
            secs = mins * 60 + rem_secs
            return -secs if negative else secs

    return None


def _clean_rack(rack: str) -> str:
    """Strip separator dots/whitespace and normalize unambiguous digit confusions in a rack."""
    normalized = rack.upper().replace("0", "O").replace("1", "I")
    return "".join(ch for ch in normalized if ch.isalpha() or ch == "?")


def _clean_word(word: str) -> str:
    """Keep only A-Z natural tiles and a-z blank tiles from a transcribed play."""
    return "".join(ch for ch in word if ch.isalpha())


def _normalize_person_name(raw: str) -> str:
    """Strip trailing player numbers like '(010)' and convert 'Last, First' to 'First Last'."""
    cleaned = re.sub(r"\s*\(\d+\)\s*$", "", raw.strip()).strip()
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",", 1)]
        if parts[0] and parts[1]:
            return f"{parts[1]} {parts[0]}"
    return cleaned


def parse_scorecard_json(data: Dict[str, Any]) -> TournamentScorecard:
    """Parse structured JSON into a TournamentScorecard instance."""
    rounds = tuple(
        ScorecardRound(
            round_number=int(item["round_number"]),
            went_first=item.get("went_first"),
            opponent_name=_normalize_person_name(str(item["opponent_name"])),
            player_score=int(item["player_score"]),
            opponent_score=int(item["opponent_score"]),
        )
        for item in data.get("rounds", [])
    )
    return TournamentScorecard(
        event=str(data.get("event", "")).strip(),
        player_name=_normalize_person_name(str(data.get("player_name", ""))),
        lexicon=str(data.get("lexicon", "")).strip(),
        rounds=rounds,
    )


def _parse_side_move(data: Optional[Dict[str, Any]]) -> Optional[ExtractedSideMove]:
    """Parse one side's move dict from Gemini JSON into an ExtractedSideMove."""
    if not data:
        return None
    action = str(data.get("action", "play")).strip().lower()
    raw_pt = data.get("playthrough_indices") or []
    base_rack = _clean_rack(str(data.get("rack", "")))
    drawn_rack = _clean_rack(str(data.get("rack_drawn", "")))
    # Only append rack_drawn when rack alone is not already a complete 7-tile rack.
    combined_rack = (
        base_rack + drawn_rack
        if drawn_rack and len(base_rack) < 7 and len(base_rack) + len(drawn_rack) <= 7
        else base_rack
    )
    return ExtractedSideMove(
        action=action,
        rack=combined_rack,
        word=_clean_word(str(data.get("word", ""))),
        playthrough_indices=tuple(int(i) for i in raw_pt),
        exchanged=_clean_rack(str(data.get("exchanged", ""))),
        score=int(data.get("score", 0)),
        cumulative=int(data["cumulative"]) if data.get("cumulative") is not None else None,
        challenge_bonus=int(data.get("challenge_bonus", 0)),
        is_phony_withdrawn=bool(data.get("is_phony_withdrawn", False)),
        clock_remaining=(
            str(data["clock_remaining"]).strip()
            if data.get("clock_remaining") is not None and str(data["clock_remaining"]).strip()
            else None
        ),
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


def repair_side_move(
    image_path: Path,
    client: GeminiClient,
    *,
    row_number: int,
    side: str,
    current_move: ExtractedSideMove,
    reason: str,
    crop_band: bool = True,
) -> ExtractedSideMove:
    """Ask Gemini to re-inspect a single failed scoresheet row (cropped when possible)."""
    import tempfile

    prompt = (
        f"Our Scrabble rules validator could not fit Row {row_number} ({side} side) onto the board.\n"
        f"Previous transcription: action={current_move.action!r}, rack={current_move.rack!r}, "
        f"word={current_move.word!r}, score={current_move.score}, cumulative={current_move.cumulative}, "
        f"is_phony_withdrawn={current_move.is_phony_withdrawn}.\n"
        f"Validator note: {reason}\n\n"
        f"Re-inspect Row {row_number} ({side} side) VERY carefully in this image:\n"
        f"- Check for CIRCLED letters (blanks) anywhere in the word, including at the start or end, and write them in lowercase.\n"
        f"- ONLY set is_phony_withdrawn=true and score=0 if the word AND its tentative score are visibly CROSSED OUT with a line in the image; otherwise keep the real positive turn score!\n"
        f"- If this is the player's side and the Rack cell has TWO stacked lines (kept leave on top, drawn tiles underneath), put the top line in `rack` and the bottom line in `rack_drawn`.\n"
        f"- Check the stacked turn score (top) and cumulative total (bottom) inside the Row {row_number} Score box.\n"
        f"- Watch for handwritten confusions like O/D/Q, U/V, N/H/M, and R/K/N. All handwritten letters are UPPERCASE block letters, so a single vertical stroke is ALWAYS 'I' (never lowercase 'l'); 'L' always has a bottom horizontal bar.\n"
        f"Return the corrected move JSON."
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        target_img = (
            crop_scoresheet_row_band(
                image_path,
                row_number,
                Path(tmpdir) / f"row_{row_number:02d}_crop{image_path.suffix or '.jpg'}",
            )
            if crop_band
            else image_path
        )
        data = client.generate_json_from_image(
            target_img,
            prompt,
            _SIDE_MOVE_SCHEMA,
        )
    repaired = _parse_side_move(data)
    return repaired if repaired is not None else current_move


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
    blanks_known: bool = True,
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
    running_scores: Dict[str, int] = {player_nick: 0, opponent_nick: 0}

    def append_side(nick: str, move: Optional[ExtractedSideMove]) -> None:
        if move is None:
            return
        if move.action == "exchange":
            exchanged = move.exchanged or "I"
            is_unknown_exchange = not bool(move.rack)
            rack = move.rack or exchanged
            turns.append(
                ObservedTurn(
                    player=nick,
                    kind=EventKind.EXCHANGE,
                    rack=rack,
                    exchanged=exchanged,
                    score=0,
                    cumulative=move.cumulative,
                    unknown_exchange=is_unknown_exchange,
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
        if not move.word:
            # Skip crossed-out Row 1 placeholders or empty play entries with no word.
            return

        # Reconcile +5 challenge bonus mathematically against running cumulative totals.
        challenge_bonus = move.challenge_bonus
        if not move.is_phony_withdrawn and move.cumulative is not None:
            diff = move.cumulative - (running_scores[nick] + move.score)
            if diff == 5:
                challenge_bonus = 5
            elif diff == 0:
                challenge_bonus = 0

        # Separate any +5 challenge bonus into its own .gcg event.
        play_cumulative = (
            move.cumulative - challenge_bonus
            if move.cumulative is not None and challenge_bonus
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
                blanks_known=blanks_known,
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
        elif challenge_bonus:
            turns.append(
                ObservedTurn(
                    player=nick,
                    kind=EventKind.CHALLENGE_BONUS,
                    rack=move.rack,
                    score=challenge_bonus,
                    cumulative=move.cumulative,
                )
            )
            running_scores[nick] += move.score + challenge_bonus
        else:
            running_scores[nick] += move.score

    # Handle both staggered (Row 1 Player empty, crossed out, or marked pass) and aligned Row 1 layouts when going 2nd.
    def _is_staggered_row1_placeholder(move: Optional[ExtractedSideMove]) -> bool:
        return (
            move is None
            or (move.action == "play" and not move.word)
            or (move.action == "pass" and move.score == 0)
        )

    staggered_second = (
        not sheet.went_first
        and len(sheet.rows) > 0
        and _is_staggered_row1_placeholder(sheet.rows[0].player_move)
    )
    for row in sheet.rows:
        p_move = (
            None
            if staggered_second and row.row_number == 1
            else row.player_move
        )
        if sheet.went_first or staggered_second:
            append_side(player_nick, p_move)
            append_side(opponent_nick, row.opponent_move)
        else:
            append_side(opponent_nick, row.opponent_move)
            append_side(player_nick, p_move)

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
