"""Parser, serializer, and deterministic replay validator for .gcg Scrabble games."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Dict, List, Optional, Tuple

from scrabble_analysis.board import (
    LETTER_DISTRIBUTION,
    Board,
    Placement,
    PlacementResult,
    parse_coord,
    rack_value,
)


class EventKind(Enum):
    """Types of turn and scoring events that can appear in a .gcg file."""

    PLAY = "play"
    EXCHANGE = "exchange"
    PASS = "pass"
    CHALLENGE_BONUS = "challenge_bonus"
    PHONY_WITHDRAWAL = "phony_withdrawal"
    END_RACK_BONUS = "end_rack_bonus"
    END_RACK_PENALTY = "end_rack_penalty"
    TIME_PENALTY = "time_penalty"


@dataclass
class GcgEvent:
    """A single event line from a .gcg file, with optional inline #note lines."""

    player: str
    kind: EventKind
    rack: str = ""
    coord: Optional[str] = None
    word: Optional[str] = None
    exchanged: Optional[str] = None
    unplayed: Optional[str] = None
    score: int = 0
    cumulative: int = 0
    notes: List[str] = field(default_factory=list)

    def format_line(self) -> str:
        """Serialize this event back into canonical .gcg line format."""
        signed_score = f"+{self.score}" if self.score >= 0 else str(self.score)
        if self.kind == EventKind.PLAY:
            return f">{self.player}: {self.rack} {self.coord} {self.word} {signed_score} {self.cumulative}"
        if self.kind == EventKind.EXCHANGE:
            return f">{self.player}: {self.rack} -{self.exchanged} {signed_score} {self.cumulative}"
        if self.kind == EventKind.PASS:
            return f">{self.player}: {self.rack} - {signed_score} {self.cumulative}"
        if self.kind == EventKind.CHALLENGE_BONUS:
            return f">{self.player}: {self.rack} (challenge) {signed_score} {self.cumulative}"
        if self.kind == EventKind.PHONY_WITHDRAWAL:
            return f">{self.player}: {self.rack} -- {signed_score} {self.cumulative}"
        if self.kind in (EventKind.END_RACK_BONUS, EventKind.END_RACK_PENALTY):
            return f">{self.player}: ({self.unplayed}) {signed_score} {self.cumulative}"
        if self.kind == EventKind.TIME_PENALTY:
            return f">{self.player}: {self.rack} (time) {signed_score} {self.cumulative}"
        raise ValueError(f"Unsupported event kind: {self.kind}")


@dataclass
class GcgGame:
    """Structured representation of a .gcg Scrabble game."""

    player1_nick: str
    player1_name: str
    player2_nick: str
    player2_name: str
    lexicon: str = "NWL23"
    game_type: str = "classic"
    character_encoding: str = "UTF-8"
    game_id: Optional[str] = None
    extra_headers: List[Tuple[str, str]] = field(default_factory=list)
    events: List[GcgEvent] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


class ReplayError(Exception):
    """Raised when a .gcg game fails deterministic rules or scoring validation."""


@dataclass
class ReplayResult:
    """Final board state, scores, and per-play placement results from replaying a game."""

    board: Board
    scores: Dict[str, int]
    placement_results: Dict[int, PlacementResult]
    final_tile_counts: Counter[str]


_EVENT_RE = re.compile(r"^>([^:]+):(.*)$")


def _parse_event_line(line: str, line_no: int) -> GcgEvent:
    """Parse a single '>' event line into a GcgEvent."""
    match = _EVENT_RE.match(line)
    if not match:
        raise ValueError(f"Line {line_no}: malformed event line: {line!r}")

    player = match.group(1).strip()
    rest = match.group(2).strip()
    tokens = rest.split()
    if len(tokens) < 3:
        raise ValueError(f"Line {line_no}: too few tokens in event line: {line!r}")

    cumulative = int(tokens[-1])
    score = int(tokens[-2])
    body = tokens[:-2]

    # Handle rackless parenthesized events such as '(challenge)', '(time)', or '(RRT) +6 535'.
    if len(body) == 1 and body[0].startswith("(") and body[0].endswith(")"):
        inner = body[0][1:-1]
        if inner == "challenge":
            return GcgEvent(
                player=player,
                kind=EventKind.CHALLENGE_BONUS,
                rack="",
                score=score,
                cumulative=cumulative,
            )
        if inner in ("time", "overtime"):
            return GcgEvent(
                player=player,
                kind=EventKind.TIME_PENALTY,
                rack="",
                score=score,
                cumulative=cumulative,
            )
        kind = EventKind.END_RACK_BONUS if score >= 0 else EventKind.END_RACK_PENALTY
        return GcgEvent(
            player=player,
            kind=kind,
            unplayed=inner,
            score=score,
            cumulative=cumulative,
        )

    # Handle rackless pass or exchange lines when opponent racks were not recorded.
    if len(body) == 1 and body[0] == "-":
        return GcgEvent(
            player=player,
            kind=EventKind.PASS,
            rack="",
            score=score,
            cumulative=cumulative,
        )
    if len(body) == 1 and body[0].startswith("-") and len(body[0]) > 1:
        return GcgEvent(
            player=player,
            kind=EventKind.EXCHANGE,
            rack="",
            exchanged=body[0][1:],
            score=score,
            cumulative=cumulative,
        )

    if len(body) == 2:
        rack, action = body
        if action == "(challenge)":
            return GcgEvent(
                player=player,
                kind=EventKind.CHALLENGE_BONUS,
                rack=rack,
                score=score,
                cumulative=cumulative,
            )
        if action == "(time)":
            return GcgEvent(
                player=player,
                kind=EventKind.TIME_PENALTY,
                rack=rack,
                score=score,
                cumulative=cumulative,
            )
        if action == "--":
            return GcgEvent(
                player=player,
                kind=EventKind.PHONY_WITHDRAWAL,
                rack=rack,
                score=score,
                cumulative=cumulative,
            )
        if action == "-":
            return GcgEvent(
                player=player,
                kind=EventKind.PASS,
                rack=rack,
                score=score,
                cumulative=cumulative,
            )
        if action.startswith("-") and len(action) > 1:
            return GcgEvent(
                player=player,
                kind=EventKind.EXCHANGE,
                rack=rack,
                exchanged=action[1:],
                score=score,
                cumulative=cumulative,
            )

    if len(body) == 3:
        rack, coord, word = body
        return GcgEvent(
            player=player,
            kind=EventKind.PLAY,
            rack=rack,
            coord=coord,
            word=word,
            score=score,
            cumulative=cumulative,
        )

    raise ValueError(f"Line {line_no}: unrecognized event format: {line!r}")


def parse_gcg(text: str) -> GcgGame:
    """Parse .gcg file text into a GcgGame object."""
    player1_nick = ""
    player1_name = ""
    player2_nick = ""
    player2_name = ""
    lexicon = "NWL23"
    game_type = "classic"
    character_encoding = "UTF-8"
    game_id: Optional[str] = None
    extra_headers: List[Tuple[str, str]] = []
    events: List[GcgEvent] = []
    notes: List[str] = []
    pending_notes: List[str] = []
    saw_blank_after_event = False

    for line_no, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            if events:
                if pending_notes:
                    # Flush inline notes before the blank-line separator onto the preceding event.
                    events[-1].notes.extend(pending_notes)
                    pending_notes.clear()
                saw_blank_after_event = True
            continue

        if line.startswith("#"):
            parts = line[1:].split(None, 1)
            key = parts[0]
            val = parts[1] if len(parts) > 1 else ""
            if key == "character-encoding":
                character_encoding = val
            elif key == "id":
                game_id = val
            elif key == "lexicon":
                lexicon = val
            elif key == "game-type":
                game_type = val
            elif key == "player1":
                p_parts = val.split(None, 1)
                player1_nick = p_parts[0]
                player1_name = p_parts[1] if len(p_parts) > 1 else p_parts[0]
            elif key == "player2":
                p_parts = val.split(None, 1)
                player2_nick = p_parts[0]
                player2_name = p_parts[1] if len(p_parts) > 1 else p_parts[0]
            elif key == "note":
                if events and not saw_blank_after_event:
                    pending_notes.append(val)
                else:
                    notes.append(val)
            else:
                extra_headers.append((key, val))
        elif line.startswith(">"):
            if pending_notes and events:
                events[-1].notes.extend(pending_notes)
                pending_notes.clear()
            saw_blank_after_event = False
            events.append(_parse_event_line(line, line_no))
        else:
            raise ValueError(f"Line {line_no}: unexpected content: {line!r}")

    # Trailing #note lines after the final event belong to the game-level notes block.
    if pending_notes:
        notes.extend(pending_notes)

    return GcgGame(
        player1_nick=player1_nick,
        player1_name=player1_name,
        player2_nick=player2_nick,
        player2_name=player2_name,
        lexicon=lexicon,
        game_type=game_type,
        character_encoding=character_encoding,
        game_id=game_id,
        extra_headers=extra_headers,
        events=events,
        notes=notes,
    )


def write_gcg(game: GcgGame, include_notes: bool = True) -> str:
    """Serialize a GcgGame back to .gcg text."""
    lines: List[str] = [f"#character-encoding {game.character_encoding}"]
    if game.game_id:
        lines.append(f"#id {game.game_id}")
    lines.append(f"#lexicon {game.lexicon}")
    lines.append(f"#game-type {game.game_type}")
    lines.append(f"#player1 {game.player1_nick} {game.player1_name}")
    lines.append(f"#player2 {game.player2_nick} {game.player2_name}")
    for key, val in game.extra_headers:
        lines.append(f"#{key} {val}" if val else f"#{key}")
    for event in game.events:
        lines.append(event.format_line())
        if include_notes and event.notes:
            for note in event.notes:
                lines.append(f"#note {note}" if note else "#note")
    if include_notes and game.notes:
        lines.append("")
        for note in game.notes:
            lines.append(f"#note {note}" if note else "#note")
    return "\n".join(lines) + "\n"


def _rack_contains(rack: str, required: str) -> bool:
    """Return True if the rack multiset contains all required tiles."""
    rack_counts = Counter(rack)
    req_counts = Counter(required)
    return all(rack_counts[tile] >= count for tile, count in req_counts.items())


def replay_game(game: GcgGame) -> ReplayResult:
    """Replay every event in a GcgGame and verify board legality, racks, and exact scores."""
    board = Board()
    scores: Dict[str, int] = {
        game.player1_nick: 0,
        game.player2_nick: 0,
    }
    placement_results: Dict[int, PlacementResult] = {}
    last_play_by_player: Dict[str, Tuple[int, PlacementResult]] = {}
    unplayed_tiles: Counter[str] = Counter()

    for idx, event in enumerate(game.events):
        if event.player not in scores:
            raise ReplayError(f"Event {idx}: unknown player {event.player!r}.")

        if event.kind == EventKind.PLAY:
            assert event.coord is not None and event.word is not None
            try:
                row, col, direction = parse_coord(event.coord)
                placement = Placement(row=row, col=col, direction=direction, word=event.word)
                result = board.apply_placement(placement)
            except ValueError as exc:
                raise ReplayError(
                    f"Event {idx} ({event.player} {event.coord} {event.word}): {exc}"
                ) from exc

            if result.score != event.score:
                raise ReplayError(
                    f"Event {idx} ({event.player} {event.coord} {event.word}): "
                    f"computed score {result.score} != recorded score {event.score}."
                )

            if event.rack and not _rack_contains(event.rack, result.rack_tiles_used):
                raise ReplayError(
                    f"Event {idx} ({event.player}): rack {event.rack!r} does not contain "
                    f"placed tiles {result.rack_tiles_used!r}."
                )

            scores[event.player] += result.score
            placement_results[idx] = result
            last_play_by_player[event.player] = (idx, result)

        elif event.kind == EventKind.PHONY_WITHDRAWAL:
            if event.player not in last_play_by_player:
                raise ReplayError(
                    f"Event {idx} ({event.player}): phony withdrawal with no preceding play."
                )
            _, last_result = last_play_by_player.pop(event.player)
            if event.score != -last_result.score:
                raise ReplayError(
                    f"Event {idx} ({event.player}): phony withdrawal score {event.score} "
                    f"!= -{last_result.score}."
                )
            board.undo_placement(last_result)
            scores[event.player] += event.score

        elif event.kind == EventKind.EXCHANGE:
            assert event.exchanged is not None
            if event.score != 0:
                raise ReplayError(f"Event {idx} ({event.player}): exchange must score 0.")
            if event.rack and not _rack_contains(event.rack, event.exchanged):
                raise ReplayError(
                    f"Event {idx} ({event.player}): rack {event.rack!r} does not contain "
                    f"exchanged tiles {event.exchanged!r}."
                )

        elif event.kind == EventKind.PASS:
            if event.score != 0:
                raise ReplayError(f"Event {idx} ({event.player}): pass must score 0.")

        elif event.kind == EventKind.CHALLENGE_BONUS:
            scores[event.player] += event.score

        elif event.kind == EventKind.END_RACK_BONUS:
            assert event.unplayed is not None
            expected = 2 * rack_value(event.unplayed)
            if event.score != expected:
                raise ReplayError(
                    f"Event {idx} ({event.player}): end rack bonus {event.score} "
                    f"!= 2 * rack_value({event.unplayed!r}) ({expected})."
                )
            unplayed_tiles.update(event.unplayed)
            scores[event.player] += event.score

        elif event.kind == EventKind.END_RACK_PENALTY:
            assert event.unplayed is not None
            expected = -rack_value(event.unplayed)
            if event.score != expected:
                raise ReplayError(
                    f"Event {idx} ({event.player}): end rack penalty {event.score} "
                    f"!= -rack_value({event.unplayed!r}) ({expected})."
                )
            unplayed_tiles.update(event.unplayed)
            scores[event.player] += event.score

        elif event.kind == EventKind.TIME_PENALTY:
            scores[event.player] += event.score

        if scores[event.player] != event.cumulative:
            raise ReplayError(
                f"Event {idx} ({event.player}): cumulative score {scores[event.player]} "
                f"!= recorded cumulative {event.cumulative}."
            )

    final_counts = board.tile_counts() + unplayed_tiles
    for tile, count in final_counts.items():
        if count > LETTER_DISTRIBUTION.get(tile, 0):
            raise ReplayError(
                f"Tile distribution exceeded for {tile!r}: saw {count}, "
                f"max is {LETTER_DISTRIBUTION.get(tile, 0)}."
            )

    return ReplayResult(
        board=board,
        scores=scores,
        placement_results=placement_results,
        final_tile_counts=final_counts,
    )
