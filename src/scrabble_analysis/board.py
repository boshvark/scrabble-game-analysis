"""Standard 15x15 Scrabble board, tile bag, placement validation, and scoring."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

BOARD_SIZE = 15
CENTER = (7, 7)

LETTER_VALUES: Dict[str, int] = {
    "A": 1,
    "B": 3,
    "C": 3,
    "D": 2,
    "E": 1,
    "F": 4,
    "G": 2,
    "H": 4,
    "I": 1,
    "J": 8,
    "K": 5,
    "L": 1,
    "M": 3,
    "N": 1,
    "O": 1,
    "P": 3,
    "Q": 10,
    "R": 1,
    "S": 1,
    "T": 1,
    "U": 1,
    "V": 4,
    "W": 4,
    "X": 8,
    "Y": 4,
    "Z": 10,
    "?": 0,
}

LETTER_DISTRIBUTION: Dict[str, int] = {
    "A": 9,
    "B": 2,
    "C": 2,
    "D": 4,
    "E": 12,
    "F": 2,
    "G": 3,
    "H": 2,
    "I": 9,
    "J": 1,
    "K": 1,
    "L": 4,
    "M": 2,
    "N": 6,
    "O": 8,
    "P": 2,
    "Q": 1,
    "R": 6,
    "S": 4,
    "T": 6,
    "U": 4,
    "V": 2,
    "W": 2,
    "X": 1,
    "Y": 2,
    "Z": 1,
    "?": 2,
}

# Define standard Scrabble premium square coordinates as (row, col) tuples.
TRIPLE_WORD = frozenset(
    {
        (0, 0), (0, 7), (0, 14),
        (7, 0), (7, 14),
        (14, 0), (14, 7), (14, 14),
    }
)

DOUBLE_WORD = frozenset(
    {
        (1, 1), (2, 2), (3, 3), (4, 4),
        (7, 7),
        (10, 10), (11, 11), (12, 12), (13, 13),
        (1, 13), (2, 12), (3, 11), (4, 10),
        (10, 4), (11, 3), (12, 2), (13, 1),
    }
)

TRIPLE_LETTER = frozenset(
    {
        (1, 5), (1, 9),
        (5, 1), (5, 5), (5, 9), (5, 13),
        (9, 1), (9, 5), (9, 9), (9, 13),
        (13, 5), (13, 9),
    }
)

DOUBLE_LETTER = frozenset(
    {
        (0, 3), (0, 11),
        (2, 6), (2, 8),
        (3, 0), (3, 7), (3, 14),
        (6, 2), (6, 6), (6, 8), (6, 12),
        (7, 3), (7, 11),
        (8, 2), (8, 6), (8, 8), (8, 12),
        (11, 0), (11, 7), (11, 14),
        (12, 6), (12, 8),
        (14, 3), (14, 11),
    }
)


class Direction(Enum):
    """Orientation of a tile placement on the board."""

    ACROSS = "across"
    DOWN = "down"


@dataclass(frozen=True)
class Placement:
    """A tile placement in .gcg coordinates and play notation."""

    row: int
    col: int
    direction: Direction
    word: str

    @property
    def coord(self) -> str:
        """Return the .gcg coordinate string for this placement."""
        return format_coord(self.row, self.col, self.direction)


@dataclass(frozen=True)
class PlacementResult:
    """Validated placement details, formed words, and exact score."""

    placement: Placement
    score: int
    main_word: str
    cross_words: Tuple[str, ...]
    tiles_placed: Tuple[Tuple[int, int, str], ...]
    rack_tiles_used: str


def parse_coord(coord: str) -> Tuple[int, int, Direction]:
    """Parse a .gcg coordinate such as '8G' (across) or 'A8' (down)."""
    text = coord.strip().upper()
    if len(text) < 2:
        raise ValueError(f"Invalid coordinate: {coord!r}")

    if text[0].isdigit():
        # Across plays place the 1-based row number before the column letter.
        col_char = text[-1]
        row_str = text[:-1]
        if not col_char.isalpha() or not row_str.isdigit():
            raise ValueError(f"Invalid across coordinate: {coord!r}")
        row = int(row_str) - 1
        col = ord(col_char) - ord("A")
        direction = Direction.ACROSS
    elif text[0].isalpha():
        # Down plays place the column letter before the 1-based row number.
        col_char = text[0]
        row_str = text[1:]
        if not row_str.isdigit():
            raise ValueError(f"Invalid down coordinate: {coord!r}")
        row = int(row_str) - 1
        col = ord(col_char) - ord("A")
        direction = Direction.DOWN
    else:
        raise ValueError(f"Invalid coordinate: {coord!r}")

    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
        raise ValueError(f"Coordinate out of bounds: {coord!r}")

    return row, col, direction


def format_coord(row: int, col: int, direction: Direction) -> str:
    """Format a 0-indexed (row, col, direction) triple as a .gcg coordinate."""
    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
        raise ValueError(f"Coordinate out of bounds: ({row}, {col})")
    col_char = chr(ord("A") + col)
    row_num = row + 1
    if direction == Direction.ACROSS:
        return f"{row_num}{col_char}"
    return f"{col_char}{row_num}"


def tile_value(tile: str) -> int:
    """Return the face value of a board tile (lowercase letters are blanks worth 0)."""
    if tile.islower() or tile == "?":
        return 0
    return LETTER_VALUES[tile]


def rack_value(tiles: str) -> int:
    """Return the sum of tile values in a rack string."""
    return sum(LETTER_VALUES[ch] for ch in tiles)


def sort_rack(rack: str) -> str:
    """Sort a rack string alphabetically with blanks ('?') placed before A-Z letters."""
    return "".join(sorted(rack, key=lambda ch: (0 if ch == "?" else 1, ch)))


def square_multipliers(row: int, col: int) -> Tuple[int, int]:
    """Return (letter_multiplier, word_multiplier) for a newly covered square."""
    pos = (row, col)
    if pos in TRIPLE_WORD:
        return 1, 3
    if pos in DOUBLE_WORD:
        return 1, 2
    if pos in TRIPLE_LETTER:
        return 3, 1
    if pos in DOUBLE_LETTER:
        return 2, 1
    return 1, 1


class Board:
    """Mutable 15x15 Scrabble board storing uppercase natural tiles and lowercase blanks."""

    def __init__(self, grid: Optional[Sequence[Sequence[Optional[str]]]] = None) -> None:
        if grid is None:
            self._grid: List[List[Optional[str]]] = [
                [None for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)
            ]
        else:
            if len(grid) != BOARD_SIZE or any(len(row) != BOARD_SIZE for row in grid):
                raise ValueError(f"Board grid must be {BOARD_SIZE}x{BOARD_SIZE}.")
            self._grid = [list(row) for row in grid]

    def copy(self) -> Board:
        """Return a deep copy of this board."""
        return Board(self._grid)

    def get(self, row: int, col: int) -> Optional[str]:
        """Return the tile at (row, col), or None if the square is empty."""
        return self._grid[row][col]

    def set(self, row: int, col: int, tile: Optional[str]) -> None:
        """Set the tile at (row, col) directly."""
        self._grid[row][col] = tile

    def is_empty(self) -> bool:
        """Return True if no tiles have been placed on the board."""
        return all(cell is None for row in self._grid for cell in row)

    def tile_counts(self) -> Counter[str]:
        """Count all tiles currently on the board, mapping blanks to '?'."""
        counts: Counter[str] = Counter()
        for row in self._grid:
            for cell in row:
                if cell is not None:
                    counts["?" if cell.islower() else cell] += 1
        return counts

    def evaluate_placement(self, placement: Placement) -> PlacementResult:
        """Validate a placement against Scrabble rules and compute its exact score."""
        dr, dc = (0, 1) if placement.direction == Direction.ACROSS else (1, 0)
        word = placement.word
        if not word:
            raise ValueError("Placement word must not be empty.")

        end_r = placement.row + dr * (len(word) - 1)
        end_c = placement.col + dc * (len(word) - 1)
        if not (
            0 <= placement.row < BOARD_SIZE
            and 0 <= placement.col < BOARD_SIZE
            and 0 <= end_r < BOARD_SIZE
            and 0 <= end_c < BOARD_SIZE
        ):
            raise ValueError(f"Placement {placement.coord} {word} exceeds board bounds.")

        # Reject plays that are immediately adjacent to an existing tile along the main axis.
        before_r, before_c = placement.row - dr, placement.col - dc
        if 0 <= before_r < BOARD_SIZE and 0 <= before_c < BOARD_SIZE:
            if self._grid[before_r][before_c] is not None:
                raise ValueError(
                    f"Placement {placement.coord} {word} has an adjacent tile before its start."
                )
        after_r, after_c = end_r + dr, end_c + dc
        if 0 <= after_r < BOARD_SIZE and 0 <= after_c < BOARD_SIZE:
            if self._grid[after_r][after_c] is not None:
                raise ValueError(
                    f"Placement {placement.coord} {word} has an adjacent tile after its end."
                )

        tiles_placed: List[Tuple[int, int, str]] = []
        rack_tiles: List[str] = []
        main_letters: List[str] = []
        used_existing = False
        touches_existing = False
        covers_center = False

        main_sum = 0
        main_word_mult = 1

        for idx, ch in enumerate(word):
            r = placement.row + dr * idx
            c = placement.col + dc * idx
            existing = self._grid[r][c]

            if (r, c) == CENTER:
                covers_center = True

            if ch == ".":
                if existing is None:
                    raise ValueError(
                        f"Play-through '.' at ({r}, {c}) has no tile on the board."
                    )
                used_existing = True
                main_letters.append(existing.upper())
                main_sum += tile_value(existing)
            else:
                if not ch.isalpha():
                    raise ValueError(f"Invalid tile character {ch!r} in {word!r}.")
                if existing is not None:
                    raise ValueError(
                        f"Cannot place {ch!r} on occupied square ({r}, {c}) containing {existing!r}."
                    )
                tiles_placed.append((r, c, ch))
                rack_tiles.append("?" if ch.islower() else ch)
                main_letters.append(ch.upper())

                l_mult, w_mult = square_multipliers(r, c)
                main_sum += tile_value(ch) * l_mult
                main_word_mult *= w_mult

                # Check perpendicular adjacency for connectivity.
                for nr, nc in ((r - dc, c - dr), (r + dc, c + dr)):
                    if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                        if self._grid[nr][nc] is not None:
                            touches_existing = True

        if not tiles_placed:
            raise ValueError(f"Placement {placement.coord} {word} places no new tiles.")
        if len(tiles_placed) > 7:
            raise ValueError(f"Placement {placement.coord} {word} places more than 7 tiles.")

        if self.is_empty():
            if not covers_center:
                raise ValueError("The opening play must cover the center square 8H.")
            if len(word) < 2:
                raise ValueError("The opening play must be at least two letters long.")
        else:
            if not (used_existing or touches_existing):
                raise ValueError(
                    f"Placement {placement.coord} {word} does not connect to existing tiles."
                )

        total_score = 0
        if len(word) >= 2:
            total_score += main_sum * main_word_mult

        # Score any perpendicular cross-words formed by newly placed tiles.
        cross_words: List[str] = []
        pdr, pdc = dc, dr
        for r, c, ch in tiles_placed:
            sr, sc = r, c
            while 0 <= sr - pdr < BOARD_SIZE and 0 <= sc - pdc < BOARD_SIZE:
                if self._grid[sr - pdr][sc - pdc] is None:
                    break
                sr -= pdr
                sc -= pdc

            er, ec = r, c
            while 0 <= er + pdr < BOARD_SIZE and 0 <= ec + pdc < BOARD_SIZE:
                if self._grid[er + pdr][ec + pdc] is None:
                    break
                er += pdr
                ec += pdc

            if (sr, sc) == (er, ec):
                continue

            cw_letters: List[str] = []
            cw_sum = 0
            cw_mult = 1
            cr, cc = sr, sc
            while True:
                if (cr, cc) == (r, c):
                    l_mult, w_mult = square_multipliers(r, c)
                    cw_letters.append(ch.upper())
                    cw_sum += tile_value(ch) * l_mult
                    cw_mult *= w_mult
                else:
                    existing = self._grid[cr][cc]
                    assert existing is not None
                    cw_letters.append(existing.upper())
                    cw_sum += tile_value(existing)
                if (cr, cc) == (er, ec):
                    break
                cr += pdr
                cc += pdc

            cross_words.append("".join(cw_letters))
            total_score += cw_sum * cw_mult

        if len(tiles_placed) == 7:
            total_score += 50

        return PlacementResult(
            placement=placement,
            score=total_score,
            main_word="".join(main_letters),
            cross_words=tuple(cross_words),
            tiles_placed=tuple(tiles_placed),
            rack_tiles_used="".join(rack_tiles),
        )

    def apply_placement(self, placement: Placement) -> PlacementResult:
        """Validate, score, and commit a placement onto the board."""
        result = self.evaluate_placement(placement)
        for r, c, ch in result.tiles_placed:
            self._grid[r][c] = ch
        return result

    def undo_placement(self, result: PlacementResult) -> None:
        """Remove tiles committed by a previously applied PlacementResult."""
        for r, c, _ in result.tiles_placed:
            self._grid[r][c] = None

    def to_ascii(self) -> str:
        """Render the board as a compact ASCII grid for debugging."""
        header = "   " + " ".join(chr(ord("A") + c) for c in range(BOARD_SIZE))
        lines = [header]
        for r in range(BOARD_SIZE):
            cells = " ".join(self._grid[r][c] or "." for c in range(BOARD_SIZE))
            lines.append(f"{r + 1:2d} {cells}")
        return "\n".join(lines)
