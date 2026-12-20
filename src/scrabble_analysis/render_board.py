"""Woogles-style SVG Scrabble board and rack renderer for Markdown coaching reports."""

from __future__ import annotations

from html import escape
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from scrabble_analysis.analyze import GameAnalysis
from scrabble_analysis.board import (
    BOARD_SIZE,
    DOUBLE_LETTER,
    DOUBLE_WORD,
    LETTER_VALUES,
    TRIPLE_LETTER,
    TRIPLE_WORD,
    Board,
    Direction,
    Placement,
    parse_coord,
)
from scrabble_analysis.gcg import EventKind, GcgGame

# Define Woogles-inspired board and tile colors.
_COLOR_BG = "#FFFFFF"
_COLOR_GRID_LINE = "#BDBDBD"
_COLOR_BORDER = "#9E9E9E"
_COLOR_COORD_TEXT = "#333333"
_COLOR_3W = "#A62C2B"
_COLOR_2W = "#F4B8B8"
_COLOR_3L = "#2E86C1"
_COLOR_2L = "#B8E3EF"
_COLOR_EMPTY = "#FFFFFF"

_COLOR_TILE_BG = "#5D2382"
_COLOR_TILE_FG = "#FFFFFF"
_COLOR_BLANK_CIRCLE = "#D6C2E4"
_COLOR_BLANK_FG = "#3E1C59"

_COLOR_HIGHLIGHT_BG = "#ECA800"
_COLOR_HIGHLIGHT_FG = "#222222"
_COLOR_HIGHLIGHT_BLANK_CIRCLE = "#FFF3C4"
_COLOR_HIGHLIGHT_BLANK_FG = "#222222"

_COL_LABELS = "ABCDEFGHIJKLMNO"


def move_slug(move_desc: str) -> str:
    """Convert a move description like '15F pI(C)A(Y)UNES' or '(exch OOQU)' into a safe filename slug."""
    cleaned = move_desc.strip().rstrip("*")
    exch_m = re.match(r"^\(exch\s+([A-Za-z?]+)\)$", cleaned, flags=re.IGNORECASE)
    if exch_m:
        tiles = exch_m.group(1).replace("?", "blank")
        return f"exch-{tiles}"
    if cleaned.lower() in ("(pass)", "pass", "-"):
        return "pass"
    parts = cleaned.split(None, 1)
    if len(parts) == 2:
        coord = re.sub(r"[^A-Za-z0-9]", "", parts[0])
        word = re.sub(r"[^A-Za-z0-9]", "", parts[1])
        return f"{coord}-{word}"
    return re.sub(r"[^A-Za-z0-9]+", "-", cleaned).strip("-") or "move"


def apply_move_to_board(
    board: Board,
    move_desc: str,
) -> Tuple[Board, Set[Tuple[int, int]]]:
    """Apply a move string onto a copy of board and return (new_board, newly_placed_coords)."""
    new_board = board.copy()
    cleaned = move_desc.strip().rstrip("*")
    if not cleaned or cleaned.startswith("(") or cleaned.lower() in ("pass", "-"):
        return new_board, set()
    parts = cleaned.split(None, 1)
    if len(parts) != 2:
        return new_board, set()
    coord_str, raw_word = parts
    try:
        row, col, direction = parse_coord(coord_str)
    except ValueError:
        return new_board, set()

    # Expand parenthesized play-through letters so every character maps to one board square.
    plain_word = re.sub(r"[()]", "", raw_word)
    dr, dc = (0, 1) if direction == Direction.ACROSS else (1, 0)
    placed_coords: Set[Tuple[int, int]] = set()

    for idx, ch in enumerate(plain_word):
        r = row + dr * idx
        c = col + dc * idx
        if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE):
            return board.copy(), set()
        if ch == ".":
            continue
        if new_board.get(r, c) is None:
            new_board.set(r, c, ch)
            placed_coords.add((r, c))

    return new_board, placed_coords


def _square_fill(row: int, col: int) -> str:
    """Return the background fill color for an empty square at (row, col)."""
    pos = (row, col)
    if pos in TRIPLE_WORD:
        return _COLOR_3W
    if pos in DOUBLE_WORD:
        return _COLOR_2W
    if pos in TRIPLE_LETTER:
        return _COLOR_3L
    if pos in DOUBLE_LETTER:
        return _COLOR_2L
    return _COLOR_EMPTY


def _render_tile_svg(
    x: float,
    y: float,
    size: float,
    tile: str,
    *,
    highlighted: bool = False,
) -> List[str]:
    """Render a single Scrabble tile (natural, assigned blank, or rack '?') as SVG elements."""
    radius = round(size * 0.12, 2)
    is_rack_blank = tile == "?"
    is_board_blank = tile.islower()
    bg = _COLOR_HIGHLIGHT_BG if highlighted else _COLOR_TILE_BG
    fg = _COLOR_HIGHLIGHT_FG if highlighted else _COLOR_TILE_FG
    circle_fill = (
        _COLOR_HIGHLIGHT_BLANK_CIRCLE if highlighted else _COLOR_BLANK_CIRCLE
    )
    blank_fg = _COLOR_HIGHLIGHT_BLANK_FG if highlighted else _COLOR_BLANK_FG

    elems = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" '
        f'rx="{radius}" ry="{radius}" fill="{bg}" />'
    ]
    cx = x + size / 2.0
    cy = y + size / 2.0

    if is_rack_blank:
        cr = size * 0.34
        elems.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{cr:.1f}" fill="{circle_fill}" />'
        )
        return elems

    if is_board_blank:
        cr = size * 0.37
        font_sz = size * 0.56
        elems.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{cr:.1f}" fill="{circle_fill}" />'
        )
        elems.append(
            f'<text x="{cx:.1f}" y="{cy + font_sz * 0.35:.1f}" text-anchor="middle" '
            f'font-family="SF Pro Display, Segoe UI, Helvetica Neue, Arial, sans-serif" '
            f'font-weight="700" font-size="{font_sz:.1f}" fill="{blank_fg}">'
            f'{escape(tile.upper())}</text>'
        )
        return elems

    # Render a natural uppercase letter with its bottom-right subscript point value.
    letter = tile.upper()
    val = LETTER_VALUES.get(letter, 0)
    letter_sz = size * 0.58
    val_sz = size * 0.24
    letter_x = x + size * 0.44
    letter_y = y + size * 0.68
    val_x = x + size * 0.88
    val_y = y + size * 0.88
    elems.append(
        f'<text x="{letter_x:.1f}" y="{letter_y:.1f}" text-anchor="middle" '
        f'font-family="SF Pro Display, Segoe UI, Helvetica Neue, Arial, sans-serif" '
        f'font-weight="700" font-size="{letter_sz:.1f}" fill="{fg}">'
        f'{escape(letter)}</text>'
    )
    elems.append(
        f'<text x="{val_x:.1f}" y="{val_y:.1f}" text-anchor="end" '
        f'font-family="SF Pro Display, Segoe UI, Helvetica Neue, Arial, sans-serif" '
        f'font-weight="600" font-size="{val_sz:.1f}" fill="{fg}">'
        f'{val}</text>'
    )
    return elems


def render_board_svg(
    board: Board,
    *,
    highlight_coords: Optional[Set[Tuple[int, int]]] = None,
    rack: Optional[str] = None,
    cell_size: int = 30,
) -> str:
    """Render a 15x15 Scrabble board (and optional rack row below) as a standalone SVG string."""
    highlights = highlight_coords or set()
    margin_left = 26
    margin_top = 24
    margin_right = 12
    margin_bottom = 14
    grid_px = BOARD_SIZE * cell_size

    rack_clean = (rack or "").strip()
    rack_tile_size = round(cell_size * 1.28)
    rack_gap = 6
    rack_section_h = (rack_tile_size + 24) if rack_clean else 0

    total_w = margin_left + grid_px + margin_right
    total_h = margin_top + grid_px + margin_bottom + rack_section_h

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" '
        f'width="{total_w}" height="{total_h}">',
        f'<rect x="0" y="0" width="{total_w}" height="{total_h}" fill="{_COLOR_BG}" />',
    ]

    # Render column labels A-O across the top.
    coord_font = round(cell_size * 0.43, 1)
    for c in range(BOARD_SIZE):
        cx = margin_left + c * cell_size + cell_size / 2.0
        lines.append(
            f'<text x="{cx:.1f}" y="{margin_top - 7:.1f}" text-anchor="middle" '
            f'font-family="SF Mono, Menlo, Consolas, monospace" '
            f'font-size="{coord_font}" fill="{_COLOR_COORD_TEXT}">{_COL_LABELS[c]}</text>'
        )

    # Render row labels 1-15 down the left.
    for r in range(BOARD_SIZE):
        cy = margin_top + r * cell_size + cell_size / 2.0 + coord_font * 0.35
        lines.append(
            f'<text x="{margin_left - 7:.1f}" y="{cy:.1f}" text-anchor="end" '
            f'font-family="SF Mono, Menlo, Consolas, monospace" '
            f'font-size="{coord_font}" fill="{_COLOR_COORD_TEXT}">{r + 1}</text>'
        )

    # Render the 15x15 empty bonus squares and grid lines.
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            sx = margin_left + c * cell_size
            sy = margin_top + r * cell_size
            fill = _square_fill(r, c)
            lines.append(
                f'<rect x="{sx}" y="{sy}" width="{cell_size}" height="{cell_size}" '
                f'fill="{fill}" stroke="{_COLOR_GRID_LINE}" stroke-width="1" />'
            )

    # Render outer board border.
    lines.append(
        f'<rect x="{margin_left}" y="{margin_top}" width="{grid_px}" height="{grid_px}" '
        f'fill="none" stroke="{_COLOR_BORDER}" stroke-width="1.5" />'
    )

    # Render placed tiles slightly inset so grid lines remain crisp.
    inset = 1.0
    tile_px = cell_size - 2 * inset
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            ch = board.get(r, c)
            if ch is None:
                continue
            tx = margin_left + c * cell_size + inset
            ty = margin_top + r * cell_size + inset
            lines.extend(
                _render_tile_svg(
                    tx,
                    ty,
                    tile_px,
                    ch,
                    highlighted=((r, c) in highlights),
                )
            )

    # Render the optional rack row centered beneath the board in Woogles purple.
    if rack_clean:
        n_tiles = len(rack_clean)
        rack_w = n_tiles * rack_tile_size + max(0, n_tiles - 1) * rack_gap
        start_x = margin_left + (grid_px - rack_w) / 2.0
        rack_y = margin_top + grid_px + 18
        for idx, ch in enumerate(rack_clean):
            tx = start_x + idx * (rack_tile_size + rack_gap)
            lines.extend(
                _render_tile_svg(
                    tx,
                    rack_y,
                    float(rack_tile_size),
                    ch,
                    highlighted=False,
                )
            )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def replay_board_states(game: GcgGame) -> Tuple[Board, Set[Tuple[int, int]], Dict[int, Board]]:
    """Replay a GcgGame and return (final_board, last_play_coords, pre_turn_boards_by_ply)."""
    board = Board()
    pre_turn_boards: Dict[int, Board] = {}
    turn_counter = 0
    last_result = None
    last_play_coords: Set[Tuple[int, int]] = set()

    for ev in game.events:
        if ev.kind in (
            EventKind.PLAY,
            EventKind.EXCHANGE,
            EventKind.PASS,
            EventKind.CHALLENGE_BONUS,
            EventKind.PHONY_WITHDRAWAL,
        ):
            turn_counter += 1
            pre_turn_boards[turn_counter] = board.copy()
        if ev.kind == EventKind.PLAY and ev.coord and ev.word:
            try:
                row, col, direction = parse_coord(ev.coord)
                last_result = board.apply_placement(Placement(row, col, direction, ev.word))
                last_play_coords = {(r, c) for r, c, _ in last_result.tiles_placed}
            except ValueError:
                last_result = None
        elif ev.kind == EventKind.PHONY_WITHDRAWAL and last_result is not None:
            board.undo_placement(last_result)
            last_result = None

    return board, last_play_coords, pre_turn_boards


def generate_game_board_svgs(
    game: GcgGame,
    analysis: GameAnalysis,
    boards_dir: Path,
    *,
    display_turns: Optional[Dict[int, int]] = None,
    include_severities: Sequence[str] = ("MEDIUM", "LARGE"),
    relative_prefix: str = "./boards",
) -> Tuple[str, Dict[int, str]]:
    """Generate final and per-mistake-turn board SVGs, reusing identical move SVGs across engines."""
    boards_dir.mkdir(parents=True, exist_ok=True)
    final_board, last_play_coords, pre_turn_boards = replay_board_states(game)

    final_svg_path = boards_dir / "final.svg"
    if not final_svg_path.exists():
        final_svg_path.write_text(
            render_board_svg(final_board, highlight_coords=last_play_coords),
            encoding="utf-8",
        )
    final_rel = f"{relative_prefix}/final.svg"

    severity_set = {s.upper() for s in include_severities}
    turn_svg_rel: Dict[int, str] = {}
    for t in analysis.turns:
        if t.was_optimal or t.mistake_size.upper() not in severity_set:
            continue
        pre_board = pre_turn_boards.get(t.turn_number)
        if pre_board is None:
            continue
        disp_turn = (display_turns or {}).get(t.turn_number, t.turn_number)
        slug = move_slug(t.optimal_move)
        filename = f"turn-{disp_turn:02d}-{slug}.svg"
        svg_path = boards_dir / filename
        if not svg_path.exists():
            opt_board, opt_coords = apply_move_to_board(pre_board, t.optimal_move)
            svg_path.write_text(
                render_board_svg(
                    opt_board,
                    highlight_coords=opt_coords,
                    rack=t.rack,
                ),
                encoding="utf-8",
            )
        turn_svg_rel[t.turn_number] = f"{relative_prefix}/{filename}"

    return final_rel, turn_svg_rel
