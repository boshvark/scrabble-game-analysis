"""Woogles-style SVG Scrabble board, rack, played-move overlay, and unseen-tiles renderer."""

from __future__ import annotations

from collections import Counter
from html import escape
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from scrabble_analysis.analyze import GameAnalysis
from scrabble_analysis.board import (
    BOARD_SIZE,
    DOUBLE_LETTER,
    DOUBLE_WORD,
    LETTER_DISTRIBUTION,
    LETTER_VALUES,
    TRIPLE_LETTER,
    TRIPLE_WORD,
    Board,
    Direction,
    Placement,
    parse_coord,
    sort_rack,
)
from scrabble_analysis.gcg import EventKind, GcgGame

# Define Woogles-inspired board, tile, and overlay colors.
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

# Severity-coded tile palettes matching the analysis emoji colors: (bg, fg, blank_circle, blank_fg).
SEVERITY_TILE_PALETTES: Dict[str, Tuple[str, str, str, str]] = {
    "OPTIMAL": ("#1E8E3E", "#FFFFFF", "#C8E6C9", "#14532D"),
    "SMALL": ("#EAB308", "#222222", "#FEF9C3", "#222222"),
    "SUBOPTIMAL": ("#EAB308", "#222222", "#FEF9C3", "#222222"),
    "MEDIUM": ("#EA580C", "#FFFFFF", "#FFEDD5", "#7C2D12"),
    "LARGE": ("#DC2626", "#FFFFFF", "#FEE2E2", "#7F1D1D"),
}
_COLOR_HEATMAP_OPP1 = "#0F172A"
_COLOR_HEATMAP_YOU2 = "#7E22CE"
_COLOR_HEATMAP_OPP3 = "#475569"
_COLOR_HEATMAP_DOT = "#1E293B"
_HEATMAP_THRESHOLD = 0.10

_COLOR_PLAYED_RED = "#C0392B"
_COLOR_PLAYED_TEXT = "#8B1A1A"

_COL_LABELS = "ABCDEFGHIJKLMNO"
_VOWELS = frozenset("AEIOU")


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


def compute_unseen_tiles(pre_board: Board, rack: str) -> str:
    """Return the sorted string of unseen tiles from the player's perspective before a turn."""
    unseen_counts = Counter(LETTER_DISTRIBUTION) - pre_board.tile_counts() - Counter(rack)
    return sort_rack("".join(ch * n for ch, n in unseen_counts.items() if n > 0))


def compute_move_leave(pre_board: Board, rack: str, move_desc: str) -> str:
    """Return the sorted leave remaining in rack after making move_desc on pre_board."""
    if not rack:
        return ""
    cleaned = move_desc.strip().rstrip("*")
    exch_m = re.match(r"^\(exch\s+([A-Za-z?]+)\)$", cleaned, flags=re.IGNORECASE)
    used: Counter[str] = Counter()
    if exch_m:
        used.update(exch_m.group(1).upper())
    elif cleaned.lower() not in ("(pass)", "pass", "-"):
        new_board, placed = apply_move_to_board(pre_board, move_desc)
        for r, c in placed:
            ch = new_board.get(r, c)
            if ch is not None:
                used["?" if ch.islower() else ch.upper()] += 1
    rem = Counter(rack) - used
    return sort_rack("".join(ch * n for ch, n in rem.items() if n > 0))


def format_move_legend_label(
    pre_board: Board,
    rack: str,
    move_desc: str,
    score: int,
) -> str:
    """Format a legend entry like 'I7 JOE (29) [IIPT]' (omitting brackets when leave is empty)."""
    leave = compute_move_leave(pre_board, rack, move_desc)
    leave_part = f" [{leave}]" if leave else ""
    return f"{move_desc} ({score}){leave_part}"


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
    highlight_palette: Optional[Tuple[str, str, str, str]] = None,
) -> List[str]:
    """Render a single Scrabble tile (natural, assigned blank, or rack '?') as SVG elements."""
    radius = round(size * 0.12, 2)
    is_rack_blank = tile == "?"
    is_board_blank = tile.islower()
    if highlighted:
        bg, fg, circle_fill, blank_fg = highlight_palette or (
            _COLOR_HIGHLIGHT_BG,
            _COLOR_HIGHLIGHT_FG,
            _COLOR_HIGHLIGHT_BLANK_CIRCLE,
            _COLOR_HIGHLIGHT_BLANK_FG,
        )
    else:
        bg = _COLOR_TILE_BG
        fg = _COLOR_TILE_FG
        circle_fill = _COLOR_BLANK_CIRCLE
        blank_fg = _COLOR_BLANK_FG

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
            f'class="s" font-weight="700" font-size="{font_sz:.1f}" fill="{blank_fg}">'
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
        f'class="s" font-weight="700" font-size="{letter_sz:.1f}" fill="{fg}">'
        f'{escape(letter)}</text>'
    )
    elems.append(
        f'<text x="{val_x:.1f}" y="{val_y:.1f}" text-anchor="end" '
        f'class="s" font-weight="600" font-size="{val_sz:.1f}" fill="{fg}">'
        f'{val}</text>'
    )
    return elems


def _render_played_overlay_svg(
    x: float,
    y: float,
    size: float,
    tile: str,
) -> List[str]:
    """Render a transparent red dotted outline with a small top-right red letter badge."""
    radius = round(size * 0.12, 2)
    elems = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" '
        f'rx="{radius}" ry="{radius}" fill="none" '
        f'stroke="{_COLOR_PLAYED_RED}" stroke-width="1.7" stroke-dasharray="2.5,1.8" />'
    ]
    badge_sz = 11.0
    bx = x + size - badge_sz - 1.0
    by = y + 1.0
    if tile.islower():
        # Render a circled red badge when the played tile is a blank.
        bcx = bx + badge_sz / 2.0
        bcy = by + badge_sz / 2.0
        elems.append(
            f'<circle cx="{bcx:.1f}" cy="{bcy:.1f}" r="{badge_sz / 2.0:.1f}" '
            f'fill="#FFFFFF" stroke="{_COLOR_PLAYED_RED}" stroke-width="1.2" />'
        )
        elems.append(
            f'<text x="{bcx:.1f}" y="{bcy + 2.8:.1f}" text-anchor="middle" '
            f'class="s" font-weight="700" font-size="8.2" fill="{_COLOR_PLAYED_RED}">'
            f'{escape(tile.upper())}</text>'
        )
    else:
        elems.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{badge_sz:.1f}" height="{badge_sz:.1f}" '
            f'rx="2.2" fill="{_COLOR_PLAYED_RED}" />'
        )
        elems.append(
            f'<text x="{bx + badge_sz / 2.0:.1f}" y="{by + 8.4:.1f}" text-anchor="middle" '
            f'class="s" font-weight="700" font-size="8.2" fill="#FFFFFF">'
            f'{escape(tile.upper())}</text>'
        )
    return elems


def render_board_svg(
    board: Board,
    *,
    highlight_coords: Optional[Set[Tuple[int, int]]] = None,
    highlight_severity: Optional[str] = None,
    played_overlay: Optional[Dict[Tuple[int, int], str]] = None,
    optimal_label: Optional[str] = None,
    optimal_prefix: str = "Optimal",
    played_label: Optional[str] = None,
    heatmap: Optional[Sequence[Sequence[float]]] = None,
    heatmaps_by_ply: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    rack: Optional[str] = None,
    unseen_tiles: Optional[str] = None,
    score_header: Optional[Tuple[str, int, str, int]] = None,
    cell_size: int = 30,
) -> str:
    """Render a 15x15 Scrabble board with optional score header, heatmap dots, severity-colored move, legend, rack, and unseen tiles."""
    highlights = highlight_coords or set()
    highlight_palette = (
        SEVERITY_TILE_PALETTES.get(highlight_severity.strip().upper())
        if highlight_severity
        else None
    )
    legend_swatch_color = highlight_palette[0] if highlight_palette else _COLOR_HIGHLIGHT_BG
    overlay = played_overlay or {}
    margin_left = 26
    header_h = 46 if score_header is not None else 0
    margin_top = 24 + header_h
    margin_right = 12
    grid_px = BOARD_SIZE * cell_size

    has_legend = bool(optimal_label or played_label)
    legend_h = 24 if has_legend else 0

    rack_clean = (rack or "").strip()
    rack_tile_size = round(cell_size * 1.28)
    rack_gap = 6
    rack_section_h = (rack_tile_size + 16) if rack_clean else 0

    unseen_lines: List[str] = []
    unseen_header = ""
    unseen_box_h = 0
    if unseen_tiles is not None:
        n_unseen = len(unseen_tiles)
        n_vowels = sum(1 for ch in unseen_tiles if ch in _VOWELS)
        n_blanks = unseen_tiles.count("?")
        n_cons = n_unseen - n_vowels - n_blanks
        bag_cnt = max(0, n_unseen - 7)
        opp_cnt = min(7, n_unseen)
        unseen_header = (
            f"Unseen ({n_unseen}: {bag_cnt} in bag, {opp_cnt} opp) — {n_vowels}V / {n_cons}C"
            + (f" / {n_blanks}?" if n_blanks else "")
        )
        per_line = 24
        unseen_lines = [
            " ".join(unseen_tiles[i : i + per_line])
            for i in range(0, len(unseen_tiles), per_line)
        ] or ["(none)"]
        unseen_box_h = 26 + len(unseen_lines) * 18 + 10

    bottom_pad = 12
    extra_h = (
        (10 if (has_legend or rack_clean or unseen_box_h) else 0)
        + legend_h
        + rack_section_h
        + (10 if (unseen_box_h and (rack_clean or has_legend)) else 0)
        + unseen_box_h
        + bottom_pad
    )
    total_w = margin_left + grid_px + margin_right
    total_h = margin_top + grid_px + extra_h

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" '
        f'width="{total_w}" height="{total_h}">',
        '<style>.s{font-family:SF Pro Display,Segoe UI,Helvetica Neue,Arial,sans-serif}.m{font-family:SF Mono,Menlo,Consolas,monospace}</style>',
        f'<rect x="0" y="0" width="{total_w}" height="{total_h}" fill="{_COLOR_BG}" />',
    ]

    # Render optional top scoreboard header with left/right score pills and centered spread pill.
    if score_header is not None:
        left_name, left_score, right_name, right_score = score_header
        card_y = 8
        card_h = 34
        pill_y = card_y + 6
        pill_h = 22
        pill_w = 44
        text_y = card_y + 21.5
        diff = left_score - right_score
        if diff > 0:
            diff_str = f"+{diff}"
            diff_bg = "#2E7D32"
        elif diff < 0:
            diff_str = str(diff)
            diff_bg = "#C0392B"
        else:
            diff_str = "Tied"
            diff_bg = "#7A7A8C"
        diff_w = 46
        left_pill_x = margin_left + 8
        left_name_x = left_pill_x + pill_w + 8
        center_x = margin_left + grid_px / 2.0
        right_pill_x = margin_left + grid_px - 8 - pill_w
        right_name_x = right_pill_x - 8
        left_font_sz = 11.5 if len(left_name) > 17 else 13.0
        right_font_sz = 11.5 if len(right_name) > 17 else 13.0
        lines.extend(
            [
                f'<rect x="{margin_left}" y="{card_y}" width="{grid_px}" height="{card_h}" '
                f'rx="6" fill="#F7F7FA" stroke="#E0E0E8" stroke-width="1" />',
                f'<rect x="{left_pill_x}" y="{pill_y}" width="{pill_w}" height="{pill_h}" '
                f'rx="5" fill="{_COLOR_TILE_BG}" />',
                f'<text x="{left_pill_x + pill_w / 2:.1f}" y="{text_y:.1f}" text-anchor="middle" '
                f'font-family="SF Pro Display, Segoe UI, Helvetica Neue, Arial, sans-serif" '
                f'font-size="13" font-weight="700" fill="#FFFFFF">{left_score}</text>',
                f'<text x="{left_name_x}" y="{text_y:.1f}" '
                f'font-family="SF Pro Display, Segoe UI, Helvetica Neue, Arial, sans-serif" '
                f'font-size="{left_font_sz:g}" font-weight="700" fill="#222233">'
                f'{escape(left_name)}</text>',
                f'<rect x="{center_x - diff_w / 2:.1f}" y="{pill_y}" width="{diff_w}" height="{pill_h}" '
                f'rx="5" fill="{diff_bg}" />',
                f'<text x="{center_x:.1f}" y="{text_y:.1f}" text-anchor="middle" '
                f'font-family="SF Pro Display, Segoe UI, Helvetica Neue, Arial, sans-serif" '
                f'font-size="12" font-weight="700" fill="#FFFFFF">{diff_str}</text>',
                f'<text x="{right_name_x}" y="{text_y:.1f}" text-anchor="end" '
                f'font-family="SF Pro Display, Segoe UI, Helvetica Neue, Arial, sans-serif" '
                f'font-size="{right_font_sz:g}" font-weight="600" fill="#444455">'
                f'{escape(right_name)}</text>',
                f'<rect x="{right_pill_x}" y="{pill_y}" width="{pill_w}" height="{pill_h}" '
                f'rx="5" fill="#5A5A6E" />',
                f'<text x="{right_pill_x + pill_w / 2:.1f}" y="{text_y:.1f}" text-anchor="middle" '
                f'font-family="SF Pro Display, Segoe UI, Helvetica Neue, Arial, sans-serif" '
                f'font-size="13" font-weight="700" fill="#FFFFFF">{right_score}</text>',
            ]
        )

    # Render column labels A-O across the top.
    coord_font = round(cell_size * 0.43, 1)
    for c in range(BOARD_SIZE):
        cx = margin_left + c * cell_size + cell_size / 2.0
        lines.append(
            f'<text x="{cx:.1f}" y="{margin_top - 7:.1f}" text-anchor="middle" '
            f'class="m" font-size="{coord_font}" fill="{_COLOR_COORD_TEXT}">{_COL_LABELS[c]}</text>'
        )

    # Render row labels 1-15 down the left.
    for r in range(BOARD_SIZE):
        cy = margin_top + r * cell_size + cell_size / 2.0 + coord_font * 0.35
        lines.append(
            f'<text x="{margin_left - 7:.1f}" y="{cy:.1f}" text-anchor="end" '
            f'class="m" font-size="{coord_font}" fill="{_COLOR_COORD_TEXT}">{r + 1}</text>'
        )

    # Render the 15x15 board using a white base, 61 bonus squares, and 28 grid lines for compact SVGs.
    lines.append(
        f'<rect x="{margin_left}" y="{margin_top}" width="{grid_px}" height="{grid_px}" '
        f'fill="{_COLOR_EMPTY}" />'
    )
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            fill = _square_fill(r, c)
            if fill == _COLOR_EMPTY:
                continue
            sx = margin_left + c * cell_size
            sy = margin_top + r * cell_size
            lines.append(
                f'<rect x="{sx}" y="{sy}" width="{cell_size}" height="{cell_size}" fill="{fill}" />'
            )
    for i in range(1, BOARD_SIZE):
        gx = margin_left + i * cell_size
        gy = margin_top + i * cell_size
        lines.append(
            f'<line x1="{gx}" y1="{margin_top}" x2="{gx}" y2="{margin_top + grid_px}" '
            f'stroke="{_COLOR_GRID_LINE}" stroke-width="1" />'
        )
        lines.append(
            f'<line x1="{margin_left}" y1="{gy}" x2="{margin_left + grid_px}" y2="{gy}" '
            f'stroke="{_COLOR_GRID_LINE}" stroke-width="1" />'
        )

    # Render outer board border.
    lines.append(
        f'<rect x="{margin_left}" y="{margin_top}" width="{grid_px}" height="{grid_px}" '
        f'fill="none" stroke="{_COLOR_BORDER}" stroke-width="1.5" />'
    )

    # Render optional centered heat-map dots (3-ply player-coded concentric or 1-ply charcoal).
    if heatmaps_by_ply is not None and len(heatmaps_by_ply) >= 2:
        h0 = heatmaps_by_ply[0]
        h1 = heatmaps_by_ply[1]
        h2 = heatmaps_by_ply[2] if len(heatmaps_by_ply) >= 3 else None
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if board.get(r, c) is not None:
                    continue
                v0 = float(h0[r][c]) if r < len(h0) and c < len(h0[r]) else 0.0
                v1 = float(h1[r][c]) if r < len(h1) and c < len(h1[r]) else 0.0
                v2 = (
                    float(h2[r][c])
                    if h2 is not None and r < len(h2) and c < len(h2[r])
                    else 0.0
                )
                c1 = v0
                c2 = max(v0, v1)
                c3 = max(v0, v1, v2)
                cx = margin_left + c * cell_size + cell_size / 2.0
                cy = margin_top + r * cell_size + cell_size / 2.0
                if h2 is not None and c3 >= _HEATMAP_THRESHOLD:
                    r3 = 5.5 + 7.5 * c3
                    lines.append(
                        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r3:.1f}" '
                        f'fill="{_COLOR_HEATMAP_OPP3}" fill-opacity="0.26" '
                        f'stroke="#FFFFFF" stroke-width="0.8" stroke-opacity="0.75" />'
                    )
                if c2 >= _HEATMAP_THRESHOLD:
                    r2 = 4.2 + 5.8 * c2
                    lines.append(
                        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r2:.1f}" '
                        f'fill="{_COLOR_HEATMAP_YOU2}" fill-opacity="0.52" '
                        f'stroke="#FFFFFF" stroke-width="0.7" stroke-opacity="0.80" />'
                    )
                if c1 >= _HEATMAP_THRESHOLD:
                    r1 = 2.8 + 4.2 * c1
                    lines.append(
                        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r1:.1f}" '
                        f'fill="{_COLOR_HEATMAP_OPP1}" fill-opacity="0.92" '
                        f'stroke="#FFFFFF" stroke-width="0.8" stroke-opacity="0.85" />'
                    )
    elif heatmap is not None:
        for r in range(min(BOARD_SIZE, len(heatmap))):
            row_vals = heatmap[r]
            for c in range(min(BOARD_SIZE, len(row_vals))):
                if board.get(r, c) is not None:
                    continue
                v = float(row_vals[c])
                if v < _HEATMAP_THRESHOLD:
                    continue
                cx = margin_left + c * cell_size + cell_size / 2.0
                cy = margin_top + r * cell_size + cell_size / 2.0
                rad = 4.2 + 6.8 * v
                alpha = 0.30 + 0.60 * v
                lines.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" '
                    f'fill="{_COLOR_HEATMAP_DOT}" fill-opacity="{alpha:.2f}" '
                    f'stroke="#FFFFFF" stroke-width="1.0" stroke-opacity="0.85" />'
                )

    # Render committed purple tiles and highlighted move tiles.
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
                    highlight_palette=highlight_palette,
                )
            )

    # Overlay the actual played move as a transparent red dotted outline with top-right letter badges.
    for (r, c), ch in sorted(overlay.items()):
        tx = margin_left + c * cell_size + inset
        ty = margin_top + r * cell_size + inset
        lines.extend(_render_played_overlay_svg(tx, ty, tile_px, ch))

    cursor_y = margin_top + grid_px + 10

    # Render optional 1-line legend comparing highlighted move and optional Played overlay / heatmap key.
    if has_legend:
        leg_y = cursor_y + 12
        if optimal_label:
            lines.append(
                f'<rect x="{margin_left + 8}" y="{leg_y - 10}" width="11" height="11" '
                f'rx="2" fill="{legend_swatch_color}" />'
            )
            lines.append(
                f'<text x="{margin_left + 24}" y="{leg_y}" '
                f'class="s" font-size="11.5" font-weight="600" fill="{_COLOR_COORD_TEXT}">'
                f'{escape(optimal_prefix)}: {escape(optimal_label)}</text>'
            )
        if played_label:
            mid_x = margin_left + grid_px * 0.51
            lines.append(
                f'<rect x="{mid_x:.1f}" y="{leg_y - 10}" width="11" height="11" rx="2" '
                f'fill="none" stroke="{_COLOR_PLAYED_RED}" stroke-width="1.4" stroke-dasharray="2.2,1.3" />'
            )
            lines.append(
                f'<rect x="{mid_x + 5.5:.1f}" y="{leg_y - 9.5}" width="5" height="5" '
                f'rx="1" fill="{_COLOR_PLAYED_RED}" />'
            )
            lines.append(
                f'<text x="{mid_x + 16:.1f}" y="{leg_y}" '
                f'class="s" font-size="11.5" font-weight="600" fill="{_COLOR_PLAYED_TEXT}">'
                f'Played: {escape(played_label)}</text>'
            )
        elif heatmaps_by_ply is not None and len(heatmaps_by_ply) >= 2:
            # Show a compact right-aligned 3-ply player-coded legend key.
            x0 = margin_left + grid_px - 155
            lines.extend(
                [
                    f'<circle cx="{x0}" cy="{leg_y - 4.5:.1f}" r="4.2" fill="{_COLOR_HEATMAP_OPP1}" fill-opacity="0.92" />',
                    f'<text x="{x0 + 7}" y="{leg_y}" class="s" font-size="10.5" font-weight="600" fill="#444455">Opp1</text>',
                    f'<circle cx="{x0 + 48}" cy="{leg_y - 4.5:.1f}" r="5.0" fill="{_COLOR_HEATMAP_YOU2}" fill-opacity="0.52" />',
                    f'<text x="{x0 + 56}" y="{leg_y}" class="s" font-size="10.5" font-weight="600" fill="#444455">You2</text>',
                ]
            )
            if len(heatmaps_by_ply) >= 3:
                lines.extend(
                    [
                        f'<circle cx="{x0 + 100}" cy="{leg_y - 4.5:.1f}" r="5.8" fill="{_COLOR_HEATMAP_OPP3}" fill-opacity="0.26" />',
                        f'<text x="{x0 + 109}" y="{leg_y}" class="s" font-size="10.5" font-weight="600" fill="#444455">Opp3</text>',
                    ]
                )
        elif heatmap is not None:
            # Show a compact right-aligned legend key for the charcoal opponent heat-map dots.
            hx = margin_left + grid_px - 104
            lines.append(
                f'<circle cx="{hx:.1f}" cy="{leg_y - 4.5:.1f}" r="5" '
                f'fill="{_COLOR_HEATMAP_DOT}" fill-opacity="0.75" stroke="#FFFFFF" stroke-width="0.9" />'
            )
            lines.append(
                f'<text x="{hx + 9:.1f}" y="{leg_y}" '
                f'class="s" font-size="11" font-weight="600" fill="#555566">'
                f'Opp Ply-1 Heat</text>'
            )
        cursor_y += legend_h

    # Render the optional rack row centered beneath the board/legend in Woogles purple.
    if rack_clean:
        n_tiles = len(rack_clean)
        rack_w = n_tiles * rack_tile_size + max(0, n_tiles - 1) * rack_gap
        start_x = margin_left + (grid_px - rack_w) / 2.0
        rack_y = cursor_y + 6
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
        cursor_y += rack_section_h

    # Render the optional unseen-tiles card underneath the rack.
    if unseen_box_h:
        box_y = cursor_y + (6 if (rack_clean or has_legend) else 0)
        lines.append(
            f'<rect x="{margin_left}" y="{box_y}" width="{grid_px}" height="{unseen_box_h}" '
            f'rx="6" fill="#F7F7FA" stroke="#E0E0E8" stroke-width="1" />'
        )
        lines.append(
            f'<text x="{margin_left + 12}" y="{box_y + 18}" '
            f'font-family="SF Pro Display, Segoe UI, Helvetica Neue, Arial, sans-serif" '
            f'font-size="11.5" font-weight="700" fill="#444455">{escape(unseen_header)}</text>'
        )
        for idx, uline in enumerate(unseen_lines):
            uy = box_y + 38 + idx * 18
            lines.append(
                f'<text x="{margin_left + 12}" y="{uy}" '
                f'font-family="SF Mono, Menlo, Consolas, monospace" '
                f'font-size="12.5" font-weight="600" fill="#222233">{escape(uline)}</text>'
            )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def replay_board_and_score_states(
    game: GcgGame,
) -> Tuple[
    Board,
    Set[Tuple[int, int]],
    Dict[int, Board],
    Dict[str, int],
    Dict[int, Dict[str, int]],
]:
    """Replay a GcgGame and return final board, last play coords, pre-turn boards, final scores, and pre-turn scores."""
    board = Board()
    pre_turn_boards: Dict[int, Board] = {}
    pre_turn_scores: Dict[int, Dict[str, int]] = {}
    scores: Dict[str, int] = {game.player1_nick: 0, game.player2_nick: 0}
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
            pre_turn_scores[turn_counter] = dict(scores)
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
        scores[ev.player] = ev.cumulative

    return board, last_play_coords, pre_turn_boards, dict(scores), pre_turn_scores


def replay_board_states(game: GcgGame) -> Tuple[Board, Set[Tuple[int, int]], Dict[int, Board]]:
    """Replay a GcgGame and return (final_board, last_play_coords, pre_turn_boards_by_ply)."""
    board, last_play_coords, pre_turn_boards, _final_scores, _pre_scores = (
        replay_board_and_score_states(game)
    )
    return board, last_play_coords, pre_turn_boards


def build_score_header(
    game: GcgGame,
    scores: Dict[str, int],
    *,
    left_player_nick: Optional[str] = None,
) -> Tuple[str, int, str, int]:
    """Build (left_name, left_score, right_name, right_score) with left_player_nick placed on the left."""
    if left_player_nick and left_player_nick == game.player2_nick:
        return (
            game.player2_name,
            scores.get(game.player2_nick, 0),
            game.player1_name,
            scores.get(game.player1_nick, 0),
        )
    return (
        game.player1_name,
        scores.get(game.player1_nick, 0),
        game.player2_name,
        scores.get(game.player2_nick, 0),
    )


def ensure_position_board_svg(
    pre_board: Board,
    rack: str,
    display_turn: int,
    boards_dir: Path,
    *,
    score_header: Optional[Tuple[str, int, str, int]] = None,
    relative_prefix: str = "./boards",
    overwrite: bool = False,
) -> str:
    """Create a spoiler-free per-turn position SVG (no optimal or played move) and return its relative path."""
    boards_dir.mkdir(parents=True, exist_ok=True)
    filename = f"turn-{display_turn:02d}-position.svg"
    svg_path = boards_dir / filename
    if overwrite or not svg_path.exists():
        unseen = compute_unseen_tiles(pre_board, rack)
        svg_path.write_text(
            render_board_svg(
                pre_board,
                rack=rack,
                unseen_tiles=unseen,
                score_header=score_header,
            ),
            encoding="utf-8",
        )
    return f"{relative_prefix}/{filename}"


def ensure_turn_board_svg(
    pre_board: Board,
    rack: str,
    optimal_move: str,
    optimal_score: int,
    played_move: str,
    played_score: int,
    display_turn: int,
    boards_dir: Path,
    *,
    score_header: Optional[Tuple[str, int, str, int]] = None,
    highlight_severity: Optional[str] = None,
    label_prefix: str = "Optimal",
    heatmap: Optional[Sequence[Sequence[float]]] = None,
    heatmaps_by_ply: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    show_played_overlay: bool = True,
    filename_prefix: str = "",
    relative_prefix: str = "./boards",
    overwrite: bool = False,
) -> str:
    """Create a per-turn move SVG if needed and return its relative Markdown path."""
    boards_dir.mkdir(parents=True, exist_ok=True)
    slug = move_slug(optimal_move)
    prefix_part = f"{filename_prefix}-" if filename_prefix else ""
    filename = f"turn-{display_turn:02d}-{prefix_part}{slug}.svg"
    svg_path = boards_dir / filename
    if overwrite or not svg_path.exists():
        opt_board, opt_coords = apply_move_to_board(pre_board, optimal_move)
        same_move = move_slug(optimal_move) == move_slug(played_move)
        if same_move or not show_played_overlay:
            played_overlay: Optional[Dict[Tuple[int, int], str]] = None
            played_label: Optional[str] = None
        else:
            play_board, play_coords = apply_move_to_board(pre_board, played_move)
            played_overlay = {
                pos: ch
                for pos in play_coords
                if (ch := play_board.get(pos[0], pos[1])) is not None
            }
            played_label = format_move_legend_label(
                pre_board, rack, played_move, played_score
            )
        unseen = compute_unseen_tiles(pre_board, rack)
        svg_path.write_text(
            render_board_svg(
                opt_board,
                highlight_coords=opt_coords,
                highlight_severity=highlight_severity,
                played_overlay=played_overlay,
                optimal_label=format_move_legend_label(
                    pre_board, rack, optimal_move, optimal_score
                ),
                optimal_prefix=label_prefix,
                played_label=played_label,
                heatmap=heatmap,
                heatmaps_by_ply=heatmaps_by_ply,
                rack=rack,
                unseen_tiles=unseen,
                score_header=score_header,
            ),
            encoding="utf-8",
        )
    return f"{relative_prefix}/{filename}"


def generate_game_board_svgs(
    game: GcgGame,
    analysis: GameAnalysis,
    boards_dir: Path,
    *,
    display_turns: Optional[Dict[int, int]] = None,
    include_severities: Optional[Sequence[str]] = ("MEDIUM", "LARGE"),
    relative_prefix: str = "./boards",
    overwrite: bool = False,
) -> Tuple[str, Dict[int, str]]:
    """Generate final and per-turn board SVGs, reusing identical move SVGs across engines."""
    boards_dir.mkdir(parents=True, exist_ok=True)
    final_board, _last_play_coords, pre_turn_boards, final_scores, pre_turn_scores = (
        replay_board_and_score_states(game)
    )

    focus_nick = analysis.turns[0].player if analysis.turns else game.player1_nick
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

    severity_set = (
        {s.upper() for s in include_severities} if include_severities is not None else None
    )
    turn_svg_rel: Dict[int, str] = {}
    for t in analysis.turns:
        if severity_set is not None and (
            t.was_optimal or t.mistake_size.upper() not in severity_set
        ):
            continue
        pre_board = pre_turn_boards.get(t.turn_number)
        if pre_board is None:
            continue
        disp_turn = (display_turns or {}).get(t.turn_number, t.turn_number)
        turn_scores = pre_turn_scores.get(t.turn_number, {})
        turn_svg_rel[t.turn_number] = ensure_turn_board_svg(
            pre_board,
            t.rack,
            t.optimal_move,
            t.optimal_score,
            t.played_move,
            t.played_score,
            disp_turn,
            boards_dir,
            score_header=build_score_header(
                game, turn_scores, left_player_nick=t.player
            ),
            relative_prefix=relative_prefix,
            overwrite=overwrite,
        )

    return final_rel, turn_svg_rel
