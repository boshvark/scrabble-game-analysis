"""Unit tests for the Scrabble board, coordinate utilities, and scoring engine."""

from __future__ import annotations

import unittest

from scrabble_analysis.board import (
    LETTER_DISTRIBUTION,
    Board,
    Direction,
    Placement,
    format_coord,
    parse_coord,
    rack_value,
    sort_rack,
)


class TestBoardAndScoring(unittest.TestCase):
    """Verify coordinate parsing, tile distribution, and exact Scrabble scoring rules."""

    def test_letter_distribution_totals_100(self) -> None:
        """Verify that standard English Scrabble distribution sums to 100 tiles."""
        self.assertEqual(sum(LETTER_DISTRIBUTION.values()), 100)

    def test_parse_and_format_coords(self) -> None:
        """Verify round-trip conversion of across and down .gcg coordinates."""
        cases = [
            ("8G", (7, 6, Direction.ACROSS)),
            ("10H", (9, 7, Direction.ACROSS)),
            ("A8", (7, 0, Direction.DOWN)),
            ("O4", (3, 14, Direction.DOWN)),
            ("1A", (0, 0, Direction.ACROSS)),
            ("A1", (0, 0, Direction.DOWN)),
        ]
        for coord, expected in cases:
            parsed = parse_coord(coord)
            self.assertEqual(parsed, expected)
            self.assertEqual(format_coord(*parsed), coord)

    def test_opening_play_requires_center_and_doubles(self) -> None:
        """Verify opening play must cover 8H and receives the center double-word bonus."""
        board = Board()
        with self.assertRaises(ValueError):
            board.evaluate_placement(Placement(0, 0, Direction.ACROSS, "CAT"))

        res = board.apply_placement(Placement(7, 6, Direction.ACROSS, "FEG"))
        # F(4) + E(1) + G(2) = 7, doubled by center square 8H -> 14.
        self.assertEqual(res.score, 14)
        self.assertEqual(res.main_word, "FEG")
        self.assertEqual(res.rack_tiles_used, "FEG")

    def test_cross_word_blank_and_bingo_scoring(self) -> None:
        """Verify cross-word scoring, zero-point blanks, and 50-point bingo bonuses."""
        board = Board()
        board.apply_placement(Placement(7, 6, Direction.ACROSS, "FEG"))
        board.apply_placement(Placement(6, 2, Direction.ACROSS, "AIOLI"))
        board.apply_placement(Placement(7, 0, Direction.ACROSS, "PHT"))

        # Play EYElIAD at 6A (blank L at 6D) forming EAT, LI, IO, AL, and DIF.
        res = board.apply_placement(Placement(5, 0, Direction.ACROSS, "EYElIAD"))
        self.assertEqual(res.score, 87)
        self.assertEqual(res.main_word, "EYELIAD")
        self.assertEqual(res.rack_tiles_used, "EYE?IAD")
        self.assertEqual(sorted(res.cross_words), ["AL", "DIF", "EAT", "IO", "LI"])

    def test_playthrough_and_undo(self) -> None:
        """Verify play-through dots keep existing tiles and undo restores empty squares."""
        board = Board()
        board.apply_placement(Placement(7, 6, Direction.ACROSS, "FEG"))
        res = board.apply_placement(Placement(7, 6, Direction.DOWN, ".A"))
        self.assertEqual(res.main_word, "FA")
        # F(4) is already on 8G; A(1) is placed on 9G (DL -> 2); total = 6.
        self.assertEqual(res.score, 6)
        self.assertEqual(board.get(8, 6), "A")

        board.undo_placement(res)
        self.assertIsNone(board.get(8, 6))
        self.assertEqual(board.get(7, 6), "F")

    def test_rack_value(self) -> None:
        """Verify rack point totals including blanks."""
        self.assertEqual(rack_value("RRT"), 3)
        self.assertEqual(rack_value("Q?Z"), 20)

    def test_sort_rack_puts_blanks_first(self) -> None:
        """Verify sort_rack places '?' blanks before A-Z letters."""
        self.assertEqual(sort_rack("EYE?IAD"), "?ADEEIY")
        self.assertEqual(sort_rack("Z?A?B"), "??ABZ")


if __name__ == "__main__":
    unittest.main()
