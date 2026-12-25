"""Unit tests for Macondo per-ply simulation detail parsing and board hotspot analysis."""

from __future__ import annotations

import unittest

from scrabble_analysis.board import Board, Direction, Placement
from scrabble_analysis.sim_details import (
    analyze_move_hotspots,
    format_sim_comparison_table,
    parse_macondo_sim_details_output,
    summarize_unseen_pool,
)

SAMPLE_SIM_OUTPUT = """
     Move                Leave  Score Equity
  1: 10N KA              AAEIR     32  28.83
  2:  F9 AKE(B)IA        AR        24  27.38

Play                Leave         Score    Win%            Equity          Iters
 F9 AKE(B)IA        AR            24       78.07±0.11      25.03±0.25      94158
10N KA              AAEIR         32       75.53±0.10      20.08±0.23      94158
Iterations: 94158 (intervals are 99% confidence)

**Ply 1 (Opponent)**
Play                Leave             Win%    Mean   Stdev Bingo %   Iters
---------------------------------------------------------------------------
 F9 AKE(B)IA        AR               78.07  41.905  20.342  16.117   94158
10N KA              AAEIR            75.53  39.653  20.063  15.266   94158

**Ply 2 (You)**
Play                Leave             Win%    Mean   Stdev Bingo %   Iters
---------------------------------------------------------------------------
 F9 AKE(B)IA        AR               78.07  42.743  23.391  23.659   94158
10N KA              AAEIR            75.53  27.967  19.876  17.142   94158
"""


class SimDetailsTests(unittest.TestCase):
    """Tests for per-ply sim parsing, hotspot detection, and breakdown formatting."""

    def test_parse_macondo_sim_details_and_format_bullet(self) -> None:
        """Verify static leave values and Ply 1 / Ply 2 stats parse and format cleanly."""
        stats = parse_macondo_sim_details_output(SAMPLE_SIM_OUTPUT)
        self.assertIn("10N KA", stats)
        self.assertIn("F9 AKEBIA", stats)
        ka = stats["10N KA"]
        ak = stats["F9 AKEBIA"]
        self.assertAlmostEqual(ka.leave_value or 0.0, -3.17, places=2)
        self.assertAlmostEqual(ak.leave_value or 0.0, 3.38, places=2)
        self.assertAlmostEqual(ka.opp_mean_score or 0.0, 39.653, places=3)
        self.assertAlmostEqual(ak.your_bingo_pct or 0.0, 23.659, places=3)

        table = format_sim_comparison_table(
            "10N KA", [("Optimal", "F9 AKE(B)IA")], stats
        )
        self.assertIsNotNone(table)
        assert table is not None
        self.assertIn("| 2-Ply Sim Metric | Played: `10N KA` (`AAEIR`) | Optimal: `F9 AKE(B)IA` (`AR`) | Diff (Played vs. Opt) |", table)
        self.assertIn("| **Immediate Score** | 32 | 24 | +8 |", table)
        self.assertIn("| **Static Leave Value** | -3.2 | +3.4 | -6.5 |", table)
        self.assertIn("| **Opp Next Turn (Bingo %)** | 39.7 (15.3%) | 41.9 (16.1%) | +2.3 pts (-0.9% bingo) |", table)
        self.assertIn("| **Your Next Turn (Bingo %)** | 28.0 (17.1%) | 42.7 (23.7%) | -14.8 pts (-6.5% bingo) |", table)

    def test_analyze_move_hotspots_detects_vowel_next_to_3w(self) -> None:
        """Verify placing a vowel adjacent to an open 3W square is flagged as a hotspot."""
        board = Board()
        board.apply_placement(Placement(7, 7, Direction.ACROSS, "CAT"))
        # Placing 'A' at O9 (row 8, col 14) sits directly below empty 3W square O8 (row 7, col 14).
        hotspots = analyze_move_hotspots(board, "O9 A")
        self.assertTrue(any("O8 (vowel next to 3W)" in h for h in hotspots))

    def test_summarize_unseen_pool_reports_balance_and_power_tiles(self) -> None:
        """Verify unseen pool summary includes V/C/? balance and remaining power tiles."""
        board = Board()
        summary = summarize_unseen_pool(board, "AEIRST?")
        self.assertIn("93 unseen (86 bag, 7 opp):", summary)
        self.assertIn("Power tiles:", summary)


if __name__ == "__main__":
    unittest.main()
