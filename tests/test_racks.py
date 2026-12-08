"""Unit tests for turn-to-turn rack continuity validation and ambiguity disambiguation."""

from __future__ import annotations

import unittest

from scrabble_analysis.gcg import parse_gcg
from scrabble_analysis.racks import check_rack_continuity, reconcile_game_racks


class TestRackContinuity(unittest.TestCase):
    """Verify rack-continuity checks and single-letter OCR disambiguation."""

    def test_reconcile_fixes_unplayed_v_to_u_from_next_rack(self) -> None:
        """Verify an ambiguous unplayed V in Turn 1 is disambiguated to U by Turn 3's rack."""
        gcg = """#lexicon WOW24
#player1 MikeThelen Mike Thelen
#player2 Opponent Opponent Name
>MikeThelen: DINOOQV 8G QI +22 22
>Opponent: AA 7G AA +17 17
>MikeThelen: DHINOOU 9G HI +31 53
"""
        game = parse_gcg(gcg)
        warnings_before = check_rack_continuity(game, player="MikeThelen")
        self.assertEqual(len(warnings_before), 1)
        self.assertIn("'V'", warnings_before[0])

        repairs = reconcile_game_racks(game, player="MikeThelen")
        self.assertEqual(len(repairs), 1)
        self.assertEqual(game.events[0].rack, "DINOOQU")
        self.assertEqual(check_rack_continuity(game, player="MikeThelen"), [])

    def test_phony_withdrawal_requires_identical_following_rack(self) -> None:
        """Verify a challenged-off phony enforces identical rack on the next turn."""
        gcg = """#lexicon CSW24
#player1 MikeThelen Mike Thelen
#player2 Opponent Opponent Name
>MikeThelen: AAEGOPV 8G PAGE +14 14
>MikeThelen: AAEGOPV -- -14 0
>Opponent: CAT 8G CAT +10 10
>MikeThelen: AAEGOPU 9G GO +14 14
"""
        game = parse_gcg(gcg)
        warnings_before = check_rack_continuity(game, player="MikeThelen")
        self.assertEqual(len(warnings_before), 1)
        repairs = reconcile_game_racks(game, player="MikeThelen")
        self.assertGreaterEqual(len(repairs), 1)
        self.assertEqual(game.events[1].rack, "AAEGOPU")
        self.assertEqual(check_rack_continuity(game, player="MikeThelen"), [])

    def test_exchange_preserves_kept_tiles(self) -> None:
        """Verify kept tiles from an exchange must appear in the following rack."""
        gcg = """#lexicon CSW24
#player1 MikeThelen Mike Thelen
#player2 Opponent Opponent Name
>MikeThelen: AEILOUV -AEIO +0 0
>Opponent: CAT 8G CAT +10 10
>MikeThelen: DGLRTUU 9G DUG +23 23
"""
        game = parse_gcg(gcg)
        # Kept tiles from AEILOUV -AEIO are LUV; next rack has L, U, U (no V).
        warnings_before = check_rack_continuity(game, player="MikeThelen")
        self.assertEqual(len(warnings_before), 1)
        repairs = reconcile_game_racks(game, player="MikeThelen")
        self.assertEqual(len(repairs), 1)
        self.assertEqual(game.events[0].rack, "AEILOUU")
        self.assertEqual(check_rack_continuity(game, player="MikeThelen"), [])


if __name__ == "__main__":
    unittest.main()
