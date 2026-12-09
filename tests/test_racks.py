"""Unit tests for turn-to-turn rack continuity validation and ambiguity disambiguation."""

from __future__ import annotations

import unittest

from scrabble_analysis.extract import parse_game_sheet_json
from scrabble_analysis.gcg import EventKind, parse_gcg
from scrabble_analysis.racks import (
    check_rack_continuity,
    reconcile_game_racks,
    repair_sheet_ocr_with_lexicon,
)
from scrabble_analysis.solver import ObservedTurn, reconstruct_game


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

    def test_two_line_rack_drawn_merge_and_ocr_self_correction(self) -> None:
        """Verify rack+rack_drawn merging and deterministic Turn-1 lexicon/rack OCR fixes."""
        lex = frozenset({"ETUI", "UNION", "ZED", "AEROBIC"})

        # Two-line rack_drawn merge + 0->O normalization.
        sheet_two = parse_game_sheet_json(
            {
                "went_first": True,
                "player_name": "Mike",
                "opponent_name": "Opp",
                "rows": [
                    {
                        "row_number": 1,
                        "player_move": {
                            "action": "play",
                            "rack": "E0RT",
                            "rack_drawn": "IGS",
                            "word": "GRIMIEST",
                            "score": 65,
                            "cumulative": 65,
                        },
                        "opponent_move": None,
                    }
                ],
                "board_grid_status": "empty",
            }
        )
        self.assertEqual(sheet_two.rows[0].player_move.rack, "EORTIGS")

        # Turn-1 word confusion (ETVI -> ETUI), rack confusion (ELONNNU -> EIONNNU),
        # dropped rack letter (CDEEVR + ZED -> CDEEVRZ), and unmarked blank (AEROBIC -> aEROBIC).
        cases = [
            ("EIINOTU", "ETVI", "EIINOTU", "ETUI"),
            ("ELONNNU", "UNION", "EINNNOU", "UNION"),
            ("CDEEVR", "ZED", "CDEERVZ", "ZED"),
            ("?BCEROI", "AEROBIC", "?BCEROI", "aEROBIC"),
        ]
        for in_rack, in_word, exp_rack, exp_word in cases:
            sheet = parse_game_sheet_json(
                {
                    "went_first": True,
                    "player_name": "Mike",
                    "opponent_name": "Opp",
                    "rows": [
                        {
                            "row_number": 1,
                            "player_move": {
                                "action": "play",
                                "rack": in_rack,
                                "word": in_word,
                                "score": 10,
                                "cumulative": 10,
                            },
                            "opponent_move": None,
                        }
                    ],
                    "board_grid_status": "empty",
                }
            )
            repaired, notes = repair_sheet_ocr_with_lexicon(sheet, lexicon=lex)
            self.assertTrue(notes)
            self.assertEqual(repaired.rows[0].player_move.rack, exp_rack)
            self.assertEqual(repaired.rows[0].player_move.word, exp_word)

    def test_solver_leave_carryover_completes_drawn_only_rack(self) -> None:
        """Verify solver merges prior unplayed leave into a partial drawn-only rack."""
        turns = [
            ObservedTurn(
                player="Mike",
                kind=EventKind.PLAY,
                rack="AEINRST",
                word="RAIN",
                score=8,
                cumulative=8,
            ),
            ObservedTurn(
                player="Opp",
                kind=EventKind.PLAY,
                rack="CAT",
                word="CAT",
                score=10,
                cumulative=10,
            ),
            # Leave from AEINRST - RAIN is EST; only newly drawn 'D' was transcribed here.
            ObservedTurn(
                player="Mike",
                kind=EventKind.PLAY,
                rack="D",
                word="STED",
                score=10,
                cumulative=18,
            ),
        ]
        res = reconstruct_game("Mike", "Mike", "Opp", "Opp", turns, lexicon_name="CSW24")
        self.assertTrue(res.success)
        # Reconstructed Turn 3 rack must include the carried-over leave EST plus D.
        self.assertEqual(res.games[0].events[2].rack, "DEST")


if __name__ == "__main__":
    unittest.main()
