"""Unit tests for Gemini JSON parsing, scoresheet-to-turn conversion, and pipeline fallbacks."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scrabble_analysis.extract import (
    normalize_nick,
    parse_board_grid,
    parse_game_sheet_json,
    parse_scorecard_json,
    resolve_known_opponent,
    sheet_to_observed_turns,
)
from scrabble_analysis.gcg import EventKind, parse_gcg, replay_game
from scrabble_analysis.pipeline import (
    _infer_lexicon,
    _reconstruct_with_fallbacks,
    reconstruct_from_json,
)


class TestExtractAndPipeline(unittest.TestCase):
    """Verify scoresheet JSON parsing, turn interleaving, and reconstruction fallbacks."""

    def test_parse_scorecard_json(self) -> None:
        """Verify tournament scorecard metadata and round lookup."""
        data = {
            "event": "Lake George NY: Main Event",
            "player_name": "Michael Thelen",
            "lexicon": "CSW",
            "rounds": [
                {
                    "round_number": 1,
                    "went_first": True,
                    "opponent_name": "Will Anderson",
                    "player_score": 450,
                    "opponent_score": 535,
                }
            ],
        }
        sc = parse_scorecard_json(data)
        self.assertEqual(sc.lexicon, "CSW")
        r1 = sc.round_by_number(1)
        self.assertIsNotNone(r1)
        assert r1 is not None
        self.assertEqual(r1.opponent_name, "Will Anderson")
        self.assertEqual(r1.player_score, 450)

    def test_staggered_second_player_interleaving_and_special_events(self) -> None:
        """Verify staggered Row 1 ordering, exchanges, challenges, and phony withdrawals."""
        raw = {
            "went_first": False,
            "player_name": "MT",
            "opponent_name": "Bradley Whitmarsh",
            "round_number": 3,
            "rows": [
                {
                    "row_number": 1,
                    "player_move": None,
                    "opponent_move": {
                        "action": "play",
                        "word": "FINAL",
                        "score": 24,
                        "cumulative": 24,
                    },
                },
                {
                    "row_number": 2,
                    "player_move": {
                        "action": "play",
                        "rack": "BEEEIGS",
                        "word": "BESIEGE",
                        "score": 74,
                        "cumulative": 74,
                    },
                    "opponent_move": {
                        "action": "play",
                        "word": "CORONIAL",
                        "score": 64,
                        "challenge_bonus": 5,
                        "cumulative": 93,
                    },
                },
                {
                    "row_number": 3,
                    "player_move": {
                        "action": "exchange",
                        "rack": "LIEU·OOS",
                        "exchanged": "LIUOO",
                        "score": 0,
                        "cumulative": 74,
                    },
                    "opponent_move": {
                        "action": "play",
                        "word": "YAWED",
                        "score": 53,
                        "cumulative": 146,
                    },
                },
                {
                    "row_number": 4,
                    "player_move": {
                        "action": "play",
                        "rack": "JIRO·LUS",
                        "word": "JOUR",
                        "score": 56,
                        "cumulative": 74,
                        "is_phony_withdrawn": True,
                    },
                    "opponent_move": None,
                },
            ],
            "unplayed_tiles": "ILS",
            "unplayed_bonus_to": "opponent",
            "unplayed_bonus_score": 6,
            "board_grid_status": "empty",
            "board_grid": [],
        }
        sheet = parse_game_sheet_json(raw)
        p1_nick, _, p2_nick, _, turns, board, complete = sheet_to_observed_turns(
            sheet,
            player_name_override="Mike Thelen",
        )
        self.assertEqual(p1_nick, "BradleyWhitmarsh")
        self.assertEqual(p2_nick, "MikeThelen")
        self.assertIsNone(board)
        self.assertFalse(complete)

        # Expected event sequence: FINAL, BESIEGE, CORONIAL, +5 challenge, exchange, YAWED, JOUR, phony, unplayed.
        kinds = [(t.player, t.kind, t.score) for t in turns]
        self.assertEqual(
            kinds,
            [
                ("BradleyWhitmarsh", EventKind.PLAY, 24),
                ("MikeThelen", EventKind.PLAY, 74),
                ("BradleyWhitmarsh", EventKind.PLAY, 64),
                ("BradleyWhitmarsh", EventKind.CHALLENGE_BONUS, 5),
                ("MikeThelen", EventKind.EXCHANGE, 0),
                ("BradleyWhitmarsh", EventKind.PLAY, 53),
                ("MikeThelen", EventKind.PLAY, 56),
                ("MikeThelen", EventKind.PHONY_WITHDRAWAL, -56),
                ("BradleyWhitmarsh", EventKind.END_RACK_BONUS, 6),
            ],
        )

    def test_reconstruct_falls_back_when_board_grid_has_ocr_typo(self) -> None:
        """Verify pipeline falls back to moves-only when a transcribed board grid has an error."""
        # Build a corrupted complete board grid that contradicts FEG at 8G.
        bad_grid = ["." * 15 for _ in range(15)]
        bad_grid[7] = "......ZZZ......"

        raw = {
            "went_first": True,
            "player_name": "Mike Thelen",
            "opponent_name": "Will Anderson",
            "lexicon": "CSW",
            "rows": [
                {
                    "row_number": 1,
                    "player_move": {
                        "action": "play",
                        "rack": "EEFGIPT",
                        "word": "FEG",
                        "score": 14,
                        "cumulative": 14,
                    },
                    "opponent_move": {
                        "action": "play",
                        "word": "AIOLI",
                        "score": 13,
                        "cumulative": 13,
                    },
                }
            ],
            "board_grid_status": "complete",
            "board_grid": bad_grid,
        }
        sheet = parse_game_sheet_json(raw)
        recon, mode, warnings = _reconstruct_with_fallbacks(sheet)
        self.assertTrue(recon.success)
        self.assertEqual(mode, "moves_only")
        self.assertTrue(any("Fell back" in w for w in warnings))

    def test_parse_board_grid_and_helpers(self) -> None:
        """Verify board grid parsing, nick normalization, and lexicon inference."""
        self.assertEqual(normalize_nick("Mike Thelen"), "MikeThelen")
        grid = ["." * 15 for _ in range(15)]
        grid[7] = "......FEG......"
        board, complete = parse_board_grid(tuple(grid), "complete")
        self.assertIsNotNone(board)
        self.assertTrue(complete)
        assert board is not None
        self.assertEqual(board.get(7, 6), "F")

        sheet = parse_game_sheet_json(
            {
                "went_first": True,
                "player_name": "A",
                "opponent_name": "B",
                "lexicon": "",
                "rows": [],
                "board_grid_status": "empty",
            }
        )
        sc = parse_scorecard_json(
            {"event": "E", "player_name": "A", "lexicon": "CSW", "rounds": []}
        )
        self.assertEqual(_infer_lexicon(sheet, sc, "NWL23"), "CSW24")
        self.assertEqual(_infer_lexicon(sheet, None, "NWL23"), "NWL23")

    def test_infer_challenge_bonus_mathematically_from_cumulative(self) -> None:
        """Verify +5 challenge bonus is inferred when cumulative is 5 higher than expected."""
        raw = {
            "went_first": True,
            "player_name": "",
            "opponent_name": "Will Anderson",
            "lexicon": "CSW24",
            "rows": [
                {
                    "row_number": 1,
                    "player_move": {
                        "action": "play",
                        "rack": "EEFGIPT",
                        "word": "FEG",
                        "score": 14,
                        "cumulative": 14,
                    },
                    "opponent_move": {
                        "action": "play",
                        "word": "AIOLI",
                        "score": 13,
                        "cumulative": 13,
                    },
                },
                {
                    "row_number": 2,
                    "player_move": {
                        "action": "play",
                        "rack": "EIPTDMH",
                        "word": "PHT",
                        "score": 26,
                        "cumulative": 40,
                    },
                    "opponent_move": {
                        "action": "play",
                        "word": "EYElIAD",
                        "score": 87,
                        "challenge_bonus": 0,
                        "cumulative": 105,
                    },
                },
            ],
            "board_grid_status": "empty",
        }
        sheet = parse_game_sheet_json(raw)
        p1_nick, _, _, _, turns, _, _ = sheet_to_observed_turns(
            sheet,
            player_name_override="Mike Thelen",
        )
        self.assertEqual(p1_nick, "MikeThelen")
        self.assertEqual(
            [(t.player, t.kind, t.score, t.cumulative) for t in turns],
            [
                ("MikeThelen", EventKind.PLAY, 14, 14),
                ("WillAnderson", EventKind.PLAY, 13, 13),
                ("MikeThelen", EventKind.PLAY, 26, 40),
                ("WillAnderson", EventKind.PLAY, 87, 100),
                ("WillAnderson", EventKind.CHALLENGE_BONUS, 5, 105),
            ],
        )

    def test_reconstruct_from_json_with_sibling_scorecard(self) -> None:
        """Verify reconstruct_from_json auto-discovers a sibling scorecard and writes valid .gcg."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            scorecard_path = tmp / "page_001_scorecard.json"
            scorecard_path.write_text(
                json.dumps(
                    {
                        "event": "Lake George",
                        "player_name": "Mike Thelen",
                        "lexicon": "CSW24",
                        "rounds": [
                            {
                                "round_number": 1,
                                "went_first": True,
                                "opponent_name": "Will Anderson",
                                "player_score": 14,
                                "opponent_score": 13,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            sheet_path = tmp / "page_002.json"
            sheet_path.write_text(
                json.dumps(
                    {
                        "went_first": True,
                        "player_name": "",
                        "opponent_name": "Will Anderson",
                        "round_number": 1,
                        "rows": [
                            {
                                "row_number": 1,
                                "player_move": {
                                    "action": "play",
                                    "rack": "EEFGIPT",
                                    "word": "FEG",
                                    "score": 14,
                                    "cumulative": 14,
                                },
                                "opponent_move": {
                                    "action": "play",
                                    "word": "AIOLI",
                                    "score": 13,
                                    "cumulative": 13,
                                },
                            }
                        ],
                        "board_grid_status": "empty",
                    }
                ),
                encoding="utf-8",
            )
            out_gcg = tmp / "round_01.gcg"
            page = reconstruct_from_json(sheet_path, out_gcg)
            self.assertEqual(page.gcg_path, out_gcg)
            self.assertTrue(out_gcg.exists())
            replayed = replay_game(parse_gcg(out_gcg.read_text(encoding="utf-8")))
            self.assertEqual(replayed.scores, {"MikeThelen": 14, "WillAnderson": 13})

    def test_resolve_known_opponent_disambiguates_sloppy_handwriting(self) -> None:
        """Verify fuzzy opponent matching resolves minor OCR typos like Matt Camik."""
        known = {"Matt Canik", "Will Anderson", "Lauren Fitch"}
        self.assertEqual(resolve_known_opponent("Matt Camik", known), "Matt Canik")
        self.assertEqual(resolve_known_opponent("Completely New Person", known), "Completely New Person")


if __name__ == "__main__":
    unittest.main()
