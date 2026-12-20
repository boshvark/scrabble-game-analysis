"""Unit tests for Macondo JSON parsing, clock-time parsing, and coaching report rendering."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scrabble_analysis.analyze import (
    extract_clock_map_from_sheet_json,
    format_clock_mmss,
    parse_macondo_json,
)
from scrabble_analysis.board import Board, Direction, Placement
from scrabble_analysis.coach import (
    CoachingNarrative,
    _repair_mangled_playthrough_words,
    annotate_gcg_with_analysis,
    format_move_with_playthrough,
    generate_coaching_report,
    render_deterministic_summary,
)
from scrabble_analysis.extract import parse_clock_seconds
from scrabble_analysis.gcg import parse_gcg, replay_game, write_gcg

SAMPLE_MACONDO_JSON = {
    "turns": [
        {
            "turnNumber": 1,
            "playerName": "MikeThelen",
            "rack": "EEFGIPT",
            "tilesInBag": 86,
            "playedMove": "8G FEG",
            "playedScore": 14,
            "optimalMove": "8G GIFTEE",
            "optimalScore": 22,
            "winProbLoss": 0.011,
            "mistakeSize": "SMALL",
            "topSimPlays": [
                {
                    "moveDescription": "8G GIFTEE",
                    "score": 22,
                    "leave": "P",
                    "winProb": 0.502,
                    "equity": -20.77,
                    "iterations": 5000,
                },
                {
                    "moveDescription": "8G FEG",
                    "score": 14,
                    "leave": "EIPT",
                    "winProb": 0.491,
                    "equity": -23.13,
                    "isPlayedMove": True,
                    "iterations": 5000,
                },
            ],
        },
        {
            "turnNumber": 22,
            "playerName": "MikeThelen",
            "rack": "IKLQRRS",
            "phase": "PHASE_PREENDGAME",
            "tilesInBag": 1,
            "playedMove": "10C QI",
            "playedScore": 27,
            "optimalMove": "K8 R.SK",
            "optimalScore": 22,
            "spreadLoss": 5,
            "mistakeSize": "SMALL",
            "topPegPlays": [
                {
                    "moveDescription": "K8 R.SK",
                    "score": 22,
                    "leave": "ILQR",
                    "avgSpread": -61.625,
                },
                {
                    "moveDescription": "10C QI",
                    "score": 27,
                    "leave": "KLRRS",
                    "avgSpread": -66.25,
                    "isPlayedMove": True,
                },
            ],
        },
        {
            "turnNumber": 24,
            "playerName": "MikeThelen",
            "rack": "KLRRST",
            "phase": "PHASE_ENDGAME",
            "tilesInBag": 0,
            "playedMove": "E10 S.LK",
            "playedScore": 20,
            "optimalMove": "E4 SK..",
            "optimalScore": 24,
            "spreadLoss": 2,
            "mistakeSize": "SMALL",
            "principalVariation": {
                "moves": [
                    {"moveDescription": "E4 SK..", "score": 24},
                    {"moveDescription": "12L EATH", "score": 44},
                ],
                "finalSpread": -28,
            },
        },
    ],
    "playerSummaries": [
        {
            "playerName": "MikeThelen",
            "turnsPlayed": 3,
            "optimalMoves": 0,
            "avgWinProbLoss": 0.011,
            "smallMistakes": 3,
            "mediumMistakes": 0,
            "largeMistakes": 0,
            "mistakeIndex": 0.6,
            "estimatedElo": 1750,
            "availableBingos": 0,
        }
    ],
    "analyzerVersion": "v0.13.1",
}


class TestAnalyzeAndCoach(unittest.TestCase):
    """Verify clock parsing, Macondo JSON parsing, and Markdown report generation."""

    def test_parse_clock_seconds(self) -> None:
        """Verify handwritten Scrabble clock notations parse into exact seconds."""
        self.assertEqual(parse_clock_seconds("24.-"), 1440)
        self.assertEqual(parse_clock_seconds("18-"), 1080)
        self.assertEqual(parse_clock_seconds("2.55"), 175)
        self.assertEqual(parse_clock_seconds("1:03"), 63)
        self.assertEqual(parse_clock_seconds("0.10"), 10)
        self.assertEqual(parse_clock_seconds("-0:30"), -30)
        self.assertIsNone(parse_clock_seconds(None))
        self.assertIsNone(parse_clock_seconds(""))
        self.assertEqual(format_clock_mmss(175), "2:55")
        self.assertEqual(format_clock_mmss(-30), "-0:30")

    def test_parse_macondo_json_with_clock_times_and_time_trouble(self) -> None:
        """Verify Macondo JSON parsing across sim, PEG, and endgame phases with clock times."""
        clock_map = {1: 1440, 22: 63, 24: 10}
        analysis = parse_macondo_json(SAMPLE_MACONDO_JSON, clock_by_turn=clock_map)

        self.assertEqual(len(analysis.turns), 3)
        self.assertEqual(analysis.turns[0].phase, "Early")
        self.assertFalse(analysis.turns[0].in_time_trouble)

        self.assertEqual(analysis.turns[1].phase, "PEG")
        self.assertTrue(analysis.turns[1].in_time_trouble)
        self.assertEqual(analysis.turns[1].time_spent_seconds, 1377)

        self.assertEqual(analysis.turns[2].phase, "Endgame")
        self.assertTrue(analysis.turns[2].in_time_trouble)
        self.assertEqual(analysis.turns[2].time_spent_seconds, 53)
        self.assertEqual(analysis.turns[2].endgame_pv, ("E4 SK.. (+24)", "12L EATH (+44)"))

        summary = analysis.summary_for("MikeThelen")
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary.estimated_elo, 1750)
        self.assertAlmostEqual(summary.mistake_index, 0.6)

    def test_render_deterministic_markdown_report(self) -> None:
        """Verify deterministic Markdown tables include leaves, losses, and clock badges."""
        game = parse_gcg(
            "#lexicon CSW24\n"
            "#player1 MikeThelen Mike Thelen\n"
            "#player2 WillAnderson Will Anderson\n"
            ">MikeThelen: EEFGIPT 8G FEG +14 14\n"
        )
        analysis = parse_macondo_json(SAMPLE_MACONDO_JSON, clock_by_turn={1: 1440, 22: 63, 24: 10})
        md = render_deterministic_summary(analysis, game=game)
        self.assertIn("Mike Thelen vs. Will Anderson", md)
        self.assertIn("`8G GIFTEE` (22, lv `P`)", md)
        self.assertIn("⏱️ 1:03", md)
        self.assertIn("⏱️ 0:10", md)

        # Calling generate_coaching_report with client=None returns deterministic Markdown.
        self.assertEqual(generate_coaching_report(analysis, game=game, client=None), md)

    def test_extract_clock_map_from_sheet_json(self) -> None:
        """Verify clock times map to 1-based .gcg turn numbers accounting for +5 challenges."""
        raw = {
            "went_first": True,
            "player_name": "Mike Thelen",
            "opponent_name": "Will Anderson",
            "rows": [
                {
                    "row_number": 1,
                    "player_move": {
                        "action": "play",
                        "rack": "EEFGIPT",
                        "word": "FEG",
                        "score": 14,
                        "cumulative": 14,
                        "clock_remaining": "24.-",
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
                        "rack": "DHMPEIT",
                        "word": "PHT",
                        "score": 26,
                        "cumulative": 40,
                        "clock_remaining": "22.-",
                    },
                    "opponent_move": {
                        "action": "play",
                        "word": "EYElIAD",
                        "score": 87,
                        "challenge_bonus": 5,
                        "cumulative": 105,
                    },
                },
                {
                    "row_number": 3,
                    "player_move": {
                        "action": "play",
                        "rack": "LITDEIM",
                        "word": "LIMITED",
                        "score": 68,
                        "cumulative": 108,
                        "clock_remaining": "21.-",
                    },
                    "opponent_move": None,
                },
            ],
            "board_grid_status": "empty",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "sheet.json"
            p.write_text(json.dumps(raw), encoding="utf-8")
            clock_map = extract_clock_map_from_sheet_json(p)
        # Turn 1=FEG, 2=AIOLI, 3=PHT, 4=EYElIAD, 5=(challenge), 6=LIMITED.
        self.assertEqual(clock_map, {1: 1440, 3: 1320, 6: 1260})

    def test_annotate_gcg_inline_and_end_notes_idempotent(self) -> None:
        """Verify --annotate-gcg adds tagged per-turn and summary notes while keeping manual notes."""
        game = parse_gcg(
            "#lexicon CSW24\n"
            "#player1 MikeThelen Mike Thelen\n"
            "#player2 WillAnderson Will Anderson\n"
            ">MikeThelen: EEFGIPT 8G FEG +14 14\n"
            "#note Manual turn note.\n"
            "\n"
            "#note Manual end note.\n"
        )
        analysis = parse_macondo_json(SAMPLE_MACONDO_JSON, clock_by_turn={1: 1440})
        coaching = CoachingNarrative(
            high_level_summary="Solid test game.",
            key_takeaways=("Keep balanced leaves.",),
            clock_review="No time trouble.",
            turn_notes={1: "8G GIFTEE scores 8 more and sheds duplicate Es."},
        )
        annotate_gcg_with_analysis(game, analysis, tag="Macondo + Gemini", coaching=coaching)
        # Re-running annotation should be idempotent and preserve manual notes.
        annotate_gcg_with_analysis(game, analysis, tag="Macondo + Gemini", coaching=coaching)

        self.assertEqual(game.events[0].notes[0], "Manual turn note.")
        self.assertEqual(game.events[0].notes[1], "[Clock: 24:00]")
        self.assertEqual(game.events[0].notes[2], "")
        self.assertEqual(game.events[0].notes[3], "[Macondo + Gemini]")
        self.assertEqual(
            game.events[0].notes[4],
            "Small mistake (-1.1% win%, -2.4 eq).",
        )
        self.assertTrue(game.events[0].notes[5].startswith("Best: 8G GIFTEE"))
        self.assertEqual(
            game.events[0].notes[-1],
            "8G GIFTEE scores 8 more and sheds duplicate Es.",
        )
        # Ensure clock is not repeated inside the engine section.
        self.assertEqual(sum(1 for n in game.events[0].notes if "[Clock:" in n), 1)
        self.assertEqual(game.notes[0], "Manual end note.")
        self.assertEqual(game.notes[1], "")
        self.assertEqual(game.notes[2], "=== Game Summary (Macondo) ===")
        self.assertFalse(any(n.startswith("[Macondo + Gemini]") for n in game.notes))
        turn_idx = game.notes.index("=== Turn-by-Turn Engine Breakdown (Macondo) ===")
        self.assertEqual(game.notes[turn_idx - 1], "")
        summary_idx = next(i for i, n in enumerate(game.notes) if n.startswith("Summary:"))
        self.assertEqual(game.notes[summary_idx - 1], "")
        takeaway_idx = next(i for i, n in enumerate(game.notes) if n.startswith("Takeaway 1:"))
        self.assertEqual(game.notes[takeaway_idx - 1], "")

        # Annotated .gcg must still parse and replay cleanly.
        serialized = write_gcg(game)
        self.assertIn("#note\n#note === Game Summary (Macondo) ===", serialized)
        reparsed = parse_gcg(serialized)
        self.assertEqual(replay_game(reparsed).scores, {"MikeThelen": 14, "WillAnderson": 0})

    def test_playthrough_parenthesization_in_notes_not_events(self) -> None:
        """Verify play-through dots expand to parenthesized letters in #notes but stay dots in events."""
        board = Board()
        board.apply_placement(Placement(7, 3, Direction.ACROSS, "WEIRD"))
        self.assertEqual(format_move_with_playthrough("E5 CEM.NTA", board), "E5 CEM(E)NTA")
        self.assertEqual(format_move_with_playthrough("8C A.....", board), "8C A(WEIRD)")
        self.assertEqual(format_move_with_playthrough("(exch OOQU)", board), "(exch OOQU)")

        game = parse_gcg(
            "#lexicon WOW24\n"
            "#player1 JohnHopkins John Hopkins\n"
            "#player2 MikeThelen Mike Thelen\n"
            ">JohnHopkins: DEIRW 8D WEIRD +26 26\n"
            ">MikeThelen: ACEEMNT E5 CEM.NTA +44 44\n"
        )
        raw_json = {
            "turns": [
                {
                    "turnNumber": 2,
                    "playerName": "MikeThelen",
                    "rack": "ACEEMNT",
                    "tilesInBag": 81,
                    "playedMove": "E5 CEM.NTA",
                    "playedScore": 44,
                    "optimalMove": "E5 CEM.NTA",
                    "optimalScore": 44,
                    "winProbLoss": 0.0,
                    "mistakeSize": "none",
                    "phase": "Early",
                    "topPlays": [
                        {
                            "move": "E5 CEM.NTA",
                            "score": 44,
                            "leave": "E",
                            "winProb": 0.55,
                            "equity": 45.0,
                            "isPlayed": True,
                        }
                    ],
                }
            ],
            "summaries": [],
        }
        analysis = parse_macondo_json(raw_json)
        annotate_gcg_with_analysis(game, analysis, tag="Macondo + Gemini")
        serialized = write_gcg(game)
        # Raw .gcg event line must keep the dot.
        self.assertIn(">MikeThelen: ACEEMNT E5 CEM.NTA +44 44", serialized)
        # Human-readable inline note and end-of-game breakdown must parenthesize the E.
        self.assertIn(
            "#note [Macondo + Gemini]\n#note Optimal. Played E5 CEM(E)NTA (44, 0.0% win% loss).",
            serialized,
        )
        self.assertIn("E5 CEM(E)NTA", "\n".join(game.notes))
        # Player 2's first play (ply 2) must be numbered Turn 1 in full-turn notation.
        self.assertIn("#note 1     MikeThelen", serialized)
        md = render_deterministic_summary(analysis, game=game)
        self.assertIn("| 1 | MikeThelen |", md)
        self.assertEqual(replay_game(parse_gcg(serialized)).scores, {"JohnHopkins": 26, "MikeThelen": 44})

    def test_repair_mangled_playthrough_words(self) -> None:
        """Verify LLM coaching notes that drop parenthesized play-through letters are repaired."""
        self.assertEqual(
            _repair_mangled_playthrough_words(
                "Played H5 UR for 2 points, missing PIAYUNES.",
                ["H5 U(R)", "15F pI(C)A(Y)UNES"],
            ),
            "Played H5 UR for 2 points, missing pI(C)A(Y)UNES.",
        )
        self.assertEqual(
            _repair_mangled_playthrough_words(
                "Missed 13I JEFS and 14J FUED.",
                ["13I JEF(E)S", "14J F(E)UED"],
            ),
            "Missed 13I JEF(E)S and 14J F(E)UED.",
        )
        # Do not alter unrelated rack strings or already-correct parenthesized words.
        self.assertEqual(
            _repair_mangled_playthrough_words(
                "Played VOI(D) off HINOOVV vs. D11 (N)ITID and A7 BOEU(F).",
                ["H11 (R)HINO", "D11 (N)ITID", "A7 BOEU(F)"],
            ),
            "Played VOI(D) off HINOOVV vs. D11 (N)ITID and A7 BOEU(F).",
        )


if __name__ == "__main__":
    unittest.main()
