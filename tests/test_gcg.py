"""Unit tests for .gcg parsing, serialization, and replay validation."""

from __future__ import annotations

import unittest

from scrabble_analysis.gcg import (
    EventKind,
    ReplayError,
    parse_gcg,
    replay_game,
    write_gcg,
)

SAMPLE_GCG = """#character-encoding UTF-8
#lexicon CSW24
#game-type classic
#player1 Alice Alice Example
#player2 Bob Bob Example
>Alice: EEFGIPT 8G FEG +14 14
>Bob: AIOLI 7C AIOLI +13 13
>Alice: EIPTDMH 8A PHT +26 40
>Bob: EYE?IAD 6A EYElIAD +87 100
>Bob: DELAPE? (challenge) +5 105
>Alice: DEIMLIT -DL +0 40
>Bob: XYZ -- -87 18
"""


class TestGcgParserAndReplay(unittest.TestCase):
    """Verify .gcg parsing, round-trip formatting, and replay validation."""

    def test_parse_and_roundtrip(self) -> None:
        """Verify that parsing and re-serializing a .gcg preserves all events."""
        game = parse_gcg(SAMPLE_GCG)
        self.assertEqual(game.lexicon, "CSW24")
        self.assertEqual(game.player1_nick, "Alice")
        self.assertEqual(game.player2_nick, "Bob")
        self.assertEqual(len(game.events), 7)
        self.assertEqual(game.events[4].kind, EventKind.CHALLENGE_BONUS)
        self.assertEqual(game.events[5].kind, EventKind.EXCHANGE)
        self.assertEqual(game.events[6].kind, EventKind.PHONY_WITHDRAWAL)

        serialized = write_gcg(game)
        reparsed = parse_gcg(serialized)
        self.assertEqual(len(reparsed.events), len(game.events))
        self.assertEqual(
            [e.format_line() for e in reparsed.events],
            [e.format_line() for e in game.events],
        )

    def test_replay_valid_game_with_challenge_and_phony(self) -> None:
        """Verify replay validates scores, exchanges, challenge bonuses, and phony withdrawals."""
        game = parse_gcg(SAMPLE_GCG)
        result = replay_game(game)
        self.assertEqual(result.scores, {"Alice": 40, "Bob": 18})
        # EYElIAD at 6A was withdrawn, so row 5 col 0 should be empty again.
        self.assertIsNone(result.board.get(5, 0))

    def test_replay_detects_score_mismatch(self) -> None:
        """Verify replay raises ReplayError when a recorded turn score is wrong."""
        bad = SAMPLE_GCG.replace("+14 14", "+15 15")
        game = parse_gcg(bad)
        with self.assertRaises(ReplayError):
            replay_game(game)

    def test_parse_rackless_challenge_and_overtime(self) -> None:
        """Verify rackless (challenge) and (overtime) lines parse and replay cleanly."""
        text = (
            "#lexicon CSW24\n"
            "#player1 Alice Alice Example\n"
            "#player2 Bob Bob Example\n"
            ">Alice: EEFGIPT 8G FEG +14 14\n"
            ">Alice:  (challenge) +5 19\n"
            ">Alice:  (overtime) -10 9\n"
        )
        game = parse_gcg(text)
        self.assertEqual(game.events[1].kind, EventKind.CHALLENGE_BONUS)
        self.assertEqual(game.events[2].kind, EventKind.TIME_PENALTY)
        result = replay_game(game)
        self.assertEqual(result.scores, {"Alice": 9, "Bob": 0})

    def test_inline_per_turn_and_trailing_notes_roundtrip(self) -> None:
        """Verify inline per-turn #note lines stay attached to their events across round-trips."""
        text = (
            "#lexicon CSW24\n"
            "#player1 Alice Alice Example\n"
            "#player2 Bob Bob Example\n"
            ">Alice: EEFGIPT 8G FEG +14 14\n"
            "#note Inline note on turn 1.\n"
            ">Bob: AIOLI 7C AIOLI +13 13\n"
            "\n"
            "#note Trailing end-of-game summary.\n"
        )
        game = parse_gcg(text)
        self.assertEqual(game.events[0].notes, ["Inline note on turn 1."])
        self.assertEqual(game.events[1].notes, [])
        self.assertEqual(game.notes, ["Trailing end-of-game summary."])

        serialized = write_gcg(game)
        reparsed = parse_gcg(serialized)
        self.assertEqual(reparsed.events[0].notes, ["Inline note on turn 1."])
        self.assertEqual(reparsed.notes, ["Trailing end-of-game summary."])


if __name__ == "__main__":
    unittest.main()
