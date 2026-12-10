"""Unit tests for the coordinate reconstruction solver."""

from __future__ import annotations

import unittest

from scrabble_analysis.gcg import EventKind, parse_gcg, replay_game
from scrabble_analysis.solver import ObservedTurn, reconstruct_game

MINI_GAME_GCG = """#character-encoding UTF-8
#lexicon CSW24
#game-type classic
#player1 MikeThelen Mike Thelen
#player2 WillAnderson Will Anderson
>MikeThelen: EEFGIPT 8G FEG +14 14
>WillAnderson: AIOLI 7C AIOLI +13 13
>MikeThelen: EIPTDMH 8A PHT +26 40
>WillAnderson: EYE?IAD 6A EYElIAD +87 100
>WillAnderson: DELAPE? (challenge) +5 105
>MikeThelen: DEIMLIT 9H LIMITED +68 108
>WillAnderson: DELAPE? O4 DELAPsE +93 198
>MikeThelen: EEOOGRT 10H TOE +18 126
"""


class TestCoordinateSolver(unittest.TestCase):
    """Verify coordinate reconstruction with and without a final board grid."""

    def _build_stripped_turns(self) -> tuple[list[ObservedTurn], object]:
        """Strip coordinates from MINI_GAME_GCG to simulate scoresheet transcription."""
        game = parse_gcg(MINI_GAME_GCG)
        ref = replay_game(game)
        turns: list[ObservedTurn] = []
        for idx, ev in enumerate(game.events):
            if ev.kind == EventKind.PLAY:
                pres = ref.placement_results[idx]
                full_word = "".join(
                    pres.main_word[i] if ch == "." else ch
                    for i, ch in enumerate(ev.word or "")
                )
                turns.append(
                    ObservedTurn(
                        player=ev.player,
                        kind=ev.kind,
                        rack=ev.rack if ev.player == "MikeThelen" else "",
                        word=full_word,
                        score=ev.score,
                        cumulative=ev.cumulative,
                    )
                )
            else:
                turns.append(
                    ObservedTurn(
                        player=ev.player,
                        kind=ev.kind,
                        rack=ev.rack,
                        score=ev.score,
                        cumulative=ev.cumulative,
                    )
                )
        return turns, ref

    def test_reconstruct_with_final_board_is_unique_and_exact(self) -> None:
        """Verify that providing the final board yields a unique, exact coordinate match."""
        game = parse_gcg(MINI_GAME_GCG)
        turns, ref = self._build_stripped_turns()
        result = reconstruct_game(
            "MikeThelen",
            "Mike Thelen",
            "WillAnderson",
            "Will Anderson",
            turns,
            lexicon_name="CSW24",
            final_board=ref.board,
            final_board_complete=True,
        )
        self.assertTrue(result.success)
        self.assertTrue(result.is_unique)
        gt_coords = [e.coord for e in game.events if e.kind == EventKind.PLAY]
        rec_coords = [e.coord for e in result.games[0].events if e.kind == EventKind.PLAY]
        self.assertEqual(rec_coords, gt_coords)

    def test_reconstruct_without_board_finds_valid_game(self) -> None:
        """Verify that reconstruction succeeds even when no board grid is provided."""
        turns, _ = self._build_stripped_turns()
        result = reconstruct_game(
            "MikeThelen",
            "Mike Thelen",
            "WillAnderson",
            "Will Anderson",
            turns,
            lexicon_name="CSW24",
            final_board=None,
            max_solutions=2,
        )
        self.assertTrue(result.success)
        # Reconstructed game must replay cleanly with identical final scores.
        replayed = replay_game(result.games[0])
        self.assertEqual(replayed.scores, {"MikeThelen": 126, "WillAnderson": 198})

    def test_reconstruct_reports_failed_turn_on_bad_score(self) -> None:
        """Verify that an impossible score without a board grid reports failure and identifies the turn."""
        turns, _ = self._build_stripped_turns()
        bad_turn = ObservedTurn(
            player=turns[2].player,
            kind=turns[2].kind,
            rack=turns[2].rack,
            word=turns[2].word,
            score=999,
            cumulative=1013,
        )
        turns[2] = bad_turn
        result = reconstruct_game(
            "MikeThelen",
            "Mike Thelen",
            "WillAnderson",
            "Will Anderson",
            turns,
            final_board=None,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.failed_turn_index, 2)

    def test_reconstruct_alphabetizes_racks_and_allows_unchallenged_phonies(self) -> None:
        """Verify racks are sorted with '?' first and unchallenged phonies still solve."""
        # Lexicon contains neither the main-word phony ZAx nor any cross-word formed by QI.
        tiny_lexicon = frozenset({"CAT", "DOG"})
        turns = [
            ObservedTurn("Alice", EventKind.PLAY, rack="Z?A", word="ZAx", score=22, cumulative=22),
            ObservedTurn("Bob", EventKind.PLAY, rack="QI", word="QI", score=23, cumulative=23),
        ]
        res = reconstruct_game(
            "Alice",
            "Alice",
            "Bob",
            "Bob",
            turns,
            lexicon_words=tiny_lexicon,
        )
        self.assertTrue(res.success)
        self.assertEqual(res.games[0].events[0].rack, "?AZ")
        self.assertEqual(res.games[0].events[1].rack, "IQ")

    def test_board_grid_overrides_written_score_mistake(self) -> None:
        """Verify board grid placement takes precedence when a turn score was miscalculated."""
        game = parse_gcg(MINI_GAME_GCG)
        turns, ref = self._build_stripped_turns()
        # Corrupt turn 2's written score (PHT 26 -> 24) while keeping the true final board.
        turns[2] = ObservedTurn(
            player=turns[2].player,
            kind=turns[2].kind,
            rack=turns[2].rack,
            word=turns[2].word,
            score=24,
            cumulative=38,
        )
        res = reconstruct_game(
            "MikeThelen",
            "Mike Thelen",
            "WillAnderson",
            "Will Anderson",
            turns,
            lexicon_name="CSW24",
            final_board=ref.board,
            final_board_complete=True,
        )
        self.assertTrue(res.success)
        # Reconstructed game uses the true board score (26) rather than the miscalculated 24.
        self.assertEqual(res.games[0].events[2].coord, "8A")
        self.assertEqual(res.games[0].events[2].score, 26)
        self.assertEqual(
            res.games[0].events[2].notes,
            ["Over-the-board scoring error: recorded as 24 on the scoresheet, actual score is 26."],
        )
        self.assertTrue(any("Trusted board grid" in d for d in res.diagnostics))

    def test_choose_unknown_exchange_tiles_falls_back_to_u(self) -> None:
        from scrabble_analysis.board import Board, Direction, Placement
        from scrabble_analysis.solver import choose_unknown_exchange_tiles

        board = Board()
        # Place 7 I tiles on the board so only 2 I tiles remain in the unseen bag.
        board.apply_placement(Placement(row=7, col=4, direction=Direction.ACROSS, word="IIIIIII"))
        # Reserve 1 more I in the other player's rack, leaving only 1 I available.
        chosen = choose_unknown_exchange_tiles(5, board, reserved_tiles="I")
        self.assertEqual(chosen, "IUUUU")

    def test_find_non_lexicon_plays_flags_invalid_main_and_cross_words(self) -> None:
        from scrabble_analysis.gcg import EventKind, GcgEvent, GcgGame
        from scrabble_analysis.solver import find_non_lexicon_plays

        game = GcgGame(
            player1_nick="P1",
            player1_name="Player One",
            player2_nick="P2",
            player2_name="Player Two",
            lexicon="NWL23",
            events=[
                GcgEvent(player="P1", kind=EventKind.PLAY, rack="EILMPW", coord="H4", word="WIMPLE", score=34, cumulative=34),
                GcgEvent(player="P2", kind=EventKind.PLAY, rack="EG", coord="8G", word="G.E", score=4, cumulative=4),
            ],
        )
        warnings = find_non_lexicon_plays(game, frozenset({"WIMPLE", "GIE"}))
        self.assertEqual(len(warnings), 1)
        self.assertIn("GLE", warnings[0])


if __name__ == "__main__":
    unittest.main()
