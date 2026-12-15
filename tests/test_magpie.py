"""Unit tests for MAGPIE parsing, endgame rack backfill, and dual-engine #note coexistence."""

from __future__ import annotations

import unittest

from scrabble_analysis.analyze import CandidatePlay, GameAnalysis, PlayerSummary, TurnAnalysis
from scrabble_analysis.coach import CoachingNarrative, annotate_gcg_with_analysis
from scrabble_analysis.gcg import EventKind, GcgEvent, GcgGame, parse_gcg
from scrabble_analysis.magpie import parse_magpie_report
from scrabble_analysis.solver import backfill_opponent_endgame_racks

_SAMPLE_MAGPIE_REPORT = """--- Event 2: E5 CEM(E)NTA ACEEMNT (MikeThelen) ---
Unseen: 81  Spread: -12
        R  Mv            Lv  S   Wp     Eq     StEq   Mist
Best    1  E5 CEM(E)NTA      82  65.20  82.00  82.00  -
Actual  1  E5 CEM(E)NTA      82  65.20  82.00  82.00  -
Diff    -  -             -   0   0.00   0.00   0.00   -

1:  E5 CEM(E)NTA         82    65.20 82.00  82.00 2000

--- Event 4: K1 PRI(G)GeRS* ?EIPRRS (MikeThelen) ---
Unseen: 60  Spread: 10
        R  Mv             Lv  S   Wp     Eq     StEq   Mist
Best    1  8D PRIG        RS  26  58.00  32.50  32.50  -
Actual  9  K1 PRI(G)GeRS*     0   42.00  -5.00  -5.00  -
Diff    -  -              -   26  16.00  37.50  37.50  Lg (1.00)

1:  8D PRIG            RS  26    58.00 32.50  32.50 1500
2:  9E RIPS            GR  22    55.00 28.10  28.10 1500

--- Event 22: 14A ZA AZ (MikeThelen) ---
Unseen: 2  Spread: 14
        R  Mv      Lv  S   Spr  Wp      Eq     StEq   Mist
Best    1  14A ZA      22  18   100.00  22.00  22.00  -
Actual  2  14A AZ      11  7    100.00  11.00  11.00  -
Diff    -  -       -   11  11   0.00    11.00  11.00  Md (0.50)

PV 1 (Spread: +18)
Player       Move    Score
MikeThelen   14A ZA  22
JohnHopkins  15B XI  18

=== Analysis Complete: player=1 turns=3 wpl=16.00 eql=48.50 aeql=48.50 small=0 medium=1 large=1 mi=4.10 ===
"""


class MagpieTests(unittest.TestCase):
    """Tests for MAGPIE report parsing, endgame rack backfill, and dual-engine #notes."""

    def test_parse_magpie_report_midgame_and_endgame(self) -> None:
        """Verify parse_magpie_report extracts turns, mistakes, endgame PV, and summary."""
        game = GcgGame(
            player1_nick="JohnHopkins",
            player1_name="John Hopkins",
            player2_nick="MikeThelen",
            player2_name="Mike Thelen",
            lexicon="WOW24",
            events=[],
        )
        analysis = parse_magpie_report(_SAMPLE_MAGPIE_REPORT, game=game)
        self.assertEqual(analysis.analyzer_version, "MAGPIE")
        self.assertEqual(len(analysis.turns), 3)

        t1, t2, t3 = analysis.turns
        self.assertTrue(t1.was_optimal)
        self.assertEqual(t1.played_move, "E5 CEM(E)NTA")
        self.assertEqual(t1.played_score, 82)
        self.assertEqual(t1.phase, "Early")

        self.assertFalse(t2.was_optimal)
        self.assertEqual(t2.mistake_size, "LARGE")
        self.assertAlmostEqual(t2.win_prob_loss or 0.0, 0.16, places=4)
        self.assertEqual(t2.optimal_move, "8D PRIG")
        self.assertEqual(len(t2.top_plays), 2)

        self.assertEqual(t3.phase, "Endgame")
        self.assertEqual(t3.mistake_size, "MEDIUM")
        self.assertAlmostEqual(t3.spread_loss or 0.0, 11.0, places=4)
        self.assertEqual(len(t3.endgame_pv), 2)

        self.assertEqual(len(analysis.summaries), 1)
        summary = analysis.summaries[0]
        self.assertEqual(summary.player, "MikeThelen")
        self.assertEqual(summary.turns_played, 3)
        self.assertEqual(summary.optimal_moves, 1)
        self.assertEqual(summary.medium_mistakes, 1)
        self.assertEqual(summary.large_mistakes, 1)
        self.assertAlmostEqual(summary.mistake_index, 4.10, places=2)
        self.assertIsNone(summary.available_bingos)

    def test_endgame_spread_loss_with_zero_wpl_not_optimal(self) -> None:
        """Verify endgame turns with 0% win% loss but positive spread loss are not marked optimal."""
        report = """--- Event 25: 12B COU(PE) CIOTU (MikeThelen) ---
Unseen: 2  Spread: -115
        R  Mv           Lv  S   Spr   Wp     Eq     StEq   Mist
Best    1  N10 CU(N)IT  O   26  -104  0.00   26.00  26.00  -
Actual  2  12B COU(PE)  IT  18  -115  0.00   18.00  18.00  -
Diff    -  -            -   8   11    0.00   8.00   8.00   -

=== Analysis Complete: player=0 turns=1 wpl=0.00 eql=8.00 aeql=8.00 small=0 medium=0 large=0 mi=0.00 ===
"""
        analysis = parse_magpie_report(report)
        self.assertEqual(len(analysis.turns), 1)
        t = analysis.turns[0]
        self.assertFalse(t.was_optimal)
        self.assertEqual(t.spread_loss, 11)
        self.assertEqual(analysis.summaries[0].optimal_moves, 0)
        self.assertIsNone(analysis.summaries[0].available_bingos)

    def test_backfill_opponent_endgame_racks(self) -> None:
        """Verify empty-bag opponent partial racks and passes are backfilled from final unplayed tiles."""
        # Construct 86 tiles worth of midgame plays so the bag reaches 0 before the last two turns.
        events = []
        for i in range(12):
            p = "Opp" if i % 2 == 0 else "Me"
            events.append(
                GcgEvent(player=p, kind=EventKind.PLAY, rack="AEIOURT", coord="8H", word="AEIOURT", score=10, cumulative=10)
            )
        # 12 * 7 = 84 tiles played; bag now has 2 tiles left. Next play of 2 tiles empties the bag.
        events.append(
            GcgEvent(player="Opp", kind=EventKind.PLAY, rack="AB", coord="8H", word="AB", score=5, cumulative=15)
        )
        # Bag is now 0. Opponent plays GU (partial rack) and later passes, ending with XQ unplayed.
        events.append(
            GcgEvent(player="Opp", kind=EventKind.PLAY, rack="GU", coord="9H", word="GU", score=5, cumulative=20)
        )
        events.append(
            GcgEvent(player="Opp", kind=EventKind.PASS, rack="", score=0, cumulative=20)
        )
        events.append(
            GcgEvent(player="Me", kind=EventKind.PLAY, rack="AT", coord="10H", word="AT", score=5, cumulative=15)
        )
        events.append(
            GcgEvent(player="Me", kind=EventKind.END_RACK_BONUS, unplayed="QX", score=36, cumulative=51)
        )
        game = GcgGame(
            player1_nick="Opp",
            player1_name="Opp",
            player2_nick="Me",
            player2_name="Me",
            lexicon="NWL23",
            events=events,
        )
        updated = backfill_opponent_endgame_racks(game)
        self.assertEqual(updated, 2)
        # Opponent pass holds exact remaining tiles QX.
        self.assertEqual(game.events[-3].rack, "QX")
        # Opponent prior empty-bag play of GU must have held GQUX.
        self.assertEqual(game.events[-4].rack, "GQUX")
        # Midgame turn when bag > 0 should not be modified.
        self.assertEqual(game.events[-5].rack, "AB")

    def test_dual_engine_annotations_coexist_and_are_idempotent(self) -> None:
        """Verify Macondo and MAGPIE #note annotations coexist without clobbering each other or manual notes."""
        gcg_text = (
            "#player1 Opp Opp\n"
            "#player2 Me Me\n"
            "#lexicon NWL23\n"
            ">Opp: AEINRST 8D RETINAS +70 70\n"
            ">Me: AEILORT 9E ORIEL +20 20\n"
            "#note Manual scoring note.\n"
            ">Me:  (XZ) +36 56\n"
            "#note Manual end note.\n"
            "#note\n"
            "#note === Game Summary ===\n"
            "#note Me               1      1     0.0%        0/0/0    0.00     2000    0\n"
            "#note\n"
            "#note === Turn-by-Turn Engine Breakdown ===\n"
            "#note 1     Me             AEILORT  9E ORIEL         9E ORIEL         0.0%       Midgame  -\n"
            "#note\n"
            "#note Summary: Old Macondo summary.\n"
        )
        game = parse_gcg(gcg_text)
        game.events[1].notes.append("[Macondo + Gemini] Optimal. Played 9E ORIEL (20, 0.0% win% loss).")

        magpie_turn = TurnAnalysis(
            turn_number=2,
            player="Me",
            rack="AEILORT",
            tiles_in_bag=79,
            phase="Midgame",
            played_move="9E ORIEL",
            played_score=20,
            optimal_move="9D LOITER",
            optimal_score=28,
            was_optimal=False,
            win_prob_loss=0.05,
            mistake_size="SMALL",
            top_plays=(
                CandidatePlay(move="9D LOITER", score=28, leave="A", win_prob=0.55, equity=32.0),
                CandidatePlay(move="9E ORIEL", score=20, leave="AT", win_prob=0.50, equity=24.0, is_played=True),
            ),
        )
        magpie_analysis = GameAnalysis(
            analyzer_version="MAGPIE",
            turns=(magpie_turn,),
            summaries=(
                PlayerSummary(
                    player="Me",
                    turns_played=1,
                    optimal_moves=0,
                    avg_win_prob_loss=0.05,
                    small_mistakes=1,
                    medium_mistakes=0,
                    large_mistakes=0,
                    mistake_index=1.2,
                ),
            ),
        )
        magpie_coaching = CoachingNarrative(
            high_level_summary="MAGPIE summary text.",
            key_takeaways=("MAGPIE takeaway one.",),
            turn_notes={2: "MAGPIE turn 1 note."},
        )

        # Annotating with MAGPIE must preserve manual notes and legacy Macondo notes/summary.
        annotate_gcg_with_analysis(
            game,
            magpie_analysis,
            tag="MAGPIE + Gemini",
            coaching=magpie_coaching,
        )
        ev_notes = game.events[1].notes
        self.assertIn("Manual scoring note.", ev_notes)
        self.assertTrue(any(n.startswith("[Macondo + Gemini]") for n in ev_notes))
        self.assertTrue(any(n.startswith("[MAGPIE + Gemini]") for n in ev_notes))
        self.assertIn("Manual end note.", game.notes)
        self.assertIn("=== Game Summary ===", game.notes)
        self.assertIn("Summary: Old Macondo summary.", game.notes)
        self.assertIn("=== Game Summary (MAGPIE) ===", game.notes)
        self.assertIn("Summary: MAGPIE summary text.", game.notes)

        # Re-annotating with MAGPIE must be idempotent and keep Macondo intact.
        before_notes = list(game.notes)
        before_ev_notes = list(game.events[1].notes)
        annotate_gcg_with_analysis(
            game,
            magpie_analysis,
            tag="MAGPIE + Gemini",
            coaching=magpie_coaching,
        )
        self.assertEqual(game.notes, before_notes)
        self.assertEqual(game.events[1].notes, before_ev_notes)
        self.assertIn("[MAGPIE + Gemini]", game.events[1].notes)
        self.assertIn("Best: 9D LOITER (28, lv A).", game.events[1].notes)
        self.assertIn("MAGPIE turn 1 note.", game.events[1].notes)

        # Re-annotating with Macondo must replace Macondo summary while keeping MAGPIE intact.
        macondo_coaching = CoachingNarrative(high_level_summary="New Macondo summary.")
        annotate_gcg_with_analysis(
            game,
            magpie_analysis,
            tag="Macondo + Gemini",
            coaching=macondo_coaching,
        )
        self.assertIn("Manual end note.", game.notes)
        self.assertNotIn("Summary: Old Macondo summary.", game.notes)
        self.assertIn("=== Game Summary (MAGPIE) ===", game.notes)
        self.assertIn("Summary: MAGPIE summary text.", game.notes)
        self.assertIn("=== Game Summary (Macondo) ===", game.notes)
        self.assertIn("Summary: New Macondo summary.", game.notes)


if __name__ == "__main__":
    unittest.main()
