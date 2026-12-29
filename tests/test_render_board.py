"""Unit tests for Woogles-style SVG Scrabble board rendering and Markdown embedding."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from scrabble_analysis.analyze import GameAnalysis, PlayerSummary, TurnAnalysis
from scrabble_analysis.board import Board, Direction, Placement
from scrabble_analysis.coach import CoachingNarrative, render_coaching_markdown
from scrabble_analysis.gcg import parse_gcg
from scrabble_analysis.render_board import (
    apply_move_to_board,
    build_sim_metrics_card,
    compute_move_leave,
    compute_unseen_tiles,
    format_move_legend_label,
    generate_game_board_svgs,
    move_slug,
    render_board_svg,
)
from scrabble_analysis.sim_details import MoveSimStats


class RenderBoardTests(unittest.TestCase):
    """Tests for SVG board rendering, move deduplication, and Markdown embedding."""

    def test_render_board_svg_with_blanks_highlight_and_rack(self) -> None:
        """Verify render_board_svg outputs valid SVG with tiles, circled blanks, gold highlight, and rack."""
        board = Board()
        board.apply_placement(Placement(7, 3, Direction.ACROSS, "WEIRd"))
        svg = render_board_svg(
            board,
            highlight_coords={(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)},
            played_overlay={(6, 4): "C", (7, 4): "m"},
            optimal_label="8D WEIRd (24)",
            played_label="E7 Cm (10)",
            rack="?ACEMNT",
            unseen_tiles=compute_unseen_tiles(board, "?ACEMNT"),
        )
        self.assertTrue(svg.startswith("<svg "))
        self.assertIn("</svg>", svg)
        # Verify gold highlight color, purple rack tiles, red played outline, and unseen card all appear.
        self.assertIn("#ECA800", svg)
        self.assertIn("#5D2382", svg)
        self.assertIn("#C0392B", svg)
        self.assertIn("stroke-dasharray=\"2.5,1.8\"", svg)
        self.assertIn("Unseen (88:", svg)
        # Verify circled blank elements appear for board blank 'd', rack '?', and played blank 'm'.
        self.assertGreaterEqual(svg.count("<circle "), 3)
        self.assertIn(">D</text>", svg)

    def test_move_slug_and_apply_move_to_board(self) -> None:
        """Verify move_slug normalizes play-through moves and exchanges cleanly."""
        self.assertEqual(move_slug("15F pI(C)A(Y)UNES"), "15F-pICAYUNES")
        self.assertEqual(move_slug("(exch OOQU)"), "exch-OOQU")
        self.assertEqual(move_slug("(pass)"), "pass")

        board = Board()
        board.apply_placement(Placement(7, 3, Direction.ACROSS, "WEIRD"))
        opt_board, placed = apply_move_to_board(board, "E5 CEM(E)NTA")
        # E5..E11 has existing 'E' at E8 (row 7, col 4), so 6 newly placed tiles.
        self.assertEqual(len(placed), 6)
        self.assertEqual(opt_board.get(4, 4), "C")
        self.assertEqual(opt_board.get(7, 4), "E")
        self.assertEqual(opt_board.get(10, 4), "A")
        self.assertEqual(compute_move_leave(board, "ACEEMNT", "E5 CEM(E)NTA"), "E")
        self.assertEqual(compute_move_leave(board, "DINOOQU", "(exch OOQU)"), "DIN")
        self.assertEqual(
            format_move_legend_label(board, "ACEEMNT", "E5 CEM(E)NTA", 44),
            "E5 CEM(E)NTA (44) [E]",
        )
        self.assertEqual(
            format_move_legend_label(board, "ACEEMNT", "7A CEMENTA", 77),
            "7A CEMENTA (77)",
        )

    def test_generate_game_board_svgs_deduplicates_across_engines(self) -> None:
        """Verify Macondo and MAGPIE share SVGs when optimal moves agree and split when they disagree."""
        game = parse_gcg(
            "#lexicon WOW24\n"
            "#player1 JohnHopkins John Hopkins\n"
            "#player2 MikeThelen Mike Thelen\n"
            ">JohnHopkins: DEIRW 8D WEIRD +26 26\n"
            ">MikeThelen: ACEEMNT E5 CEM.NTA +44 44\n"
            ">JohnHopkins: ACDL 6D D.CAL +14 40\n"
            ">MikeThelen: EIIJOPT D6 .O.IE +17 61\n"
        )
        t1_shared = TurnAnalysis(
            turn_number=2,
            player="MikeThelen",
            rack="ACEEMNT",
            tiles_in_bag=81,
            phase="Early",
            played_move="E5 CEM(E)NTA",
            played_score=44,
            optimal_move="7A CEMENTA",
            optimal_score=77,
            was_optimal=False,
            win_prob_loss=0.11,
            mistake_size="LARGE",
        )
        t2_macondo = TurnAnalysis(
            turn_number=4,
            player="MikeThelen",
            rack="EIIJOPT",
            tiles_in_bag=71,
            phase="Early",
            played_move="D6 (D)O(W)IE",
            played_score=17,
            optimal_move="I7 JOE",
            optimal_score=29,
            was_optimal=False,
            win_prob_loss=0.045,
            mistake_size="MEDIUM",
        )
        t2_magpie = TurnAnalysis(
            turn_number=4,
            player="MikeThelen",
            rack="EIIJOPT",
            tiles_in_bag=71,
            phase="Early",
            played_move="D6 (D)O(W)IE",
            played_score=17,
            optimal_move="I7 POI",
            optimal_score=19,
            was_optimal=False,
            win_prob_loss=0.053,
            mistake_size="MEDIUM",
        )
        mac_analysis = GameAnalysis(
            turns=(t1_shared, t2_macondo),
            summaries=(PlayerSummary(player="MikeThelen", turns_played=2),),
            analyzer_version="v0.15",
        )
        mag_analysis = GameAnalysis(
            turns=(t1_shared, t2_magpie),
            summaries=(PlayerSummary(player="MikeThelen", turns_played=2),),
            analyzer_version="MAGPIE",
        )
        display_turns = {2: 1, 4: 2}

        with tempfile.TemporaryDirectory() as tmp:
            boards_dir = Path(tmp) / "boards"
            mac_final, mac_turns = generate_game_board_svgs(
                game, mac_analysis, boards_dir, display_turns=display_turns
            )
            mag_final, mag_turns = generate_game_board_svgs(
                game, mag_analysis, boards_dir, display_turns=display_turns
            )
            self.assertEqual(mac_final, "./boards/final.svg")
            self.assertEqual(mag_final, "./boards/final.svg")
            # Turn 1 agrees -> identical SVG path!
            self.assertEqual(mac_turns[2], "./boards/turn-01-7A-CEMENTA.svg")
            self.assertEqual(mag_turns[2], "./boards/turn-01-7A-CEMENTA.svg")
            # Turn 2 disagrees -> distinct SVG paths!
            self.assertEqual(mac_turns[4], "./boards/turn-02-I7-JOE.svg")
            self.assertEqual(mag_turns[4], "./boards/turn-02-I7-POI.svg")
            # Exactly 4 SVG files on disk: final + turn-01 + 2 turn-02 variants.
            self.assertEqual(len(list(boards_dir.glob("*.svg"))), 4)

            md = render_coaching_markdown(
                mac_analysis,
                game=game,
                coaching=CoachingNarrative(
                    high_level_summary="Test summary.",
                    turn_notes={2: "Missed CEMENTA.", 4: "Missed JOE."},
                ),
                final_board_svg=mac_final,
                turn_board_svgs=mac_turns,
            )
            self.assertIn("## Final Board", md)
            self.assertIn("![Final Board](./boards/final.svg)", md)
            self.assertIn("<details>", md)
            self.assertIn("![Turn 1 Board: 7A CEMENTA](./boards/turn-01-7A-CEMENTA.svg)", md)

    def test_score_header_pills_and_player_ordering(self) -> None:
        """Verify score header renders left/right pills and green/red/gray centered spread pills."""
        board = Board()
        pos_svg = render_board_svg(board, score_header=("Mike Thelen", 413, "Barb Floyd", 209))
        self.assertIn(">413</text>", pos_svg)
        self.assertIn(">Mike Thelen</text>", pos_svg)
        self.assertIn('fill="#2E7D32"', pos_svg)
        self.assertIn(">+204</text>", pos_svg)
        self.assertIn(">Barb Floyd</text>", pos_svg)
        self.assertIn(">209</text>", pos_svg)

        neg_svg = render_board_svg(board, score_header=("Mike Thelen", 100, "Barb Floyd", 142))
        self.assertIn('fill="#C0392B"', neg_svg)
        self.assertIn(">-42</text>", neg_svg)

        tied_svg = render_board_svg(board, score_header=("Mike Thelen", 200, "Barb Floyd", 200))
        self.assertIn('fill="#7A7A8C"', tied_svg)
        self.assertIn(">Tied</text>", tied_svg)

    def test_heatmap_charcoal_dots_and_severity_tile_palettes(self) -> None:
        """Verify charcoal heatmap dots with white halo and severity-coded tile colors render cleanly."""
        board = Board()
        board.apply_placement(Placement(7, 7, Direction.ACROSS, "CAT"))
        heat = [[0.0] * 15 for _ in range(15)]
        heat[0][0] = 0.9  # Empty 3W square -> should render a charcoal dot.
        heat[7][7] = 1.0  # Occupied square -> should NOT render a dot.
        heat[0][1] = 0.05  # Below threshold -> should NOT render a dot.
        svg = render_board_svg(
            board,
            highlight_coords={(7, 7), (7, 8), (7, 9)},
            highlight_severity="MEDIUM",
            optimal_label="8H CAT (10)",
            optimal_prefix="Played (Medium)",
            heatmap=heat,
        )
        self.assertIn('fill="#EA580C"', svg)
        self.assertIn("Played (Medium): 8H CAT (10)", svg)
        self.assertIn('fill="#1E293B"', svg)
        self.assertIn('stroke="#FFFFFF"', svg)
        self.assertIn("Opp Ply-1 Heat", svg)

        # Verify 3-ply Style B concentric circles (Opp1 / You2 purple / Opp3) at 0.10 threshold.
        h0 = [[0.0] * 15 for _ in range(15)]
        h1 = [[0.0] * 15 for _ in range(15)]
        h2 = [[0.0] * 15 for _ in range(15)]
        h0[0][0] = 0.8
        h1[0][1] = 0.5
        h2[0][2] = 0.12  # Above 0.10 threshold -> should render Opp3 ring.
        svg3 = render_board_svg(
            board,
            highlight_coords={(7, 7), (7, 8), (7, 9)},
            highlight_severity="OPTIMAL",
            optimal_label="8H CAT (10)",
            heatmaps_by_ply=(h0, h1, h2),
        )
        self.assertIn('fill="#1E8E3E"', svg3)
        self.assertIn('fill="#0F172A"', svg3)
        self.assertIn('fill="#7E22CE"', svg3)
        self.assertIn('fill="#475569"', svg3)
        self.assertIn(">Opp1</text>", svg3)
        self.assertIn(">You2</text>", svg3)
        self.assertIn(">Opp3</text>", svg3)

    def test_5col_sim_metrics_card_deltas_and_optimal_overlays(self) -> None:
        """Verify 2-row 5-column Sim Metrics Card deltas and dotted green optimal overlays."""
        played = MoveSimStats(
            move="E10 (R)HO",
            score=25,
            leave_value=7.6,
            sim_win_pct=70.0,
            sim_equity=10.0,
            opp_mean_score=44.4,
            opp_bingo_pct=15.3,
            your_mean_score=44.8,
            your_bingo_pct=17.1,
        )
        opt = MoveSimStats(
            move="M11 (KI)LO",
            score=16,
            leave_value=9.1,
            sim_win_pct=71.0,
            sim_equity=12.0,
            opp_mean_score=41.3,
            opp_bingo_pct=17.6,
            your_mean_score=43.3,
            your_bingo_pct=19.5,
        )
        card = build_sim_metrics_card(played, [opt], leave_str="LNOSU")
        self.assertIsNotNone(card)
        assert card is not None
        self.assertEqual(card.score_refs, (16.0,))
        self.assertEqual(card.leave_refs, (9.1,))
        self.assertEqual(card.opp_score_refs, (41.3,))
        self.assertEqual(card.opp_bingo_refs, (17.6,))

        # Single-engine comparison renders neutral raw values plus colored signed deltas.
        svg = render_board_svg(
            Board(),
            optimal_label="E10 (R)HO",
            optimal_prefix="Played (Small)",
            sim_metrics_card=card,
            score_header=("Mike Thelen", 123, "Barb Floyd", 76),
        )
        self.assertIn(">SCORE</text>", svg)
        self.assertIn(">LEAVE</text>", svg)
        self.assertIn("LNOSU", svg)
        self.assertIn("+7.6", svg)
        self.assertIn('fill="#1E8E3E">+9</tspan>', svg)
        self.assertIn('fill="#B91C1C">-1.5</tspan>', svg)
        self.assertIn('fill="#B91C1C">+3.1</tspan>', svg)
        self.assertIn('fill="#1E8E3E">-2.3%</tspan>', svg)
        self.assertIn('font-size="22"', svg)

        # Dual-engine disagreement renders dual colored deltas and consistent left/right green badges.
        opt2 = MoveSimStats(
            move="ALT",
            score=30,
            leave_value=5.0,
            sim_win_pct=72.5,
            sim_equity=13.5,
            opp_mean_score=40.0,
        )
        card_dual = build_sim_metrics_card(played, [opt, opt2], leave_str="LNOSU")
        assert card_dual is not None
        self.assertEqual(card_dual.score_refs, (16.0, 30.0))

        svg_dual = render_board_svg(
            Board(),
            optimal_label="13B AERIE",
            optimal_prefix="Played (Medium)",
            sim_metrics_card=card_dual,
            optimal_overlays=[
                {(13, 8): "A", (14, 8): "I"},
                {(14, 8): "A", (14, 9): "I"},
            ],
            optimal_overlay_legend="Macondo: I14 AI / MAGPIE: 15H (T)AIRA",
        )
        self.assertIn(
            '<tspan fill="#1E8E3E">+9</tspan><tspan fill="#888899">/</tspan><tspan fill="#B91C1C">-5</tspan>',
            svg_dual,
        )
        self.assertIn("Macondo: I14 AI / MAGPIE: 15H (T)AIRA", svg_dual)
        self.assertIn('stroke="#1E8E3E" stroke-width="1.7" stroke-dasharray="2.5,1.8"', svg_dual)
        # Verify both tiles of Engine 0 (I14='A' and I15='I') use left badges (x=268.0),
        # while both tiles of Engine 1 (I15='A' at x=283.0 and J15='I' at x=313.0) use right badges.
        self.assertIn('x="268.0" y="416.0" width="11.0" height="11.0" rx="2.2" fill="#1E8E3E"', svg_dual)
        self.assertIn('x="268.0" y="446.0" width="11.0" height="11.0" rx="2.2" fill="#1E8E3E"', svg_dual)
        self.assertIn('x="283.0" y="446.0" width="11.0" height="11.0" rx="2.2" fill="#1E8E3E"', svg_dual)
        self.assertIn('x="313.0" y="446.0" width="11.0" height="11.0" rx="2.2" fill="#1E8E3E"', svg_dual)


if __name__ == "__main__":
    unittest.main()
