"""Unit tests for dual-engine report combination and unified Markdown rendering."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Dict
import unittest

from scrabble_analysis.combine import (
    combine_game_directory,
    parse_engine_markdown,
    severity_emoji,
)

SAMPLE_GCG = """#character-encoding UTF-8
#lexicon CSW24
#player1 MikeThelen Mike Thelen
#player2 BarbFloyd Barb Floyd
>MikeThelen: ADEIQRU 8D QUERIDA +104 104
>BarbFloyd: AAEINRT 9C TINA +20 20
>MikeThelen: ?AEILNS I6 .L. +5 109
>BarbFloyd: AEIMNOS 10A MESA +20 40
"""

SAMPLE_MACONDO_MD = """# Scrabble Game Analysis: Mike Thelen vs. Barb Floyd

- **Final Score:** Mike Thelen 109 – Barb Floyd 40
- **Lexicon:** `CSW24`
- **Engine:** Macondo `v1.0.2-10-gdefa396b`

## Engine Summary

| Player | Turns | Optimal | Avg Win% Loss | Mistakes (S/M/L) | Mistake Index | Est. ELO | Available Bingos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MikeThelen | 2 | 1 | 2.5% | 0/0/1 | 5.00 | 1600 | 2 |

## Turn-by-Turn Engine Breakdown

| Turn | Player | Phase (Bag) | Rack | Played | Optimal | Loss | Mistake |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| 1 | MikeThelen | Early (86) | `ADEIQRU` | `8D QUERIDA` (104) | `8D QUERIDA` (104) | 0.0% | - |
| 2 | MikeThelen | Middle (17) | `?AEILNS` | `I6 (E)L(D)` (5, lv `?AEINS`) | `7G S(A)LINE` (24, lv `?`) | 5.0% | Large |

---

## High-Level Summary

Macondo summary text.

## Key Mistake Patterns & Top Takeaways

1. Avoid dumping tiles unnecessarily.

## Clock & Time-Trouble Review

No clock times were recorded.

## Turn-by-Turn Coaching Notes

- **Turn 1 (`ADEIQRU` — Optimal):** Played `8D QUERIDA` (104) vs. Optimal `8D QUERIDA` (104). Clean opening bingo.
- **Turn 2 (`?AEILNS` — Large (5.0%, -36.2 eq)):** Played `I6 (E)L(D)` (5) vs. Optimal `7G S(A)LINE` (24). Large mistake dropping equity.
"""

SAMPLE_MAGPIE_MD = """# Scrabble Game Analysis: Mike Thelen vs. Barb Floyd

- **Final Score:** Mike Thelen 109 – Barb Floyd 40
- **Lexicon:** `CSW24`
- **Engine:** `MAGPIE`

## Engine Summary

| Player | Turns | Optimal | Avg Win% Loss | Mistakes (S/M/L) | Mistake Index | Est. ELO | Available Bingos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MikeThelen | 2 | 2 | 0.0% | 0/0/0 | 0.00 | - | - |

## Turn-by-Turn Engine Breakdown

| Turn | Player | Phase (Bag) | Rack | Played | Optimal | Loss | Mistake |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| 1 | MikeThelen | Early (86) | `ADEIQRU` | `8D QUERIDA` (104) | `8D QUERIDA` (104) | 0.0% | - |
| 2 | MikeThelen | Middle (17) | `?AEILNS` | `I6 (E)L(D)` (5) | `10F (R)EALISm` (64) | 0.0% | - |

---

## High-Level Summary

MAGPIE summary text.

## Key Mistake Patterns & Top Takeaways

1. Solid control.

## Clock & Time-Trouble Review

No clock times were recorded.

## Turn-by-Turn Coaching Notes

- **Turn 1 (`ADEIQRU` — Optimal):** Played `8D QUERIDA` (104) vs. Optimal `8D QUERIDA` (104). Optimal opener.
- **Turn 2 (`?AEILNS` — Optimal):** Played `I6 (E)L(D)` (5) vs. Optimal `10F (R)EALISm` (64). Win probability unaffected.
"""


class _FakeGeminiClient:
    """Stub Gemini client that returns deterministic unified coaching JSON for testing."""

    def generate_json_from_text(
        self,
        prompt: str,
        schema: Dict[str, Any],
        *,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        return {
            "high_level_summary": "Unified summary combining Macondo and MAGPIE.",
            "key_takeaways": ["Keep balanced leaves when holding a blank."],
            "clock_review": "No clock times were recorded.",
            "turn_notes": [
                {"turn": 1, "note": "Both engines agree 8D QUERIDA is optimal."},
                {
                    "turn": 2,
                    "note": "Macondo flags 7G S(A)LINE as a large miss while MAGPIE favors 10F (R)EALISm.",
                },
            ],
        }


class CombineTests(unittest.TestCase):
    """Tests for parsing individual reports and combining them into analysis.md."""

    def test_severity_emoji_mapping(self) -> None:
        """Verify emoji mapping for every mistake severity tier."""
        self.assertEqual(severity_emoji("OPTIMAL"), "✅")
        self.assertEqual(severity_emoji("SMALL"), "🟡")
        self.assertEqual(severity_emoji("SUBOPTIMAL"), "🟡")
        self.assertEqual(severity_emoji("MEDIUM"), "🟠")
        self.assertEqual(severity_emoji("LARGE"), "❌")

    def test_parse_engine_markdown(self) -> None:
        """Verify parsing of Engine Summary, Turn Breakdown, and equity deltas from Markdown."""
        mac = parse_engine_markdown(SAMPLE_MACONDO_MD, engine_key="macondo")
        self.assertEqual(mac.engine_label, "Macondo")
        self.assertEqual(len(mac.summaries), 1)
        self.assertEqual(mac.summaries[0].est_elo, "1600")
        self.assertEqual(len(mac.turns), 2)
        self.assertTrue(mac.turns[0].was_optimal)
        self.assertEqual(mac.turns[1].severity, "LARGE")
        self.assertEqual(mac.turns[1].equity_delta, "-36.2 eq")
        self.assertEqual(mac.turns[1].played_leave, "?AEINS")
        self.assertEqual(mac.turns[1].optimal_leave, "?")

    def test_combine_game_directory_disagreement_svgs_and_bullets(self) -> None:
        """Verify combined analysis.md links both engine reports, uses emojis/bullets, and creates both SVGs on disagreement."""
        with tempfile.TemporaryDirectory() as tmp:
            game_dir = Path(tmp) / "01-MikeThelen-BarbFloyd"
            analysis_dir = game_dir / "analysis"
            analysis_dir.mkdir(parents=True)
            (game_dir / "game.gcg").write_text(SAMPLE_GCG, encoding="utf-8")
            (analysis_dir / "macondo.md").write_text(SAMPLE_MACONDO_MD, encoding="utf-8")
            (analysis_dir / "magpie.md").write_text(SAMPLE_MAGPIE_MD, encoding="utf-8")

            out_path = combine_game_directory(
                game_dir,
                client=_FakeGeminiClient(),  # type: ignore[arg-type]
                generate_boards=True,
                deep_analysis=False,
            )
            self.assertEqual(out_path, game_dir / "analysis.md")
            content = out_path.read_text(encoding="utf-8")

            # Verify individual report links and 2-row Engine Summary table.
            self.assertIn("[Macondo (`v1.0.2-10-gdefa396b`)](./analysis/macondo.md)", content)
            self.assertIn("[MAGPIE](./analysis/magpie.md)", content)
            self.assertIn("| Macondo | MikeThelen |", content)
            self.assertIn("| MAGPIE | MikeThelen |", content)

            # Verify emoji badges and bulleted coaching format.
            self.assertIn("✅ Optimal", content)
            self.assertIn("❌ Large", content)
            self.assertIn("- **Played:** `8D QUERIDA` (104) — ✅ Optimal", content)
            self.assertIn("- **Optimal:** `8D QUERIDA` (104)", content)
            self.assertIn("- **Optimal (Macondo):** `7G S(A)LINE` (24, lv `?`)", content)
            self.assertIn("- **Optimal (MAGPIE):** `10F (R)EALISm` (64)", content)
            self.assertIn("- **Coaching:** Macondo flags 7G S(A)LINE", content)

            # Verify all-turn Played (severity-colored), Optimal (green), and spoiler-free position SVGs exist.
            self.assertTrue((game_dir / "boards" / "final.svg").exists())
            self.assertTrue((game_dir / "boards" / "turn-01-position.svg").exists())
            self.assertTrue((game_dir / "boards" / "turn-01-8D-QUERIDA.svg").exists())
            self.assertTrue((game_dir / "boards" / "turn-02-position.svg").exists())
            self.assertTrue((game_dir / "boards" / "turn-02-played-I6-ELD.svg").exists())
            self.assertTrue((game_dir / "boards" / "turn-02-7G-SALINE.svg").exists())
            self.assertTrue((game_dir / "boards" / "turn-02-10F-REALISm.svg").exists())
            self.assertIn("[Shareable position (no moves shown)](./boards/turn-01-position.svg)", content)
            self.assertIn("[Shareable position (no moves shown)](./boards/turn-02-position.svg)", content)
            self.assertIn("![Turn 1 Board: 8D QUERIDA](./boards/turn-01-8D-QUERIDA.svg)", content)
            self.assertIn("![Turn 2 Board (Played (Large)): I6 (E)L(D)](./boards/turn-02-played-I6-ELD.svg)", content)
            self.assertIn("![Turn 2 Board (Macondo Optimal): 7G S(A)LINE](./boards/turn-02-7G-SALINE.svg)", content)
            self.assertIn("![Turn 2 Board (MAGPIE Optimal): 10F (R)EALISm](./boards/turn-02-10F-REALISm.svg)", content)
            # Optimal turn SVG uses green tiles (#1E8E3E); Large Played SVG uses red tiles (#DC2626).
            t1_svg = (game_dir / "boards" / "turn-01-8D-QUERIDA.svg").read_text(encoding="utf-8")
            self.assertIn("#1E8E3E", t1_svg)
            t2_played_svg = (game_dir / "boards" / "turn-02-played-I6-ELD.svg").read_text(encoding="utf-8")
            self.assertIn("#DC2626", t2_played_svg)
            # Spoiler-free position SVG should not contain move highlights or legend.
            pos2_svg = (game_dir / "boards" / "turn-02-position.svg").read_text(encoding="utf-8")
            self.assertNotIn("Optimal:", pos2_svg)
            self.assertNotIn("#1E8E3E", pos2_svg)


if __name__ == "__main__":
    unittest.main()
