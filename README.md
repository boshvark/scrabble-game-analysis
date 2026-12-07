# scrabble-game-analysis

An end-to-end Scrabble game analysis pipeline that converts scoresheet photographs and PDFs into validated `.gcg` files, runs automated engine analysis with Macondo and/or MAGPIE, and produces turn-by-turn and high-level coaching reports.

## Architecture

1. **Core rules & `.gcg` engine (`board.py`, `gcg.py`):** Standard 15x15 Scrabble board, tile bag, exact scoring (including cross-words, blanks, and bingos), `.gcg` parsing/serialization, and deterministic game replay validation.
2. **Coordinate reconstruction solver (`solver.py`):** Reconstructs board coordinates from coordinate-less scoresheet move lists using exact score, rack, play-through, and optional board-grid constraints.
3. **Visual extraction (planned):** Splits scoresheet PDFs/images and uses the Gemini API to extract structured turn data.
4. **Engine analysis & coaching (planned):** Runs Macondo/MAGPIE on validated `.gcg` files and synthesizes human-readable coaching reports.

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
