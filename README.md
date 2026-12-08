# scrabble-game-analysis

An end-to-end Scrabble game analysis pipeline that converts scoresheet photographs and PDFs into validated `.gcg` files, runs automated engine analysis with Macondo and/or MAGPIE, and produces turn-by-turn and high-level coaching reports.

## Architecture

1. **Core rules & `.gcg` engine (`board.py`, `gcg.py`):** Standard 15x15 Scrabble board, tile bag, exact scoring (including cross-words, blanks, and bingos), `.gcg` parsing/serialization, and deterministic game replay validation.
2. **Coordinate reconstruction solver (`solver.py`):** Reconstructs board coordinates from coordinate-less scoresheet move lists using exact score, rack, play-through, and optional board-grid constraints.
3. **Visual extraction (`pdf.py`, `extract.py`, `pipeline.py`, `cli.py`):** Splits scoresheet PDFs/images, classifies tournament scorecards vs. game sheets, uses the Gemini API for structured JSON transcription, and feeds results into the coordinate solver with board-grid fallbacks.
4. **Engine analysis & coaching (planned):** Runs Macondo/MAGPIE on validated `.gcg` files and synthesizes human-readable coaching reports.

## Usage

Validate existing `.gcg` files:

```bash
PYTHONPATH=src python3 -m scrabble_analysis.cli validate path/to/game.gcg
```

Extract games from a scoresheet PDF or photograph (requires `GEMINI_API_KEY`):

```bash
export GEMINI_API_KEY="your-key-here"
PYTHONPATH=src python3 -m scrabble_analysis.cli extract path/to/tournament.pdf --out ./out --pages 1,2
```

Reconstruct a `.gcg` file directly from an extracted (or manually corrected) JSON file without re-calling Gemini:

```bash
PYTHONPATH=src python3 -m scrabble_analysis.cli reconstruct ./out/extracted_json/page_002.json --out ./out
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
