"""End-to-end pipeline converting scoresheet PDFs and images into validated .gcg files."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from scrabble_analysis.extract import (
    DEFAULT_GEMINI_MODEL,
    ExtractedGameSheet,
    GeminiClient,
    TournamentScorecard,
    classify_page,
    extract_game_sheet,
    extract_scorecard,
    normalize_nick,
    sheet_to_observed_turns,
)
from scrabble_analysis.gcg import GcgGame, write_gcg
from scrabble_analysis.pdf import prepare_input_images
from scrabble_analysis.solver import ReconstructResult, reconstruct_game


@dataclass
class PageConversionResult:
    """Outcome of extracting and reconstructing a single scoresheet page."""

    page_image: Path
    page_type: str
    round_number: Optional[int] = None
    gcg_path: Optional[Path] = None
    json_path: Optional[Path] = None
    game: Optional[GcgGame] = None
    reconstruction: Optional[ReconstructResult] = None
    solver_mode: str = ""
    warnings: List[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    """Aggregate result for a single image or multi-page tournament PDF."""

    input_path: Path
    output_dir: Path
    scorecard: Optional[TournamentScorecard] = None
    pages: List[PageConversionResult] = field(default_factory=list)


def _infer_lexicon(
    sheet: ExtractedGameSheet,
    scorecard: Optional[TournamentScorecard],
    default_lexicon: str,
) -> str:
    """Choose the best available lexicon from the game sheet, scorecard, or default."""
    for raw in (sheet.lexicon, scorecard.lexicon if scorecard else ""):
        upper = raw.strip().upper()
        if not upper:
            continue
        if "CSW" in upper:
            return "CSW24" if upper == "CSW" else upper
        if "NWL" in upper or "TWL" in upper:
            return "NWL23" if upper in ("NWL", "TWL") else upper
        return upper
    return default_lexicon


def _reconstruct_with_fallbacks(
    sheet: ExtractedGameSheet,
    *,
    scorecard: Optional[TournamentScorecard] = None,
    default_lexicon: str = "NWL23",
    lexicon_words: Optional[Iterable[str]] = None,
    max_nodes: int = 50_000,
) -> tuple[ReconstructResult, str, List[str]]:
    """Run coordinate reconstruction with graceful board-grid fallbacks on OCR noise."""
    warnings: List[str] = []
    round_meta = (
        scorecard.round_by_number(sheet.round_number)
        if scorecard is not None and sheet.round_number is not None
        else None
    )

    player_override = scorecard.player_name if scorecard and scorecard.player_name else None
    opponent_override = (
        round_meta.opponent_name if round_meta and round_meta.opponent_name else None
    )
    lexicon_name = _infer_lexicon(sheet, scorecard, default_lexicon)

    (
        p1_nick,
        p1_name,
        p2_nick,
        p2_name,
        turns,
        final_board,
        board_complete,
    ) = sheet_to_observed_turns(
        sheet,
        player_name_override=player_override,
        opponent_name_override=opponent_override,
    )

    # Attempt reconstruction from strictest board constraint to move-list-only fallback.
    attempts = []
    if final_board is not None and board_complete:
        attempts.append(("complete_board", final_board, True))
        attempts.append(("partial_board", final_board, False))
    elif final_board is not None:
        attempts.append(("partial_board", final_board, False))
    attempts.append(("moves_only", None, False))

    last_result: Optional[ReconstructResult] = None
    for mode, board_arg, complete_arg in attempts:
        res = reconstruct_game(
            p1_nick,
            p1_name,
            p2_nick,
            p2_name,
            turns,
            lexicon_name=lexicon_name,
            lexicon_words=lexicon_words,
            final_board=board_arg,
            final_board_complete=complete_arg,
            max_solutions=2,
            max_nodes=max_nodes,
        )
        last_result = res
        if res.success:
            if mode != attempts[0][0]:
                warnings.append(
                    f"Fell back to {mode} reconstruction because stricter board-grid constraints failed."
                )
            if not res.is_unique:
                warnings.append(
                    "Multiple valid coordinate placements matched; verify ambiguous turns."
                )
            if round_meta is not None:
                game = res.games[0]
                final_scores = {p1_nick: 0, p2_nick: 0}
                for ev in game.events:
                    final_scores[ev.player] = ev.cumulative
                player_nick = normalize_nick(player_override or sheet.player_name or "Player")
                opp_nick = normalize_nick(opponent_override or sheet.opponent_name or "Opponent")
                if (
                    final_scores.get(player_nick) != round_meta.player_score
                    or final_scores.get(opp_nick) != round_meta.opponent_score
                ):
                    warnings.append(
                        f"Final scores {final_scores} differ from tournament scorecard "
                        f"({round_meta.player_score}-{round_meta.opponent_score})."
                    )
            return res, mode, warnings

    assert last_result is not None
    return last_result, attempts[-1][0], warnings


def process_scoresheet_input(
    input_path: Path,
    output_dir: Path,
    *,
    api_key: Optional[str] = None,
    model: str = DEFAULT_GEMINI_MODEL,
    default_lexicon: str = "NWL23",
    lexicon_words: Optional[Iterable[str]] = None,
    dpi: int = 150,
    pages: Optional[Sequence[int]] = None,
    skip_classify: bool = False,
) -> PipelineResult:
    """Extract and reconstruct all games from a scoresheet image or multi-page PDF."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rendered_dir = output_dir / "pages"
    raw_dir = output_dir / "extracted_json"
    raw_dir.mkdir(parents=True, exist_ok=True)

    client = GeminiClient(api_key=api_key, model=model)
    image_paths = prepare_input_images(input_path, rendered_dir, dpi=dpi, pages=pages)
    result = PipelineResult(input_path=input_path, output_dir=output_dir)

    # First pass: classify pages and extract any tournament scorecard cover page.
    page_types: List[tuple[Path, str]] = []
    for img_path in image_paths:
        if skip_classify:
            ptype = "game_scoresheet"
        else:
            ptype = classify_page(img_path, client)
        page_types.append((img_path, ptype))
        if ptype == "tournament_scorecard" and result.scorecard is None:
            scorecard = extract_scorecard(img_path, client)
            result.scorecard = scorecard
            scorecard_json = raw_dir / f"{img_path.stem}_scorecard.json"
            scorecard_json.write_text(
                json.dumps(
                    {
                        "event": scorecard.event,
                        "player_name": scorecard.player_name,
                        "lexicon": scorecard.lexicon,
                        "rounds": [r.__dict__ for r in scorecard.rounds],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            result.pages.append(
                PageConversionResult(
                    page_image=img_path,
                    page_type=ptype,
                    json_path=scorecard_json,
                )
            )

    # Second pass: extract and reconstruct every game scoresheet page.
    for img_path, ptype in page_types:
        if ptype == "tournament_scorecard":
            continue
        if ptype != "game_scoresheet":
            result.pages.append(PageConversionResult(page_image=img_path, page_type=ptype))
            continue

        sheet = extract_game_sheet(img_path, client)
        json_path = raw_dir / f"{img_path.stem}.json"
        json_path.write_text(json.dumps(sheet.raw_json, indent=2) + "\n", encoding="utf-8")

        recon, mode, warnings = _reconstruct_with_fallbacks(
            sheet,
            scorecard=result.scorecard,
            default_lexicon=default_lexicon,
            lexicon_words=lexicon_words,
        )

        gcg_path: Optional[Path] = None
        game: Optional[GcgGame] = None
        if recon.success:
            game = recon.games[0]
            round_tag = f"round_{sheet.round_number:02d}" if sheet.round_number else img_path.stem
            gcg_name = f"{round_tag}_{game.player1_nick}_vs_{game.player2_nick}.gcg"
            gcg_path = output_dir / gcg_name
            gcg_path.write_text(write_gcg(game), encoding="utf-8")

        result.pages.append(
            PageConversionResult(
                page_image=img_path,
                page_type=ptype,
                round_number=sheet.round_number,
                gcg_path=gcg_path,
                json_path=json_path,
                game=game,
                reconstruction=recon,
                solver_mode=mode,
                warnings=warnings,
            )
        )

    return result
