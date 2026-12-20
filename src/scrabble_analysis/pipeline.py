"""End-to-end pipeline converting scoresheet PDFs and images into validated .gcg files."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from scrabble_analysis.extract import (
    DEFAULT_GEMINI_MODEL,
    ExtractedGameSheet,
    ExtractedRow,
    ExtractedSideMove,
    GeminiClient,
    TournamentScorecard,
    classify_page,
    extract_game_sheet,
    extract_scorecard,
    load_known_opponents,
    normalize_nick,
    parse_game_sheet_json,
    parse_scorecard_json,
    repair_side_move,
    resolve_known_opponent,
    sheet_to_observed_turns,
)
from scrabble_analysis.gcg import GcgGame, write_gcg
from scrabble_analysis.lexicon import load_lexicon
from scrabble_analysis.magpie import find_magpie_binary, validate_gcg_with_magpie
from scrabble_analysis.pdf import crop_scoresheet_row_band, prepare_input_images
from scrabble_analysis.racks import (
    check_rack_continuity,
    reconcile_game_racks,
    repair_sheet_ocr_with_lexicon,
)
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
    review_path: Optional[Path] = None


@dataclass
class PipelineResult:
    """Aggregate result for a single image or multi-page tournament PDF."""

    input_path: Path
    output_dir: Path
    scorecard: Optional[TournamentScorecard] = None
    pages: List[PageConversionResult] = field(default_factory=list)


def _write_review_bundle(
    review_dir: Path,
    *,
    stem: str,
    sheet: ExtractedGameSheet,
    json_path: Path,
    recon: ReconstructResult,
    warnings: Sequence[str],
    image_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Path:
    """Write a structured review bundle and row crop for a stalled game to aid visual inspection."""
    review_dir.mkdir(parents=True, exist_ok=True)
    located = (
        _locate_turn_row(sheet, recon.failed_turn_index)
        if recon.failed_turn_index is not None
        else None
    )
    row_num: Optional[int] = None
    side: Optional[str] = None
    failed_move_dict: Optional[dict] = None
    crop_path: Optional[Path] = None
    if located is not None:
        row_num, side, bad_move = located
        failed_move_dict = {
            "action": bad_move.action,
            "rack": bad_move.rack,
            "word": bad_move.word,
            "score": bad_move.score,
            "cumulative": bad_move.cumulative,
            "is_phony_withdrawn": bad_move.is_phony_withdrawn,
        }
        if image_path is not None and image_path.exists():
            crop_dest = review_dir / f"{stem}_row_{row_num:02d}_crop{image_path.suffix or '.jpg'}"
            crop_path = crop_scoresheet_row_band(image_path, row_num, crop_dest)

    target_out = str(out_dir or review_dir.parent)
    bundle = {
        "round_number": sheet.round_number,
        "opponent_name": sheet.opponent_name,
        "went_first": sheet.went_first,
        "json_path": str(json_path),
        "page_image": str(image_path) if image_path is not None else None,
        "row_crop_image": str(crop_path) if crop_path is not None else None,
        "failed_turn_index": recon.failed_turn_index,
        "failed_row_number": row_num,
        "failed_side": side,
        "failed_move": failed_move_dict,
        "diagnostics": list(recon.diagnostics),
        "warnings": list(warnings),
        "reconstruct_command": (
            f"PYTHONPATH=src python3 -m scrabble_analysis.cli reconstruct "
            f"{json_path} --out {target_out}"
        ),
    }
    bundle_path = review_dir / f"{stem}_review.json"
    bundle_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle_path


def _merge_scorecards(
    existing: Optional[TournamentScorecard],
    incoming: TournamentScorecard,
) -> TournamentScorecard:
    """Merge rounds from multi-page tournament scorecards, deduplicating by round number."""
    if existing is None:
        return incoming
    by_round = {r.round_number: r for r in existing.rounds}
    for r in incoming.rounds:
        by_round[r.round_number] = r
    merged_rounds = tuple(by_round[num] for num in sorted(by_round))
    return TournamentScorecard(
        event=existing.event or incoming.event,
        player_name=existing.player_name or incoming.player_name,
        lexicon=existing.lexicon or incoming.lexicon,
        rounds=merged_rounds,
    )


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
    player_name: Optional[str] = None,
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

    player_override = (
        player_name
        or (scorecard.player_name if scorecard and scorecard.player_name else None)
    )
    opponent_override = (
        round_meta.opponent_name if round_meta and round_meta.opponent_name else None
    )
    if opponent_override is None and sheet.opponent_name:
        known = load_known_opponents()
        resolved = resolve_known_opponent(sheet.opponent_name, known)
        if resolved != sheet.opponent_name:
            warnings.append(
                f"Matched handwritten opponent {sheet.opponent_name!r} to known opponent {resolved!r}."
            )
            opponent_override = resolved
    lexicon_name = _infer_lexicon(sheet, scorecard, default_lexicon)
    resolved_lexicon = (
        lexicon_words if lexicon_words is not None else load_lexicon(lexicon_name)
    )
    lexicon_set = (
        resolved_lexicon
        if isinstance(resolved_lexicon, frozenset)
        else (
            frozenset(w.strip().upper() for w in resolved_lexicon if w.strip())
            if resolved_lexicon is not None
            else None
        )
    )
    sheet, ocr_notes = repair_sheet_ocr_with_lexicon(sheet, lexicon=lexicon_set)
    warnings.extend(ocr_notes)

    (
        p1_nick,
        p1_name,
        p2_nick,
        p2_name,
        turns_known_blanks,
        final_board,
        board_complete,
    ) = sheet_to_observed_turns(
        sheet,
        player_name_override=player_override,
        opponent_name_override=opponent_override,
        blanks_known=True,
    )
    _, _, _, _, turns_inferred_blanks, _, _ = sheet_to_observed_turns(
        sheet,
        player_name_override=player_override,
        opponent_name_override=opponent_override,
        blanks_known=False,
    )

    # Attempt reconstruction from strictest board constraint to move-list and blank-inference fallbacks.
    attempts = []
    if final_board is not None and board_complete:
        attempts.append(("complete_board", final_board, True, turns_known_blanks))
        attempts.append(("partial_board", final_board, False, turns_known_blanks))
    elif final_board is not None:
        attempts.append(("partial_board", final_board, False, turns_known_blanks))
    attempts.append(("moves_only", None, False, turns_known_blanks))
    if final_board is not None:
        attempts.append(("partial_board_infer_blanks", final_board, False, turns_inferred_blanks))
    attempts.append(("moves_only_infer_blanks", None, False, turns_inferred_blanks))

    last_result: Optional[ReconstructResult] = None
    for mode, board_arg, complete_arg, turns_arg in attempts:
        # Use a tighter node budget on blank-inference fallbacks so OCR typos fail fast.
        node_budget = min(max_nodes, 5_000) if "infer_blanks" in mode else min(max_nodes, 15_000)
        res = reconstruct_game(
            p1_nick,
            p1_name,
            p2_nick,
            p2_name,
            turns_arg,
            lexicon_name=lexicon_name,
            lexicon_words=resolved_lexicon,
            final_board=board_arg,
            final_board_complete=complete_arg,
            max_solutions=2,
            max_nodes=node_budget,
        )
        last_result = res
        if res.success:
            game = res.games[0]
            # Auto-repair single-letter unplayed rack ambiguities using turn-to-turn continuity.
            player_nick = normalize_nick(player_override or sheet.player_name or "Player")
            rack_repairs = reconcile_game_racks(game, player=player_nick)
            warnings.extend(rack_repairs)
            remaining_rack_issues = check_rack_continuity(game, player=player_nick)
            warnings.extend(remaining_rack_issues)

            if mode != attempts[0][0]:
                warnings.append(
                    f"Fell back to {mode} reconstruction because stricter board-grid constraints failed."
                )
            if not res.is_unique:
                warnings.append(
                    "Multiple valid coordinate placements matched; verify ambiguous turns."
                )
            if round_meta is not None:
                final_scores = {p1_nick: 0, p2_nick: 0}
                for ev in game.events:
                    final_scores[ev.player] = ev.cumulative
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


def _locate_turn_row(
    sheet: ExtractedGameSheet,
    failed_turn_index: int,
) -> Optional[tuple[int, str, ExtractedSideMove]]:
    """Map a solver turn index back to (row_number, side, ExtractedSideMove)."""
    staggered_second = (
        not sheet.went_first
        and len(sheet.rows) > 0
        and sheet.rows[0].player_move is None
    )
    turn_idx = 0
    running = {"player": 0, "opponent": 0}
    for row in sheet.rows:
        order = (
            (("player", row.player_move), ("opponent", row.opponent_move))
            if (sheet.went_first or staggered_second)
            else (("opponent", row.opponent_move), ("player", row.player_move))
        )
        for side, move in order:
            if move is None:
                continue
            if turn_idx == failed_turn_index:
                return row.row_number, side, move
            turn_idx += 1
            if move.action == "play":
                bonus = move.challenge_bonus
                if not move.is_phony_withdrawn and move.cumulative is not None:
                    diff = move.cumulative - (running[side] + move.score)
                    if diff == 5:
                        bonus = 5
                    elif diff == 0:
                        bonus = 0
                if move.is_phony_withdrawn:
                    if turn_idx == failed_turn_index:
                        return row.row_number, side, move
                    turn_idx += 1
                elif bonus:
                    if turn_idx == failed_turn_index:
                        return row.row_number, side, move
                    turn_idx += 1
                    running[side] += move.score + bonus
                else:
                    running[side] += move.score
    return None


def _patch_sheet_move(
    sheet: ExtractedGameSheet,
    row_number: int,
    side: str,
    new_move: ExtractedSideMove,
) -> ExtractedGameSheet:
    """Return a copy of sheet with a single row's player or opponent move replaced."""
    new_rows = []
    for row in sheet.rows:
        if row.row_number == row_number:
            if side == "player":
                new_rows.append(
                    ExtractedRow(
                        row_number=row.row_number,
                        player_move=new_move,
                        opponent_move=row.opponent_move,
                    )
                )
            else:
                new_rows.append(
                    ExtractedRow(
                        row_number=row.row_number,
                        player_move=row.player_move,
                        opponent_move=new_move,
                    )
                )
        else:
            new_rows.append(row)
    return ExtractedGameSheet(
        went_first=sheet.went_first,
        player_name=sheet.player_name,
        opponent_name=sheet.opponent_name,
        event=sheet.event,
        round_number=sheet.round_number,
        date=sheet.date,
        lexicon=sheet.lexicon,
        rows=tuple(new_rows),
        unplayed_tiles=sheet.unplayed_tiles,
        unplayed_bonus_to=sheet.unplayed_bonus_to,
        unplayed_bonus_score=sheet.unplayed_bonus_score,
        overtime_player=sheet.overtime_player,
        overtime_opponent=sheet.overtime_opponent,
        total_player=sheet.total_player,
        total_opponent=sheet.total_opponent,
        board_grid_status=sheet.board_grid_status,
        board_grid=sheet.board_grid,
        raw_json=sheet.raw_json,
    )


def _check_magpie_warnings(gcg_path: Path) -> List[str]:
    """Run strict MAGPIE load validation on a newly written .gcg file when MAGPIE is available."""
    if find_magpie_binary() is None:
        return []
    try:
        errors = validate_gcg_with_magpie(gcg_path)
    except Exception as exc:
        return [f"MAGPIE validation skipped: {exc}"]
    return [f"MAGPIE strict validation: {err}" for err in errors]


def reconstruct_from_json(
    sheet_json_path: Path,
    output_path: Path,
    *,
    scorecard_json_path: Optional[Path] = None,
    player_name: Optional[str] = None,
    default_lexicon: str = "NWL23",
    lexicon_words: Optional[Iterable[str]] = None,
    image_path: Optional[Path] = None,
    repair_client: Optional[GeminiClient] = None,
    max_repairs: int = 3,
) -> PageConversionResult:
    """Reconstruct a .gcg file directly from an extracted scoresheet JSON file."""
    sheet_json_path = Path(sheet_json_path)
    output_path = Path(output_path)

    raw_sheet = json.loads(sheet_json_path.read_text(encoding="utf-8"))
    sheet = parse_game_sheet_json(raw_sheet)

    scorecard: Optional[TournamentScorecard] = None
    if scorecard_json_path is not None:
        raw_sc = json.loads(Path(scorecard_json_path).read_text(encoding="utf-8"))
        scorecard = parse_scorecard_json(raw_sc)
    else:
        # Auto-discover and merge any sibling scorecard JSON files alongside the sheet.
        for sc_path in sorted(sheet_json_path.parent.glob("*_scorecard.json")):
            raw_sc = json.loads(sc_path.read_text(encoding="utf-8"))
            scorecard = _merge_scorecards(scorecard, parse_scorecard_json(raw_sc))

    recon, mode, warnings = _reconstruct_with_fallbacks(
        sheet,
        scorecard=scorecard,
        player_name=player_name,
        default_lexicon=default_lexicon,
        lexicon_words=lexicon_words,
    )

    if image_path is not None and repair_client is not None:
        for _ in range(max_repairs):
            if recon.success or recon.failed_turn_index is None:
                break
            located = _locate_turn_row(sheet, recon.failed_turn_index)
            if located is None:
                break
            row_num, side, bad_move = located
            reason = "; ".join(recon.diagnostics) or "Placement did not match board or rack."
            repaired = repair_side_move(
                image_path,
                repair_client,
                row_number=row_num,
                side=side,
                current_move=bad_move,
                reason=reason,
            )
            if repaired == bad_move:
                break
            sheet = _patch_sheet_move(sheet, row_num, side, repaired)
            warnings.append(
                f"Auto-repaired Row {row_num} ({side}): {bad_move.word!r} -> {repaired.word!r}."
            )
            recon, mode, new_warnings = _reconstruct_with_fallbacks(
                sheet,
                scorecard=scorecard,
                player_name=player_name,
                default_lexicon=default_lexicon,
                lexicon_words=lexicon_words,
            )
            warnings.extend(new_warnings)

    gcg_path: Optional[Path] = None
    game: Optional[GcgGame] = None
    review_path: Optional[Path] = None
    if recon.success:
        game = recon.games[0]
        if output_path.suffix.lower() == ".gcg":
            output_path.parent.mkdir(parents=True, exist_ok=True)
            gcg_path = output_path
        else:
            output_path.mkdir(parents=True, exist_ok=True)
            round_tag = (
                f"round_{sheet.round_number:02d}"
                if sheet.round_number
                else sheet_json_path.stem
            )
            gcg_path = output_path / f"{round_tag}_{game.player1_nick}_vs_{game.player2_nick}.gcg"
        gcg_path.write_text(write_gcg(game), encoding="utf-8")
        warnings.extend(_check_magpie_warnings(gcg_path))
    else:
        if recon.failed_turn_index is not None:
            located = _locate_turn_row(sheet, recon.failed_turn_index)
            if located is not None:
                row_num, side, bad_move = located
                warnings.append(
                    f"Failed near Row {row_num} ({side}): word={bad_move.word!r}, "
                    f"rack={bad_move.rack!r}, score={bad_move.score}, cumulative={bad_move.cumulative}."
                )
        base_out = output_path.parent if output_path.suffix.lower() == ".gcg" else output_path
        review_path = _write_review_bundle(
            base_out / "needs_review",
            stem=sheet_json_path.stem,
            sheet=sheet,
            json_path=sheet_json_path,
            recon=recon,
            warnings=warnings,
            image_path=image_path,
            out_dir=base_out,
        )

    return PageConversionResult(
        page_image=image_path or sheet_json_path,
        page_type="game_scoresheet",
        round_number=sheet.round_number,
        gcg_path=gcg_path,
        json_path=sheet_json_path,
        game=game,
        reconstruction=recon,
        solver_mode=mode,
        warnings=warnings,
        review_path=review_path,
    )


def process_scoresheet_input(
    input_path: Path,
    output_dir: Path,
    *,
    api_key: Optional[str] = None,
    model: str = DEFAULT_GEMINI_MODEL,
    player_name: Optional[str] = None,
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
        if ptype == "tournament_scorecard":
            scorecard = extract_scorecard(img_path, client)
            result.scorecard = _merge_scorecards(result.scorecard, scorecard)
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
            player_name=player_name,
            default_lexicon=default_lexicon,
            lexicon_words=lexicon_words,
        )

        # Run targeted single-turn Gemini repair when deterministic validation pins an OCR error.
        for _ in range(3):
            if recon.success or recon.failed_turn_index is None:
                break
            located = _locate_turn_row(sheet, recon.failed_turn_index)
            if located is None:
                break
            row_num, side, bad_move = located
            reason = "; ".join(recon.diagnostics) or "Placement did not match board or rack."
            repaired = repair_side_move(
                img_path,
                client,
                row_number=row_num,
                side=side,
                current_move=bad_move,
                reason=reason,
            )
            if repaired == bad_move:
                break
            sheet = _patch_sheet_move(sheet, row_num, side, repaired)
            warnings.append(
                f"Auto-repaired Row {row_num} ({side}): {bad_move.word!r} -> {repaired.word!r}."
            )
            recon, mode, new_warnings = _reconstruct_with_fallbacks(
                sheet,
                scorecard=result.scorecard,
                player_name=player_name,
                default_lexicon=default_lexicon,
                lexicon_words=lexicon_words,
            )
            warnings.extend(new_warnings)

        gcg_path: Optional[Path] = None
        game: Optional[GcgGame] = None
        review_path: Optional[Path] = None
        if recon.success:
            game = recon.games[0]
            round_tag = f"round_{sheet.round_number:02d}" if sheet.round_number else img_path.stem
            gcg_name = f"{round_tag}_{game.player1_nick}_vs_{game.player2_nick}.gcg"
            gcg_path = output_dir / gcg_name
            gcg_path.write_text(write_gcg(game), encoding="utf-8")
            warnings.extend(_check_magpie_warnings(gcg_path))
        else:
            review_path = _write_review_bundle(
                output_dir / "needs_review",
                stem=img_path.stem,
                sheet=sheet,
                json_path=json_path,
                recon=recon,
                warnings=warnings,
                image_path=img_path,
                out_dir=output_dir,
            )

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
                review_path=review_path,
            )
        )

    return result
