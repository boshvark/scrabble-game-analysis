"""Command-line interface for scoresheet extraction and .gcg validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from scrabble_analysis.analyze import (
    extract_clock_map_from_sheet_json,
    parse_macondo_json,
    run_macondo_analysis,
)
from scrabble_analysis.coach import (
    _display_turn_numbers,
    annotate_gcg_with_analysis,
    generate_structured_coaching,
    render_coaching_markdown,
)
from scrabble_analysis.combine import DEFAULT_COMBINED_COACH_MODEL, combine_game_directory
from scrabble_analysis.extract import DEFAULT_GEMINI_MODEL, GeminiClient
from scrabble_analysis.gcg import parse_gcg, replay_game, write_gcg
from scrabble_analysis.magpie import (
    find_magpie_binary,
    parse_magpie_report,
    run_magpie_analysis,
    validate_gcg_with_magpie,
)
from scrabble_analysis.pipeline import process_scoresheet_input, reconstruct_from_json
from scrabble_analysis.render_board import generate_game_board_svgs


def _parse_pages(raw: Optional[str]) -> Optional[List[int]]:
    """Parse a comma-separated list or range of 1-based page numbers such as '1,2,4-6'."""
    if not raw:
        return None
    pages: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            pages.extend(range(int(start_s), int(end_s) + 1))
        else:
            pages.append(int(part))
    return pages


def _cmd_validate(args: argparse.Namespace) -> int:
    """Validate one or more .gcg files using deterministic replay and optional MAGPIE strict loading."""
    ok = True
    use_magpie = (not args.no_magpie) and (
        find_magpie_binary(args.magpie_bin) is not None
    )
    for raw_path in args.files:
        path = Path(raw_path)
        try:
            game = parse_gcg(path.read_text(encoding="utf-8"))
            res = replay_game(game)
            magpie_suffix = ""
            if use_magpie:
                magpie_errors = validate_gcg_with_magpie(
                    path,
                    magpie_bin=args.magpie_bin,
                    data_dir=args.magpie_data_dir,
                )
                if magpie_errors:
                    raise RuntimeError("MAGPIE: " + "; ".join(magpie_errors))
                magpie_suffix = ", magpie=ok"
            print(
                f"OK   {path.name}: {res.scores} "
                f"(lexicon={game.lexicon}, tiles={sum(res.final_tile_counts.values())}{magpie_suffix})"
            )
        except Exception as exc:
            ok = False
            print(f"FAIL {path.name}: {exc}", file=sys.stderr)
    return 0 if ok else 1


def _cmd_extract(args: argparse.Namespace) -> int:
    """Extract games from a scoresheet PDF or image and reconstruct .gcg files."""
    pages = _parse_pages(args.pages)
    lexicon_words = None
    if args.lexicon_file:
        lexicon_words = Path(args.lexicon_file).read_text(encoding="utf-8").splitlines()

    result = process_scoresheet_input(
        Path(args.input),
        Path(args.out),
        model=args.model,
        player_name=args.player,
        default_lexicon=args.default_lexicon,
        lexicon_words=lexicon_words,
        dpi=args.dpi,
        pages=pages,
        skip_classify=args.skip_classify,
    )

    if result.scorecard:
        print(
            f"Scorecard: {result.scorecard.event} | {result.scorecard.player_name} | "
            f"lexicon={result.scorecard.lexicon or 'unknown'} | "
            f"{len(result.scorecard.rounds)} rounds"
        )

    failures = 0
    for page in result.pages:
        if page.page_type != "game_scoresheet":
            print(f"SKIP {page.page_image.name} ({page.page_type})")
            continue
        if page.gcg_path is not None:
            print(
                f"OK   {page.page_image.name} -> {page.gcg_path.name} "
                f"(mode={page.solver_mode})"
            )
            for warn in page.warnings:
                print(f"     WARN: {warn}")
        else:
            failures += 1
            diag = (
                "; ".join(page.reconstruction.diagnostics)
                if page.reconstruction
                else "unknown error"
            )
            print(f"FAIL {page.page_image.name}: {diag}", file=sys.stderr)
            if page.review_path is not None:
                print(f"     REVIEW: {page.review_path}", file=sys.stderr)

    return 0 if failures == 0 else 1


def _cmd_reconstruct(args: argparse.Namespace) -> int:
    """Reconstruct a .gcg file from an already-extracted (or manually edited) JSON file."""
    lexicon_words = None
    if args.lexicon_file:
        lexicon_words = Path(args.lexicon_file).read_text(encoding="utf-8").splitlines()

    page = reconstruct_from_json(
        Path(args.json_file),
        Path(args.out),
        scorecard_json_path=Path(args.scorecard) if args.scorecard else None,
        player_name=args.player,
        default_lexicon=args.default_lexicon,
        lexicon_words=lexicon_words,
    )

    if page.gcg_path is not None:
        print(
            f"OK   {Path(args.json_file).name} -> {page.gcg_path} "
            f"(mode={page.solver_mode})"
        )
        for warn in page.warnings:
            print(f"     WARN: {warn}")
        return 0

    diag = (
        "; ".join(page.reconstruction.diagnostics)
        if page.reconstruction
        else "unknown error"
    )
    print(f"FAIL {Path(args.json_file).name}: {diag}", file=sys.stderr)
    for warn in page.warnings:
        print(f"     HINT: {warn}", file=sys.stderr)
    return 1


def _cmd_analyze(args: argparse.Namespace) -> int:
    """Analyze a .gcg game with Macondo or MAGPIE and generate a Markdown coaching report."""
    gcg_path = Path(args.gcg_file)
    game = parse_gcg(gcg_path.read_text(encoding="utf-8"))

    clock_map = None
    if args.sheet_json:
        clock_map = extract_clock_map_from_sheet_json(Path(args.sheet_json))

    engine = args.engine
    if engine == "magpie":
        if args.magpie_report:
            report_text = Path(args.magpie_report).read_text(encoding="utf-8")
            analysis = parse_magpie_report(
                report_text,
                clock_by_turn=clock_map,
                game=game,
            )
        else:
            save_report = Path(args.save_magpie_report) if args.save_magpie_report else None
            analysis = run_magpie_analysis(
                gcg_path,
                player=args.player,
                clock_by_turn=clock_map,
                game=game,
                magpie_bin=args.magpie_bin,
                data_dir=args.magpie_data_dir,
                tlim=args.magpie_tlim,
                threads=args.magpie_threads,
                save_report_path=save_report,
            )
    else:
        if args.macondo_json:
            raw_macondo = json.loads(Path(args.macondo_json).read_text(encoding="utf-8"))
            analysis = parse_macondo_json(raw_macondo, clock_by_turn=clock_map)
        else:
            save_json = Path(args.save_macondo_json) if args.save_macondo_json else None
            analysis = run_macondo_analysis(
                gcg_path,
                player=args.player,
                macondo_bin=Path(args.macondo_bin) if args.macondo_bin else None,
                output_json_path=save_json,
                clock_by_turn=clock_map,
            )

    coaching = None
    if not args.no_llm:
        client = GeminiClient(model=args.model)
        coaching = generate_structured_coaching(
            analysis,
            client,
            game=game,
            focus_player=args.player,
        )

    final_board_svg = None
    turn_board_svgs = None
    if args.out and not args.no_boards:
        out_path = Path(args.out)
        if out_path.parent.name == "analysis":
            boards_dir = out_path.parent.parent / "boards"
            rel_prefix = "../boards"
        else:
            boards_dir = out_path.parent / "boards"
            rel_prefix = "./boards"
        final_board_svg, turn_board_svgs = generate_game_board_svgs(
            game,
            analysis,
            boards_dir,
            display_turns=_display_turn_numbers(analysis, game),
            relative_prefix=rel_prefix,
        )

    report = render_coaching_markdown(
        analysis,
        game=game,
        coaching=coaching,
        final_board_svg=final_board_svg,
        turn_board_svgs=turn_board_svgs,
    )

    if args.annotate_gcg:
        default_engine_name = "MAGPIE" if engine == "magpie" else "Macondo"
        tag = args.tag or (
            default_engine_name if args.no_llm else f"{default_engine_name} + Gemini"
        )
        annotate_gcg_with_analysis(game, analysis, tag=tag, coaching=coaching)
        gcg_path.write_text(write_gcg(game), encoding="utf-8")
        print(f"Annotated {gcg_path} with [{tag}] #note directives")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Wrote coaching report to {out_path}")
    elif not args.annotate_gcg:
        print(report)
    return 0


def _cmd_combine(args: argparse.Namespace) -> int:
    """Combine Macondo and MAGPIE reports in one or more game directories into analysis.md."""
    client = None if args.no_llm else GeminiClient(model=args.model)
    failures = 0
    for raw_dir in args.game_dirs:
        game_dir = Path(raw_dir)
        try:
            out_path = Path(args.out) if (args.out and len(args.game_dirs) == 1) else None
            target = combine_game_directory(
                game_dir,
                client=client,
                generate_boards=not args.no_boards,
                deep_analysis=not args.no_deep,
                sim_seconds=args.sim_seconds,
                out_path=out_path,
            )
            print(f"OK   {target}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {game_dir}: {exc}", file=sys.stderr)
    return 0 if failures == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="scrabble-analysis",
        description="Convert Scrabble scoresheet PDFs/images into validated .gcg files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Replay and validate existing .gcg files.")
    p_val.add_argument("files", nargs="+", help="Path(s) to .gcg files.")
    p_val.add_argument(
        "--no-magpie",
        action="store_true",
        help="Skip strict MAGPIE .gcg validation even if the magpie binary is available.",
    )
    p_val.add_argument(
        "--magpie-bin",
        help="Path to the magpie binary (defaults to MAGPIE_BIN, PATH, or ~/src/jvc56/MAGPIE/bin/magpie).",
    )
    p_val.add_argument(
        "--magpie-data-dir",
        help="Path to MAGPIE's data directory (defaults to MAGPIE_DATA_DIR or ../data relative to binary).",
    )
    p_val.set_defaults(func=_cmd_validate)

    p_ext = sub.add_parser(
        "extract",
        help="Extract scoresheets from a PDF or image via Gemini and build .gcg files.",
    )
    p_ext.add_argument("input", help="Path to a scoresheet PDF or image file.")
    p_ext.add_argument(
        "--out",
        required=True,
        help="Output directory for generated .gcg files and extracted JSON.",
    )
    p_ext.add_argument(
        "--model",
        default=DEFAULT_GEMINI_MODEL,
        help=f"Gemini model name (default: {DEFAULT_GEMINI_MODEL}).",
    )
    p_ext.add_argument(
        "--player",
        help="Player full name (useful for scoresheets without a Player header field).",
    )
    p_ext.add_argument(
        "--default-lexicon",
        default="NWL23",
        help="Fallback lexicon when not indicated on the scoresheet (default: NWL23).",
    )
    p_ext.add_argument(
        "--lexicon-file",
        help="Optional newline-delimited word list used to prune invalid cross-words.",
    )
    p_ext.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Rendering DPI for PDF pages (default: 150).",
    )
    p_ext.add_argument(
        "--pages",
        help="Optional 1-based page subset to process, such as '1,2' or '2-5'.",
    )
    p_ext.add_argument(
        "--skip-classify",
        action="store_true",
        help="Treat all input pages as game scoresheets without a classification call.",
    )
    p_ext.set_defaults(func=_cmd_extract)

    p_rec = sub.add_parser(
        "reconstruct",
        help="Reconstruct a .gcg file from an extracted scoresheet JSON file without calling Gemini.",
    )
    p_rec.add_argument("json_file", help="Path to an extracted scoresheet JSON file.")
    p_rec.add_argument(
        "--out",
        required=True,
        help="Output .gcg file path or directory.",
    )
    p_rec.add_argument(
        "--scorecard",
        help="Optional tournament scorecard JSON file (auto-discovered if sibling *_scorecard.json exists).",
    )
    p_rec.add_argument(
        "--player",
        help="Player full name (useful for scoresheets without a Player header field).",
    )
    p_rec.add_argument(
        "--default-lexicon",
        default="NWL23",
        help="Fallback lexicon when not indicated on the scoresheet (default: NWL23).",
    )
    p_rec.add_argument(
        "--lexicon-file",
        help="Optional newline-delimited word list used to prune invalid cross-words.",
    )
    p_rec.set_defaults(func=_cmd_reconstruct)

    p_ana = sub.add_parser(
        "analyze",
        help="Analyze a .gcg game with Macondo or MAGPIE and generate a Markdown coaching report.",
    )
    p_ana.add_argument("gcg_file", help="Path to a .gcg file.")
    p_ana.add_argument(
        "--engine",
        choices=("macondo", "magpie"),
        default="macondo",
        help="Scrabble analysis engine to run (default: macondo).",
    )
    p_ana.add_argument(
        "--out",
        help="Output Markdown report path (prints to stdout if omitted).",
    )
    p_ana.add_argument(
        "--player",
        help="Restrict engine analysis and coaching focus to one player's .gcg nickname.",
    )
    p_ana.add_argument(
        "--sheet-json",
        help="Optional extracted scoresheet JSON file to attach remaining clock times.",
    )
    p_ana.add_argument(
        "--macondo-bin",
        help="Path to the macondo binary (defaults to MACONDO_BIN, PATH, or ~/bin/macondo).",
    )
    p_ana.add_argument(
        "--macondo-json",
        help="Use a precomputed Macondo -json output file instead of re-running Macondo.",
    )
    p_ana.add_argument(
        "--save-macondo-json",
        help="Save raw Macondo analysis JSON to this path for caching or inspection.",
    )
    p_ana.add_argument(
        "--magpie-bin",
        help="Path to the magpie binary (defaults to MAGPIE_BIN, PATH, or ~/src/jvc56/MAGPIE/bin/magpie).",
    )
    p_ana.add_argument(
        "--magpie-data-dir",
        help="Path to MAGPIE's data directory (defaults to MAGPIE_DATA_DIR or ../data relative to binary).",
    )
    p_ana.add_argument(
        "--magpie-tlim",
        type=float,
        default=3.0,
        help="Per-turn time limit in seconds for MAGPIE analysis (default: 3.0).",
    )
    p_ana.add_argument(
        "--magpie-threads",
        type=int,
        default=4,
        help="Worker threads for MAGPIE analysis (default: 4).",
    )
    p_ana.add_argument(
        "--magpie-report",
        help="Use a precomputed MAGPIE *_report.txt file instead of re-running MAGPIE.",
    )
    p_ana.add_argument(
        "--save-magpie-report",
        help="Save raw MAGPIE analysis report text to this path for caching or inspection.",
    )
    p_ana.add_argument(
        "--model",
        default=DEFAULT_GEMINI_MODEL,
        help=f"Gemini model for coaching synthesis (default: {DEFAULT_GEMINI_MODEL}).",
    )
    p_ana.add_argument(
        "--no-llm",
        action="store_true",
        help="Output only the deterministic engine Markdown tables without calling Gemini.",
    )
    p_ana.add_argument(
        "--no-boards",
        action="store_true",
        help="Skip generating Woogles-style SVG board snapshots alongside the Markdown report.",
    )
    p_ana.add_argument(
        "--annotate-gcg",
        action="store_true",
        help="Write inline per-turn and end-of-game #note annotations into the .gcg file.",
    )
    p_ana.add_argument(
        "--tag",
        help="Prefix tag for #note annotations (default: '<Engine> + Gemini', or '<Engine>' with --no-llm).",
    )
    p_ana.set_defaults(func=_cmd_analyze)

    p_comb = sub.add_parser(
        "combine",
        help="Combine Macondo and MAGPIE reports in game directory(s) into a single analysis.md.",
    )
    p_comb.add_argument(
        "game_dirs",
        nargs="+",
        help="One or more per-game directories containing a .gcg file and analysis/*.md reports.",
    )
    p_comb.add_argument(
        "--out",
        help="Optional output path when combining a single game directory (default: <game_dir>/analysis.md).",
    )
    p_comb.add_argument(
        "--model",
        default=DEFAULT_COMBINED_COACH_MODEL,
        help=f"Gemini model for unified coaching synthesis (default: {DEFAULT_COMBINED_COACH_MODEL}).",
    )
    p_comb.add_argument(
        "--no-llm",
        action="store_true",
        help="Combine existing engine coaching notes deterministically without calling Gemini.",
    )
    p_comb.add_argument(
        "--no-boards",
        action="store_true",
        help="Skip generating or linking SVG board snapshots.",
    )
    p_comb.add_argument(
        "--no-deep",
        action="store_true",
        help="Skip per-ply Macondo sim details and board-hotspot enrichment on mistake turns.",
    )
    p_comb.add_argument(
        "--sim-seconds",
        type=float,
        default=1.5,
        help="Macondo 2-ply sim duration in seconds per mistake turn (default: 1.5).",
    )
    p_comb.set_defaults(func=_cmd_combine)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
