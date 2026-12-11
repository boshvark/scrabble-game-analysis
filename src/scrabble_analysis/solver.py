"""Deterministic coordinate reconstruction solver for Scrabble scoresheet move lists."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from scrabble_analysis.board import (
    BOARD_SIZE,
    CENTER,
    LETTER_DISTRIBUTION,
    Board,
    Direction,
    Placement,
    PlacementResult,
    format_coord,
    parse_coord,
    sort_rack,
)
from scrabble_analysis.gcg import (
    EventKind,
    GcgEvent,
    GcgGame,
    ReplayError,
    replay_game,
)


@dataclass(frozen=True)
class ObservedTurn:
    """A single turn transcribed from a scoresheet before coordinates are resolved."""

    player: str
    kind: EventKind
    rack: str = ""
    word: Optional[str] = None
    score: int = 0
    cumulative: Optional[int] = None
    coord: Optional[str] = None
    exchanged: Optional[str] = None
    unplayed: Optional[str] = None
    playthrough_indices: Optional[Tuple[int, ...]] = None
    blanks_known: bool = True
    unknown_exchange: bool = False


@dataclass
class ReconstructResult:
    """Outcome of attempting to reconstruct .gcg coordinates for a sequence of turns."""

    games: List[GcgGame] = field(default_factory=list)
    nodes_explored: int = 0
    max_depth_reached: int = 0
    failed_turn_index: Optional[int] = None
    diagnostics: List[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        """Return True if at least one valid full-game reconstruction was found."""
        return len(self.games) > 0

    @property
    def is_unique(self) -> bool:
        """Return True if exactly one valid reconstruction was found."""
        return len(self.games) == 1


def _rack_missing(rack: str, required: str) -> Counter[str]:
    """Return the multiset of required tiles not present in rack."""
    return Counter(required) - Counter(rack)


def _rack_contains(rack: str, required: str, *, max_unknown_drawn: int = 0) -> bool:
    """Return True if rack plus up to max_unknown_drawn tiles can supply required."""
    missing = _rack_missing(rack, required)
    return sum(missing.values()) <= max_unknown_drawn


def _within_bag_limits(
    current_counts: Counter[str],
    placed_rack_tiles: str,
) -> bool:
    """Return True if adding placed_rack_tiles keeps all tile counts within 100-tile limits."""
    added = Counter(placed_rack_tiles)
    for tile, count in added.items():
        if current_counts[tile] + count > LETTER_DISTRIBUTION.get(tile, 0):
            return False
    return True


def _blank_variants(
    placed_chars: List[str],
    rack: str,
    blanks_known: bool,
    final_board: Optional[Board],
    positions: List[Tuple[int, int]],
    is_withdrawn: bool,
) -> List[List[str]]:
    """Generate candidate natural-vs-blank assignments for newly placed letters."""
    if blanks_known:
        return [placed_chars]

    # Respect any blank markers already known from the final board grid.
    fixed_blanks: Set[int] = set()
    if final_board is not None and not is_withdrawn:
        for i, (r, c) in enumerate(positions):
            cell = final_board.get(r, c)
            if cell is not None and cell.islower():
                fixed_blanks.add(i)

    base = [
        ch.lower() if i in fixed_blanks else ch.upper()
        for i, ch in enumerate(placed_chars)
    ]

    # Determine how many additional blanks could possibly be used from the rack.
    max_blanks = rack.count("?") if rack else 2
    variants: List[List[str]] = []

    def backtrack(idx: int, current: List[str], blanks_used: int) -> None:
        if idx == len(base):
            if not rack or _rack_contains(
                rack,
                "".join("?" if ch.islower() else ch for ch in current),
            ):
                variants.append(list(current))
            return
        if idx in fixed_blanks:
            backtrack(idx + 1, current, blanks_used)
            return
        # Try keeping this letter as a natural tile.
        backtrack(idx + 1, current, blanks_used)
        # Try assigning this letter as a blank if blank budget permits.
        if blanks_used < max_blanks:
            current[idx] = current[idx].lower()
            backtrack(idx + 1, current, blanks_used + 1)
            current[idx] = current[idx].upper()

    backtrack(0, list(base), len(fixed_blanks))
    return variants


def generate_candidates(
    board: Board,
    turn: ObservedTurn,
    *,
    is_withdrawn: bool = False,
    final_board: Optional[Board] = None,
    final_board_complete: bool = False,
    lexicon: Optional[FrozenSet[str]] = None,
    strict_cross_words: bool = True,
    allow_score_mismatch: bool = False,
    break_opening_symmetry: bool = True,
    reserved_tile_counts: Optional[Counter[str]] = None,
) -> List[PlacementResult]:
    """Generate all legal board placements matching an ObservedTurn's constraints."""
    if turn.kind != EventKind.PLAY or not turn.word:
        return []

    word = turn.word
    length = len(word)
    board_empty = board.is_empty()
    current_counts = board.tile_counts()
    if reserved_tile_counts is not None and not is_withdrawn:
        current_counts = current_counts + reserved_tile_counts

    # Determine candidate (row, col, direction) starts.
    starts: List[Tuple[int, int, Direction]] = []
    if turn.coord is not None:
        starts.append(parse_coord(turn.coord))
    elif board_empty:
        directions = [Direction.ACROSS]
        if not break_opening_symmetry or final_board is not None:
            directions.append(Direction.DOWN)
        for direction in directions:
            if direction == Direction.ACROSS:
                for offset in range(length):
                    col = CENTER[1] - offset
                    if 0 <= col and col + length <= BOARD_SIZE:
                        starts.append((CENTER[0], col, Direction.ACROSS))
            else:
                for offset in range(length):
                    row = CENTER[0] - offset
                    if 0 <= row and row + length <= BOARD_SIZE:
                        starts.append((row, CENTER[1], Direction.DOWN))
    else:
        for direction in (Direction.ACROSS, Direction.DOWN):
            if direction == Direction.ACROSS:
                for r in range(BOARD_SIZE):
                    for c in range(BOARD_SIZE - length + 1):
                        starts.append((r, c, Direction.ACROSS))
            else:
                for r in range(BOARD_SIZE - length + 1):
                    for c in range(BOARD_SIZE):
                        starts.append((r, c, Direction.DOWN))

    results: List[PlacementResult] = []
    playthrough_set = set(turn.playthrough_indices) if turn.playthrough_indices is not None else None

    for row, col, direction in starts:
        dr, dc = (0, 1) if direction == Direction.ACROSS else (1, 0)
        end_r = row + dr * (length - 1)
        end_c = col + dc * (length - 1)

        # Reject positions bordered along the main axis by an existing tile.
        br, bc = row - dr, col - dc
        if 0 <= br < BOARD_SIZE and 0 <= bc < BOARD_SIZE and board.get(br, bc) is not None:
            continue
        ar, ac = end_r + dr, end_c + dc
        if 0 <= ar < BOARD_SIZE and 0 <= ac < BOARD_SIZE and board.get(ar, ac) is not None:
            continue

        pattern_chars: List[str] = []
        placed_indices: List[int] = []
        placed_positions: List[Tuple[int, int]] = []
        placed_chars: List[str] = []
        possible = True

        for idx, ch in enumerate(word):
            r = row + dr * idx
            c = col + dc * idx
            existing = board.get(r, c)

            if existing is not None:
                if existing.upper() != ch.upper():
                    possible = False
                    break
                if playthrough_set is not None and idx not in playthrough_set:
                    possible = False
                    break
                pattern_chars.append(".")
            else:
                if playthrough_set is not None and idx in playthrough_set:
                    possible = False
                    break
                if final_board is not None and not is_withdrawn:
                    fb_cell = final_board.get(r, c)
                    if fb_cell is None:
                        if final_board_complete:
                            possible = False
                            break
                    else:
                        if fb_cell.upper() != ch.upper():
                            possible = False
                            break
                        if turn.blanks_known and fb_cell.islower() != ch.islower():
                            possible = False
                            break
                pattern_chars.append(ch)
                placed_indices.append(idx)
                placed_positions.append((r, c))
                placed_chars.append(ch)

        if not possible or not placed_chars or len(placed_chars) > 7:
            continue

        # When a mid-game rack has < 7 tiles (dropped drawn-tiles line), allow up to 7 - len(rack)
        # unknown newly drawn tiles while still respecting exact bag limits and scores.
        unknown_drawn = (
            max(0, 7 - len(turn.rack))
            if turn.rack and len(turn.rack) < 7
            else 0
        )
        for variant in _blank_variants(
            placed_chars,
            turn.rack if unknown_drawn == 0 else "",
            turn.blanks_known,
            final_board,
            placed_positions,
            is_withdrawn,
        ):
            rack_used = "".join("?" if ch.islower() else ch for ch in variant)
            if turn.rack and not _rack_contains(
                turn.rack, rack_used, max_unknown_drawn=unknown_drawn
            ):
                continue
            if not _within_bag_limits(current_counts, rack_used):
                continue

            full_pattern = list(pattern_chars)
            for p_idx, ch in zip(placed_indices, variant):
                full_pattern[p_idx] = ch

            placement = Placement(
                row=row,
                col=col,
                direction=direction,
                word="".join(full_pattern),
            )
            try:
                res = board.evaluate_placement(placement)
            except ValueError:
                continue

            if not allow_score_mismatch and res.score != turn.score:
                continue

            # Never reject main_word so unchallenged main-word phonies remain solvable.
            if lexicon is not None and not is_withdrawn and strict_cross_words:
                if any(cw not in lexicon for cw in res.cross_words):
                    continue

            results.append(res)

    # Prefer exact score matches first, then fewer invalid cross-words.
    if len(results) > 1 and (allow_score_mismatch or (lexicon is not None and not strict_cross_words)):
        results.sort(
            key=lambda r: (
                0 if r.score == turn.score else 1,
                abs(r.score - turn.score),
                (
                    sum(1 for cw in r.cross_words if cw not in lexicon)
                    if lexicon is not None and not is_withdrawn
                    else 0
                ),
            )
        )

    return results


def reconstruct_game(
    player1_nick: str,
    player1_name: str,
    player2_nick: str,
    player2_name: str,
    turns: Sequence[ObservedTurn],
    *,
    lexicon_name: str = "NWL23",
    lexicon_words: Optional[Iterable[str]] = None,
    final_board: Optional[Board] = None,
    final_board_complete: bool = False,
    allow_score_mismatch: bool = False,
    max_solutions: int = 2,
    max_nodes: int = 100_000,
) -> ReconstructResult:
    """Reconstruct valid .gcg games from a sequence of ObservedTurn records."""
    lexicon: Optional[FrozenSet[str]] = (
        lexicon_words
        if isinstance(lexicon_words, frozenset)
        else (
            frozenset(w.strip().upper() for w in lexicon_words if w.strip())
            if lexicon_words is not None
            else None
        )
    )

    result = _reconstruct_pass(
        player1_nick,
        player1_name,
        player2_nick,
        player2_name,
        turns,
        lexicon_name=lexicon_name,
        lexicon=lexicon,
        strict_cross_words=True,
        allow_score_mismatch=allow_score_mismatch,
        final_board=final_board,
        final_board_complete=final_board_complete,
        max_solutions=max_solutions,
        max_nodes=max_nodes,
    )

    # Trust a complete final board grid over written scores when over-the-board scoring errors occurred.
    if (
        not result.success
        and final_board is not None
        and final_board_complete
        and not allow_score_mismatch
    ):
        board_auth = _reconstruct_pass(
            player1_nick,
            player1_name,
            player2_nick,
            player2_name,
            turns,
            lexicon_name=lexicon_name,
            lexicon=lexicon,
            strict_cross_words=True,
            allow_score_mismatch=True,
            final_board=final_board,
            final_board_complete=final_board_complete,
            max_solutions=max_solutions,
            max_nodes=max_nodes,
        )
        if board_auth.success:
            board_auth.diagnostics.append(
                "Trusted board grid placement over written scores (over-the-board scoring discrepancy detected)."
            )
            return board_auth

    # Fall back to soft cross-word ranking if an unchallenged phony cross-word blocked strict pruning.
    if not result.success and lexicon is not None:
        relaxed = _reconstruct_pass(
            player1_nick,
            player1_name,
            player2_nick,
            player2_name,
            turns,
            lexicon_name=lexicon_name,
            lexicon=lexicon,
            strict_cross_words=False,
            allow_score_mismatch=allow_score_mismatch,
            final_board=final_board,
            final_board_complete=final_board_complete,
            max_solutions=max_solutions,
            max_nodes=max_nodes,
        )
        if relaxed.success:
            relaxed.diagnostics.append(
                "Used relaxed cross-word lexicon pass (likely due to an unchallenged phony cross-word)."
            )
            relaxed.diagnostics.extend(find_non_lexicon_plays(relaxed.games[0], lexicon))
            return relaxed
    if result.success and lexicon is not None:
        result.diagnostics.extend(find_non_lexicon_plays(result.games[0], lexicon))
    return result


def find_non_lexicon_plays(game: GcgGame, lexicon: FrozenSet[str]) -> List[str]:
    """Return diagnostic strings for any non-withdrawn main or cross words absent from lexicon."""
    board = Board()
    last_play: dict[str, PlacementResult] = {}
    warnings: List[str] = []
    for idx, ev in enumerate(game.events):
        is_withdrawn = (
            idx + 1 < len(game.events)
            and game.events[idx + 1].kind == EventKind.PHONY_WITHDRAWAL
            and game.events[idx + 1].player == ev.player
        )
        if ev.kind == EventKind.PLAY and ev.coord and ev.word:
            row, col, direction = parse_coord(ev.coord)
            res = board.apply_placement(Placement(row=row, col=col, direction=direction, word=ev.word))
            last_play[ev.player] = res
            if not is_withdrawn:
                invalid = [
                    w for w in [res.main_word] + list(res.cross_words)
                    if w.upper() not in lexicon
                ]
                if invalid:
                    warnings.append(
                        f"Turn {idx + 1} ({ev.player} {ev.coord} {ev.word}): "
                        f"non-lexicon word(s) {', '.join(invalid)}."
                    )
        elif ev.kind == EventKind.PHONY_WITHDRAWAL and ev.player in last_play:
            board.undo_placement(last_play.pop(ev.player))
    return warnings


def _subtract_rack(rack: str, used: str) -> str:
    """Return the remaining leave tiles after removing used tiles from rack."""
    if not rack:
        return ""
    counts = Counter(rack)
    for ch in used:
        if counts[ch] > 0:
            counts[ch] -= 1
    return sort_rack("".join(ch * n for ch, n in counts.items() if n > 0))


_TERRIBLE_EXCHANGE_ORDER = "IUVWOQKJXZBGFPYMHCDLNRSTA?"


def choose_unknown_exchange_tiles(
    count: int,
    board: Board,
    *,
    reserved_tiles: str = "",
) -> str:
    """Choose placeholder tiles for an unknown opponent exchange from unseen bag tiles."""
    if count <= 0:
        return ""
    used: Counter[str] = Counter()
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            ch = board.get(r, c)
            if ch is not None:
                used["?" if ch.islower() else ch] += 1
    used.update(reserved_tiles)

    available = Counter(LETTER_DISTRIBUTION) - used
    chosen: List[str] = []
    remaining = count
    for tile in _TERRIBLE_EXCHANGE_ORDER:
        if remaining <= 0:
            break
        take = min(available.get(tile, 0), remaining)
        if take > 0:
            chosen.extend([tile] * take)
            remaining -= take
    if remaining > 0:
        # Fall back to I if the unseen tile count is somehow exhausted.
        chosen.extend(["I"] * remaining)
    return sort_rack("".join(chosen))


def backfill_opponent_endgame_racks(game: GcgGame) -> int:
    """Backfill exact opponent racks on empty-bag turns so strict .gcg parsers do not see premature out-plays."""
    # Compute the number of tiles remaining in the bag immediately before each event.
    bag = sum(LETTER_DISTRIBUTION.values()) - 14
    bag_before: List[int] = []
    withdrawn_indices: Set[int] = set()
    for idx in range(len(game.events) - 1):
        ev = game.events[idx]
        nxt = game.events[idx + 1]
        if (
            ev.kind == EventKind.PLAY
            and nxt.kind == EventKind.PHONY_WITHDRAWAL
            and ev.player == nxt.player
        ):
            withdrawn_indices.add(idx)

    for idx, ev in enumerate(game.events):
        bag_before.append(bag)
        if ev.kind == EventKind.PLAY and idx not in withdrawn_indices and ev.word:
            placed_count = sum(1 for ch in ev.word if ch != ".")
            bag = max(0, bag - placed_count)

    # Determine each player's final unplayed tiles at the end of the game.
    players = [game.player1_nick, game.player2_nick]
    rack_after: dict[str, str] = {p: "" for p in players}
    for ev in game.events:
        if ev.kind == EventKind.END_RACK_BONUS and ev.unplayed:
            other = game.player2_nick if ev.player == game.player1_nick else game.player1_nick
            rack_after[other] = sort_rack(ev.unplayed)
            rack_after[ev.player] = ""
        elif ev.kind == EventKind.END_RACK_PENALTY and ev.unplayed:
            rack_after[ev.player] = sort_rack(ev.unplayed)

    updated = 0
    # Walk backward through empty-bag turns to reconstruct exact pre-turn racks.
    for idx in range(len(game.events) - 1, -1, -1):
        ev = game.events[idx]
        if bag_before[idx] != 0:
            continue
        if ev.player not in rack_after:
            continue
        if ev.kind == EventKind.PLAY:
            if idx in withdrawn_indices:
                expected_rack = rack_after[ev.player]
            else:
                played_tiles = "".join(
                    "?" if ch.islower() else ch
                    for ch in (ev.word or "")
                    if ch != "."
                )
                expected_rack = sort_rack(rack_after[ev.player] + played_tiles)
            if len(expected_rack) <= 7:
                rack_after[ev.player] = expected_rack
                if len(ev.rack) < len(expected_rack):
                    ev.rack = expected_rack
                    updated += 1
        elif ev.kind in (EventKind.PASS, EventKind.PHONY_WITHDRAWAL):
            expected_rack = rack_after[ev.player]
            if expected_rack and len(expected_rack) <= 7 and ev.rack != expected_rack:
                if not ev.rack or len(ev.rack) < len(expected_rack) or ev.kind == EventKind.PASS:
                    ev.rack = expected_rack
                    updated += 1
    return updated


def _merge_rack_with_leave(observed_rack: str, prev_leave: str) -> str:
    """Complete a partial rack (< 7 tiles) by merging unplayed leave tiles from the prior turn."""
    if not observed_rack or not prev_leave or len(observed_rack) >= 7:
        return observed_rack
    # If observed_rack already contains every tile of prev_leave (e.g. endgame rack), keep it as-is.
    obs_counts = Counter(observed_rack)
    leave_counts = Counter(prev_leave)
    if all(obs_counts[ch] >= cnt for ch, cnt in leave_counts.items()):
        return observed_rack
    if len(prev_leave) + len(observed_rack) <= 7:
        # Handle two-line racks where only the newly drawn tiles were transcribed.
        return sort_rack(prev_leave + observed_rack)
    # Handle partial overlap between kept leave tiles and transcribed rack tiles.
    merged = leave_counts | obs_counts
    if sum(merged.values()) <= 7:
        return sort_rack("".join(ch * n for ch, n in merged.items()))
    return observed_rack


def _reconstruct_pass(
    player1_nick: str,
    player1_name: str,
    player2_nick: str,
    player2_name: str,
    turns: Sequence[ObservedTurn],
    *,
    lexicon_name: str,
    lexicon: Optional[FrozenSet[str]],
    strict_cross_words: bool,
    allow_score_mismatch: bool,
    final_board: Optional[Board],
    final_board_complete: bool,
    max_solutions: int,
    max_nodes: int,
) -> ReconstructResult:
    """Run a single backtracking reconstruction pass with the given cross-word strictness."""

    # Identify plays that are immediately withdrawn on the next event by the same player.
    withdrawn_indices: Set[int] = set()
    for idx in range(len(turns) - 1):
        if (
            turns[idx].kind == EventKind.PLAY
            and turns[idx + 1].kind == EventKind.PHONY_WITHDRAWAL
            and turns[idx].player == turns[idx + 1].player
        ):
            withdrawn_indices.add(idx)

    # Reserve end-of-game unplayed tiles so mid-game placements cannot exceed bag limits.
    reserved_unplayed: Counter[str] = Counter()
    for turn in turns:
        if turn.kind in (EventKind.END_RACK_BONUS, EventKind.END_RACK_PENALTY) and turn.unplayed:
            reserved_unplayed.update(turn.unplayed)

    board = Board()
    scores = {player1_nick: 0, player2_nick: 0}
    built_events: List[GcgEvent] = []
    last_play_by_player: dict[str, PlacementResult] = {}
    last_leave_by_player: dict[str, str] = {}
    outcome = ReconstructResult()

    def search(idx: int) -> None:
        if len(outcome.games) >= max_solutions or outcome.nodes_explored >= max_nodes:
            return
        outcome.nodes_explored += 1
        if idx > outcome.max_depth_reached:
            outcome.max_depth_reached = idx

        if idx == len(turns):
            # Verify that the final board matches any provided final_board constraint.
            if final_board is not None:
                for r in range(BOARD_SIZE):
                    for c in range(BOARD_SIZE):
                        expected = final_board.get(r, c)
                        actual = board.get(r, c)
                        if expected is not None:
                            if actual is None or actual.upper() != expected.upper():
                                return
                        elif final_board_complete and actual is not None:
                            return

            game = GcgGame(
                player1_nick=player1_nick,
                player1_name=player1_name,
                player2_nick=player2_nick,
                player2_name=player2_name,
                lexicon=lexicon_name,
                events=list(built_events),
            )
            backfill_opponent_endgame_racks(game)
            # Confirm the assembled game passes the independent .gcg replay validator.
            try:
                replay_game(game)
            except ReplayError:
                return
            outcome.games.append(game)
            return

        turn = turns[idx]
        if turn.player not in scores:
            outcome.diagnostics.append(f"Turn {idx}: unknown player {turn.player!r}.")
            return

        if turn.kind == EventKind.PLAY:
            is_withdrawn = idx in withdrawn_indices
            prev_leave = last_leave_by_player.get(turn.player, "")
            effective_rack = _merge_rack_with_leave(turn.rack, prev_leave)
            active_turn = (
                replace(turn, rack=effective_rack)
                if effective_rack != turn.rack
                else turn
            )
            candidates = generate_candidates(
                board,
                active_turn,
                is_withdrawn=is_withdrawn,
                final_board=final_board,
                final_board_complete=final_board_complete,
                lexicon=lexicon,
                strict_cross_words=strict_cross_words,
                allow_score_mismatch=allow_score_mismatch,
                reserved_tile_counts=reserved_unplayed,
            )
            if not candidates:
                return

            # For a play that is immediately withdrawn, only one legal placement is needed.
            if is_withdrawn:
                candidates = candidates[:1]

            prev_last = last_play_by_player.get(turn.player)
            had_prev_leave = turn.player in last_leave_by_player
            for cand in candidates:
                if len(outcome.games) >= max_solutions or outcome.nodes_explored >= max_nodes:
                    break
                board.apply_placement(cand.placement)
                scores[turn.player] += cand.score
                if (
                    not allow_score_mismatch
                    and turn.cumulative is not None
                    and scores[turn.player] != turn.cumulative
                ):
                    scores[turn.player] -= cand.score
                    board.undo_placement(cand)
                    continue

                if effective_rack:
                    missing = _rack_missing(effective_rack, cand.rack_tiles_used)
                    full_rack = sort_rack(effective_rack + "".join(missing.elements()))
                else:
                    full_rack = sort_rack(cand.rack_tiles_used)
                rack = full_rack
                event_notes: List[str] = []
                if cand.score != turn.score:
                    event_notes.append(
                        f"Over-the-board scoring error: recorded as {turn.score} on the scoresheet, "
                        f"actual score is {cand.score}."
                    )
                built_events.append(
                    GcgEvent(
                        player=turn.player,
                        kind=EventKind.PLAY,
                        rack=rack,
                        coord=format_coord(
                            cand.placement.row,
                            cand.placement.col,
                            cand.placement.direction,
                        ),
                        word=cand.placement.word,
                        score=cand.score,
                        cumulative=scores[turn.player],
                        notes=event_notes,
                    )
                )
                last_play_by_player[turn.player] = cand
                if effective_rack:
                    last_leave_by_player[turn.player] = _subtract_rack(
                        full_rack, cand.rack_tiles_used
                    )

                search(idx + 1)

                built_events.pop()
                if prev_last is None:
                    last_play_by_player.pop(turn.player, None)
                else:
                    last_play_by_player[turn.player] = prev_last
                if had_prev_leave:
                    last_leave_by_player[turn.player] = prev_leave
                else:
                    last_leave_by_player.pop(turn.player, None)
                scores[turn.player] -= cand.score
                board.undo_placement(cand)

        elif turn.kind == EventKind.PHONY_WITHDRAWAL:
            last_res = last_play_by_player.get(turn.player)
            if last_res is None or turn.score != -last_res.score:
                return
            board.undo_placement(last_res)
            scores[turn.player] += turn.score
            if turn.cumulative is not None and scores[turn.player] != turn.cumulative:
                scores[turn.player] -= turn.score
                board.apply_placement(last_res.placement)
                return

            prev_leave = last_leave_by_player.get(turn.player, "")
            had_prev_leave = turn.player in last_leave_by_player
            prior_event_rack = built_events[-1].rack if built_events else ""
            rack = sort_rack(
                prior_event_rack
                or turn.rack
                or last_res.rack_tiles_used
            )
            built_events.append(
                GcgEvent(
                    player=turn.player,
                    kind=EventKind.PHONY_WITHDRAWAL,
                    rack=rack,
                    score=turn.score,
                    cumulative=scores[turn.player],
                )
            )
            del last_play_by_player[turn.player]
            if rack:
                # A withdrawn phony returns the full pre-play rack to the player.
                last_leave_by_player[turn.player] = rack

            search(idx + 1)

            built_events.pop()
            last_play_by_player[turn.player] = last_res
            if had_prev_leave:
                last_leave_by_player[turn.player] = prev_leave
            else:
                last_leave_by_player.pop(turn.player, None)
            scores[turn.player] -= turn.score
            board.apply_placement(last_res.placement)

        else:
            scores[turn.player] += turn.score
            if (
                not allow_score_mismatch
                and turn.cumulative is not None
                and scores[turn.player] != turn.cumulative
            ):
                scores[turn.player] -= turn.score
                return

            prev_leave = last_leave_by_player.get(turn.player, "")
            had_prev_leave = turn.player in last_leave_by_player
            effective_rack = _merge_rack_with_leave(turn.rack, prev_leave)
            exchanged_tiles = turn.exchanged
            if turn.kind == EventKind.EXCHANGE and turn.unknown_exchange:
                other_player = player2_nick if turn.player == player1_nick else player1_nick
                other_reserved = last_leave_by_player.get(other_player, "")
                # Also reserve the next turn's known rack for the other player if available.
                if idx + 1 < len(turns) and turns[idx + 1].player == other_player and turns[idx + 1].rack:
                    other_reserved = turns[idx + 1].rack
                exchange_count = len(turn.exchanged or "") or 1
                chosen_exchange = choose_unknown_exchange_tiles(
                    exchange_count,
                    board,
                    reserved_tiles=other_reserved,
                )
                effective_rack = chosen_exchange
                exchanged_tiles = chosen_exchange
            elif turn.kind == EventKind.PASS and not effective_rack:
                # Assign a single unseen placeholder tile so strict .gcg parsers accept opponent passes.
                other_player = player2_nick if turn.player == player1_nick else player1_nick
                other_reserved = last_leave_by_player.get(other_player, "")
                if idx + 1 < len(turns) and turns[idx + 1].player == other_player and turns[idx + 1].rack:
                    other_reserved = turns[idx + 1].rack
                effective_rack = choose_unknown_exchange_tiles(
                    1,
                    board,
                    reserved_tiles=other_reserved,
                )
            built_events.append(
                GcgEvent(
                    player=turn.player,
                    kind=turn.kind,
                    rack=sort_rack(effective_rack) if effective_rack else "",
                    exchanged=exchanged_tiles,
                    unplayed=sort_rack(turn.unplayed) if turn.unplayed else None,
                    score=turn.score,
                    cumulative=scores[turn.player],
                )
            )
            if turn.kind == EventKind.EXCHANGE and effective_rack:
                last_leave_by_player[turn.player] = _subtract_rack(
                    effective_rack, exchanged_tiles or ""
                )
            elif turn.kind == EventKind.PASS and effective_rack:
                last_leave_by_player[turn.player] = effective_rack

            search(idx + 1)

            built_events.pop()
            if had_prev_leave:
                last_leave_by_player[turn.player] = prev_leave
            else:
                last_leave_by_player.pop(turn.player, None)
            scores[turn.player] -= turn.score

    search(0)

    if not outcome.success:
        outcome.failed_turn_index = outcome.max_depth_reached
        if outcome.nodes_explored >= max_nodes:
            outcome.diagnostics.append(
                f"Search exceeded max_nodes={max_nodes} (furthest turn reached: {outcome.max_depth_reached})."
            )
        else:
            outcome.diagnostics.append(
                f"No valid placement sequence found past turn index {outcome.max_depth_reached}."
            )

    return outcome
