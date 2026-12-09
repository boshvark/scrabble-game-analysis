"""Rack-continuity validation and handwriting-ambiguity disambiguation across turns."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Dict, FrozenSet, List, Optional, Sequence, Tuple

from scrabble_analysis.board import LETTER_DISTRIBUTION, sort_rack
from scrabble_analysis.gcg import EventKind, GcgGame, ReplayResult, replay_game

if TYPE_CHECKING:
    from scrabble_analysis.extract import ExtractedGameSheet, ExtractedRow, ExtractedSideMove

# Common handwritten letter confusions grouped symmetrically for conservative disambiguation.
_CONFUSION_PAIRS: Dict[str, Tuple[str, ...]] = {
    "U": ("V", "W", "O", "N"),
    "V": ("U", "W", "Y"),
    "W": ("U", "V", "M"),
    "D": ("O", "M", "B", "P"),
    "O": ("D", "Q", "U", "C", "G"),
    "Q": ("O", "G"),
    "I": ("L", "T", "J"),
    "L": ("I", "T", "C"),
    "T": ("I", "L", "F"),
    "M": ("N", "W", "D"),
    "N": ("M", "H", "R", "U"),
    "H": ("N", "K"),
    "C": ("G", "O", "L", "E"),
    "G": ("C", "O", "Q", "S"),
    "E": ("F", "C", "B"),
    "F": ("E", "P", "T"),
    "P": ("R", "B", "F", "D"),
    "R": ("P", "N", "K", "B"),
    "B": ("D", "P", "R", "E"),
    "S": ("G", "Z"),
    "Z": ("S", "N"),
}


def _is_submultiset(small: Counter[str], big: Counter[str]) -> bool:
    """Return True if every element in small appears with at least that count in big."""
    return all(big[ch] >= cnt for ch, cnt in small.items())


def _is_full_rack(rack: str) -> bool:
    """Return True when a rack string looks like a tracked full rack rather than sparse tiles."""
    return len(rack) >= 2


def check_rack_continuity(
    game: GcgGame,
    replay_result: Optional[ReplayResult] = None,
    *,
    player: Optional[str] = None,
) -> List[str]:
    """Return human-readable warnings for any rack-continuity violations in a .gcg game."""
    ref = replay_result if replay_result is not None else replay_game(game)
    warnings: List[str] = []

    # Group event indices by player so each player's rack sequence is checked independently.
    by_player: Dict[str, List[int]] = {}
    for idx, ev in enumerate(game.events):
        if player is not None and ev.player != player:
            continue
        by_player.setdefault(ev.player, []).append(idx)

    for nick, indices in by_player.items():
        for pos in range(len(indices) - 1):
            cur_idx = indices[pos]
            nxt_idx = indices[pos + 1]
            cur = game.events[cur_idx]
            nxt = game.events[nxt_idx]

            if not _is_full_rack(cur.rack):
                continue

            # Phony withdrawals, passes, and challenge bonuses must keep the exact same rack.
            if cur.kind in (
                EventKind.PHONY_WITHDRAWAL,
                EventKind.PASS,
                EventKind.CHALLENGE_BONUS,
            ):
                if _is_full_rack(nxt.rack) and Counter(cur.rack) != Counter(nxt.rack):
                    warnings.append(
                        f"Event {cur_idx}->{nxt_idx} ({nick}, {cur.kind.value}): "
                        f"rack changed from {cur.rack!r} to {nxt.rack!r}."
                    )
                continue

            if cur.kind == EventKind.PLAY:
                pres = ref.placement_results.get(cur_idx)
                if pres is None:
                    continue
                # If the very next event withdraws this play, the rack must stay identical.
                if nxt.kind == EventKind.PHONY_WITHDRAWAL:
                    if _is_full_rack(nxt.rack) and Counter(cur.rack) != Counter(nxt.rack):
                        warnings.append(
                            f"Event {cur_idx}->{nxt_idx} ({nick}, phony withdrawal): "
                            f"rack changed from {cur.rack!r} to {nxt.rack!r}."
                        )
                    continue
                leave = Counter(cur.rack) - Counter(pres.rack_tiles_used)
                if _is_full_rack(nxt.rack) and not _is_submultiset(leave, Counter(nxt.rack)):
                    missing = sort_rack("".join((leave - Counter(nxt.rack)).elements()))
                    warnings.append(
                        f"Event {cur_idx}->{nxt_idx} ({nick}): unplayed tiles {missing!r} "
                        f"from rack {cur.rack!r} (played {pres.rack_tiles_used!r}) "
                        f"not found in next rack {nxt.rack!r}."
                    )
            elif cur.kind == EventKind.EXCHANGE and cur.exchanged:
                kept = Counter(cur.rack) - Counter(cur.exchanged)
                if _is_full_rack(nxt.rack) and not _is_submultiset(kept, Counter(nxt.rack)):
                    missing = sort_rack("".join((kept - Counter(nxt.rack)).elements()))
                    warnings.append(
                        f"Event {cur_idx}->{nxt_idx} ({nick}, exchange): kept tiles {missing!r} "
                        f"from rack {cur.rack!r} not found in next rack {nxt.rack!r}."
                    )

    return warnings


def reconcile_game_racks(
    game: GcgGame,
    *,
    player: Optional[str] = None,
) -> List[str]:
    """Auto-repair single-letter rack OCR ambiguities using turn-to-turn rack continuity."""
    ref = replay_game(game)
    board_counts_after: Dict[int, Counter[str]] = {}
    running_board: Counter[str] = Counter()
    for idx, ev in enumerate(game.events):
        if ev.kind == EventKind.PLAY and idx in ref.placement_results:
            running_board.update(ref.placement_results[idx].rack_tiles_used)
        elif ev.kind == EventKind.PHONY_WITHDRAWAL:
            # Find the preceding play by this player and subtract its tiles.
            for prev_i in range(idx - 1, -1, -1):
                if (
                    game.events[prev_i].player == ev.player
                    and game.events[prev_i].kind == EventKind.PLAY
                    and prev_i in ref.placement_results
                ):
                    running_board.subtract(ref.placement_results[prev_i].rack_tiles_used)
                    break
        board_counts_after[idx] = Counter(running_board)

    repairs: List[str] = []
    by_player: Dict[str, List[int]] = {}
    for idx, ev in enumerate(game.events):
        if player is not None and ev.player != player:
            continue
        by_player.setdefault(ev.player, []).append(idx)

    for nick, indices in by_player.items():
        # Walk backwards so cleaner later racks disambiguate ambiguous unplayed letters earlier.
        for pos in range(len(indices) - 2, -1, -1):
            cur_idx = indices[pos]
            nxt_idx = indices[pos + 1]
            cur = game.events[cur_idx]
            nxt = game.events[nxt_idx]

            if not _is_full_rack(cur.rack) or not _is_full_rack(nxt.rack):
                continue

            if cur.kind in (
                EventKind.PHONY_WITHDRAWAL,
                EventKind.PASS,
                EventKind.CHALLENGE_BONUS,
            ) or nxt.kind == EventKind.PHONY_WITHDRAWAL:
                if Counter(cur.rack) != Counter(nxt.rack):
                    # Ensure syncing a PLAY rack still contains its placed tiles.
                    if (
                        cur.kind == EventKind.PLAY
                        and cur_idx in ref.placement_results
                        and not _is_submultiset(
                            Counter(ref.placement_results[cur_idx].rack_tiles_used),
                            Counter(nxt.rack),
                        )
                    ):
                        continue
                    old_rack = cur.rack
                    cur.rack = sort_rack(nxt.rack)
                    repairs.append(
                        f"Synced Event {cur_idx} ({nick}) rack {old_rack!r} -> {cur.rack!r} "
                        f"to match identical-rack transition at Event {nxt_idx}."
                    )
                continue

            if cur.kind == EventKind.PLAY and cur_idx in ref.placement_results:
                used = Counter(ref.placement_results[cur_idx].rack_tiles_used)
            elif cur.kind == EventKind.EXCHANGE and cur.exchanged:
                used = Counter(cur.exchanged)
            else:
                continue

            cur_counts = Counter(cur.rack)
            leave = cur_counts - used
            nxt_counts = Counter(nxt.rack)
            if _is_submultiset(leave, nxt_counts):
                continue

            missing = leave - nxt_counts
            excess_next = nxt_counts - leave
            # Only auto-repair a single ambiguous unplayed letter.
            if sum(missing.values()) != 1:
                continue

            bad_ch = next(iter(missing.keys()))
            partners = _CONFUSION_PAIRS.get(bad_ch, ())
            candidates = [p for p in partners if excess_next[p] > 0]
            if not candidates:
                continue

            # Prefer a partner that also satisfies tile-bag limits with current board tiles.
            board_before = board_counts_after[cur_idx] - used
            valid_candidates = [
                p
                for p in candidates
                if board_before[p] + cur_counts[p] + 1 <= LETTER_DISTRIBUTION.get(p, 0)
            ]
            chosen = valid_candidates[0] if valid_candidates else candidates[0]

            new_counts = Counter(cur_counts)
            new_counts[bad_ch] -= 1
            if new_counts[bad_ch] == 0:
                del new_counts[bad_ch]
            new_counts[chosen] += 1
            old_rack = cur.rack
            cur.rack = sort_rack("".join(new_counts.elements()))
            repairs.append(
                f"Auto-corrected Event {cur_idx} ({nick}) rack {old_rack!r} -> {cur.rack!r} "
                f"using Event {nxt_idx} rack continuity ({nxt.rack!r})."
            )

    return repairs


def _word_rack_tiles(word: str) -> Counter[str]:
    """Count the rack tiles required to form word (lowercase letters count as '?' blanks)."""
    return Counter("?" if ch.islower() else ch.upper() for ch in word if ch.isalpha())


def _repair_player_move_ocr(
    move: "ExtractedSideMove",
    *,
    is_opening_play: bool,
    lexicon: Optional[FrozenSet[str]],
) -> Tuple["ExtractedSideMove", List[str]]:
    """Apply conservative lexicon and rack OCR self-corrections to a single player move."""
    if move.action != "play" or not move.word or not move.rack or move.is_phony_withdrawn:
        return move, []

    word = move.word
    rack = move.rack
    notes: List[str] = []

    # 1. If word is not in lexicon and contradicts rack, check unique 1-letter confusable fixes.
    if lexicon is not None and word.upper() not in lexicon:
        missing = _word_rack_tiles(word) - Counter(rack)
        if missing:
            candidates: List[str] = []
            for idx, ch in enumerate(word):
                upper_ch = ch.upper()
                for alt in _CONFUSION_PAIRS.get(upper_ch, ()):
                    alt_ch = alt.lower() if ch.islower() else alt
                    cand = word[:idx] + alt_ch + word[idx + 1 :]
                    if cand.upper() not in lexicon:
                        continue
                    cand_missing = _word_rack_tiles(cand) - Counter(rack)
                    if is_opening_play and sum(cand_missing.values()) > 0:
                        continue
                    if sum(cand_missing.values()) < sum(missing.values()):
                        candidates.append(cand)
            if len(candidates) == 1:
                old_word = word
                word = candidates[0]
                notes.append(
                    f"OCR word repair: {old_word!r} -> {word!r} (matched lexicon and rack {rack!r})."
                )

    # 2. On the opening play (empty board), every tile in word must come from rack.
    if is_opening_play:
        # Infer unmarked blanks when rack contains '?' and word has no lowercase blank letters.
        if "?" in rack and word.isupper():
            missing = Counter(word) - Counter(rack)
            if 0 < sum(missing.values()) <= rack.count("?"):
                to_blank = Counter(missing)
                rebuilt: List[str] = []
                for ch in word:
                    if to_blank[ch] > 0:
                        rebuilt.append(ch.lower())
                        to_blank[ch] -= 1
                    else:
                        rebuilt.append(ch)
                old_word = word
                word = "".join(rebuilt)
                notes.append(
                    f"OCR blank inference on opening play: {old_word!r} -> {word!r} (rack {rack!r})."
                )

        # Repair a single dropped or misread letter on the opening rack.
        missing_after = _word_rack_tiles(word) - Counter(rack)
        if sum(missing_after.values()) == 1 and (lexicon is None or word.upper() in lexicon):
            missing_ch = next(iter(missing_after.keys()))
            if len(rack) == 6:
                old_rack = rack
                rack = sort_rack(rack + missing_ch)
                notes.append(
                    f"OCR opening rack completion: {old_rack!r} -> {rack!r} (added {missing_ch!r} for {word!r})."
                )
            elif len(rack) == 7:
                spare = Counter(rack) - _word_rack_tiles(word)
                partners = [p for p in _CONFUSION_PAIRS.get(missing_ch, ()) if spare[p] > 0]
                if len(partners) == 1:
                    bad_ch = partners[0]
                    old_rack = rack
                    counts = Counter(rack)
                    counts[bad_ch] -= 1
                    counts[missing_ch] += 1
                    rack = sort_rack("".join(counts.elements()))
                    notes.append(
                        f"OCR opening rack repair: {old_rack!r} -> {rack!r} ({bad_ch!r}->{missing_ch!r} for {word!r})."
                    )

    if word != move.word or rack != move.rack:
        return replace(move, word=word, rack=rack), notes
    return move, notes


def repair_sheet_ocr_with_lexicon(
    sheet: "ExtractedGameSheet",
    *,
    lexicon: Optional[FrozenSet[str]] = None,
) -> Tuple["ExtractedGameSheet", List[str]]:
    """Run conservative pre-solve OCR self-corrections on an ExtractedGameSheet."""
    notes: List[str] = []
    new_rows: List["ExtractedRow"] = []
    board_has_play = False

    for row in sheet.rows:
        p_move = row.player_move
        o_move = row.opponent_move
        if sheet.went_first:
            if p_move is not None:
                is_opening = not board_has_play
                p_move, p_notes = _repair_player_move_ocr(
                    p_move, is_opening_play=is_opening, lexicon=lexicon
                )
                notes.extend(f"Row {row.row_number}: {n}" for n in p_notes)
                if p_move.action == "play" and p_move.word and not p_move.is_phony_withdrawn:
                    board_has_play = True
            if o_move is not None and o_move.action == "play" and o_move.word and not o_move.is_phony_withdrawn:
                board_has_play = True
        else:
            if o_move is not None and o_move.action == "play" and o_move.word and not o_move.is_phony_withdrawn:
                board_has_play = True
            if p_move is not None:
                is_opening = not board_has_play
                p_move, p_notes = _repair_player_move_ocr(
                    p_move, is_opening_play=is_opening, lexicon=lexicon
                )
                notes.extend(f"Row {row.row_number}: {n}" for n in p_notes)
                if p_move.action == "play" and p_move.word and not p_move.is_phony_withdrawn:
                    board_has_play = True

        new_rows.append(replace(row, player_move=p_move, opponent_move=o_move))

    if notes:
        return replace(sheet, rows=tuple(new_rows)), notes
    return sheet, []
