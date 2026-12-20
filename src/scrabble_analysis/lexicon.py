"""Local Scrabble lexicon discovery and cached word-list loading."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import FrozenSet, Optional, Sequence, Tuple

_LEXICON_ALIASES = {
    "CSW": "CSW24",
    "NWL": "NWL23",
    "NWL2023": "NWL23",
    "NWL2020": "NWL20",
    "TWL": "NWL23",
    "WOW": "WOW24",
    "WOW2024": "WOW24",
}


def default_lexicon_dirs() -> Tuple[Path, ...]:
    """Return standard local directories where plain-text lexicon word lists may live."""
    dirs = []
    env_dir = os.environ.get("SCRABBLE_LEXICON_DIR")
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    magpie_data = os.environ.get("MAGPIE_DATA_DIR")
    if magpie_data:
        dirs.append(Path(magpie_data).expanduser() / "lexica")
    dirs.extend(
        [
            Path.home() / "src" / "jvc56" / "MAGPIE" / "data" / "lexica",
            Path.home() / "etc" / "macondo" / "data" / "lexica",
        ]
    )
    return tuple(dirs)


def find_lexicon_file(
    lexicon_name: str,
    search_dirs: Optional[Sequence[Path]] = None,
) -> Optional[Path]:
    """Find a local .txt word list matching lexicon_name, or return None if unavailable."""
    raw = lexicon_name.strip()
    if not raw:
        return None

    direct = Path(raw).expanduser()
    if direct.is_file():
        return direct

    canonical = _LEXICON_ALIASES.get(raw.upper(), raw.upper())
    candidates = [canonical, raw.upper()]
    dirs = tuple(search_dirs) if search_dirs is not None else default_lexicon_dirs()

    for directory in dirs:
        if not directory.is_dir():
            continue
        for name in candidates:
            path = directory / f"{name}.txt"
            if path.is_file():
                return path
    return None


@lru_cache(maxsize=16)
def _load_words_from_path(resolved_path: str) -> FrozenSet[str]:
    """Read and cache a newline-delimited uppercase word list from disk."""
    words = set()
    with open(resolved_path, encoding="utf-8") as fh:
        for line in fh:
            token = line.strip().split(None, 1)[0] if line.strip() else ""
            if token and token.isalpha():
                words.add(token.upper())
    return frozenset(words)


def load_lexicon(
    lexicon_name_or_path: str,
    search_dirs: Optional[Sequence[Path]] = None,
) -> Optional[FrozenSet[str]]:
    """Load a local lexicon word set by name or file path, returning None if not found."""
    path = find_lexicon_file(lexicon_name_or_path, search_dirs=search_dirs)
    if path is None:
        return None
    return _load_words_from_path(str(path.resolve()))
