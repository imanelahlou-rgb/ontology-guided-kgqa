"""Resolve reified-property detail questions for multi-hop routing."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLES_PATH = _REPO_ROOT / "data" / "bundles.json"


def clear_reification_pattern_cache() -> None:
    """Clear cached bundle loads (for tests)."""
    _load_bundle_triggers.cache_clear()


@lru_cache(maxsize=4)
def _load_bundle_triggers(bundles_path: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    path = Path(bundles_path)
    if not path.is_file():
        return ()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    if not isinstance(raw, list):
        return ()
    triggers: list[tuple[str, tuple[str, ...]]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        bundle_name = str(item.get("name", "")).strip()
        if not bundle_name:
            continue
        spec = item.get("reification_pattern")
        if not isinstance(spec, dict):
            continue
        raw_keywords = spec.get("trigger_keywords")
        if not isinstance(raw_keywords, list) or not raw_keywords:
            continue
        keywords = tuple(
            str(keyword).strip().lower()
            for keyword in raw_keywords
            if str(keyword).strip()
        )
        if keywords:
            triggers.append((bundle_name, keywords))
    return tuple(triggers)


def _keyword_matches(question_lower: str, keyword: str) -> bool:
    if " " in keyword or "-" in keyword:
        return keyword in question_lower
    return bool(re.search(rf"\b{re.escape(keyword)}\b", question_lower))


def resolve_reified_property_detail(
    question: str,
    bundles_path: str | Path | None = None,
) -> tuple[bool, str | None]:
    """
    Returns (is_reified_detail_question, bundle_name).

    Loads data/bundles.json, iterates bundles with a reification_pattern,
    and checks whether any of that pattern's trigger_keywords appear in the
    question text (case-insensitive, word-boundary matching for single tokens).
    Returns the first match (longest keyword phrase wins across bundles).
    """
    path = str(bundles_path or DEFAULT_BUNDLES_PATH)
    triggers = _load_bundle_triggers(path)
    lowered = (question or "").strip().lower()
    if not lowered or not triggers:
        return False, None

    candidates: list[tuple[int, str, str]] = []
    for bundle_name, keywords in triggers:
        for keyword in keywords:
            candidates.append((len(keyword), bundle_name, keyword))
    candidates.sort(key=lambda item: item[0], reverse=True)

    for _length, bundle_name, keyword in candidates:
        if _keyword_matches(lowered, keyword):
            return True, bundle_name

    return False, None
