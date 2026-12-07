"""
Dictionary-backed surface span detection for hybrid extraction.

Loads ``kg_dictionary.jsonl`` once per process (cached by resolved path).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

from dictionnaire.lemmatization_shared import lemmatize_normalized_text
from dictionnaire.shared_normalize import normalize_text
from entity_linking.dictionary_paths import KG_DICTIONARY_JSONL

_DEFAULT_JSONL = KG_DICTIONARY_JSONL
_DEFAULT_JSONL_STR = str(_DEFAULT_JSONL.resolve())

_bundle_cache: dict[str, dict[str, Any]] = {}

_TOKEN_RE = re.compile(r"\w+(?:[-_]\w+)*", flags=re.UNICODE)


def _load_bundle(path: Path) -> dict[str, Any]:
    """Parse jsonl into surface and lemma indexes plus display forms per normalized key."""
    index: dict[str, dict[str, str]] = {}
    display_by_normalized: dict[str, str] = {}
    lemma_index: dict[str, dict[str, str]] = {}
    lemma_to_surface_norm: dict[str, str] = {}
    if not path.is_file():
        logger.warning("[DICT SPAN] Dictionary file not found: %s", path)
        return {
            "index": index,
            "display_by_normalized": display_by_normalized,
            "lemma_index": lemma_index,
            "lemma_to_surface_norm": lemma_to_surface_norm,
        }
    with path.open(encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as ex:
                logger.warning("[DICT SPAN] Skipping line %s: %s", line_num, ex)
                continue
            uri = str(rec.get("uri") or "").strip()
            label = str(rec.get("label") or "").strip()
            typ = str(rec.get("type") or "").strip()
            label_norm = str(rec.get("label_normalized") or "").strip()
            surfaces: list[tuple[str, str, str]] = []
            if label_norm:
                label_lemma = lemmatize_normalized_text(label_norm)
                surfaces.append((label, label_norm, label_lemma))
            for a in rec.get("aliases") or []:
                if isinstance(a, dict):
                    raw = str(a.get("surface_raw") or "").strip()
                    norm = str(a.get("surface_normalized") or "").strip()
                    lemma_norm = str(a.get("lemma_normalized") or "").strip()
                    if not lemma_norm and norm:
                        lemma_norm = lemmatize_normalized_text(norm)
                    if norm:
                        surfaces.append((raw or norm, norm, lemma_norm))
            seen_norm: set[str] = set()
            for raw, norm, lemma_norm in surfaces:
                if not norm or norm in seen_norm:
                    continue
                seen_norm.add(norm)
                entry = {"uri": uri, "label": label, "type": typ}
                prev_surf = display_by_normalized.get(norm)
                if prev_surf is None or len(raw) > len(prev_surf):
                    index[norm] = entry
                    display_by_normalized[norm] = raw
                if lemma_norm:
                    prev_lemma = lemma_index.get(lemma_norm)
                    if prev_lemma is None or len(raw) > len(display_by_normalized.get(lemma_to_surface_norm.get(lemma_norm, ""), "")):
                        lemma_index[lemma_norm] = entry
                        lemma_to_surface_norm[lemma_norm] = norm
    logger.info(
        "[DICT SPAN] Loaded dictionary index with %s surface keys, %s lemma keys from %s",
        len(index),
        len(lemma_index),
        path,
    )
    return {
        "index": index,
        "display_by_normalized": display_by_normalized,
        "lemma_index": lemma_index,
        "lemma_to_surface_norm": lemma_to_surface_norm,
    }


def _get_bundle(jsonl_path: str) -> dict[str, Any]:
    resolved = str(Path(jsonl_path).resolve())
    if resolved not in _bundle_cache:
        try:
            _bundle_cache[resolved] = _load_bundle(Path(resolved))
        except Exception as ex:  # pragma: no cover
            logger.warning("[DICT SPAN] Failed to load bundle %s: %s", resolved, ex)
            _bundle_cache[resolved] = {
                "index": {},
                "display_by_normalized": {},
                "lemma_index": {},
                "lemma_to_surface_norm": {},
            }
    return _bundle_cache[resolved]


def get_dictionary_index(jsonl_path: str) -> dict[str, dict[str, str]]:
    """
    Return cached ``surface_normalized -> {uri, label, type}`` mapping for the given jsonl path.
    """
    try:
        bundle = _get_bundle(jsonl_path)
        out: dict[str, dict[str, str]] = {}
        for k, v in bundle["index"].items():
            out[k] = {"uri": v["uri"], "label": v["label"], "type": v["type"]}
        return out
    except Exception as ex:  # pragma: no cover
        logger.warning("[DICT SPAN] get_dictionary_index failed: %s", ex)
        return {}


def _overlaps(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    for a, b in ranges:
        if start < b and a < end:
            return True
    return False


def _lemma_overlap_blocked(
    start: int,
    end: int,
    consumed: list[tuple[int, int]],
    found: list[dict[str, Any]],
    entry_uri: str,
) -> bool:
    """
    Return True when a lemma hit must be skipped due to overlap.

    A longer surface match (e.g. ``female persons``) does not block a distinct class/property
    lemma on an embedded token (e.g. ``persons`` -> ``Person/Person``).
    """
    if not _overlaps(start, end, consumed):
        return False
    for span in found:
        span_start = int(span.get("start", -1))
        span_end = int(span.get("end", -1))
        if start >= span_end or end <= span_start:
            continue
        if str(span.get("uri", "")).strip() == entry_uri:
            return True
    return False


def _tokenize_question(question: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for m in _TOKEN_RE.finditer(question)]


def _lemma_for_token(token_text: str) -> str:
    norm = normalize_text(token_text)
    if not norm:
        return ""
    return lemmatize_normalized_text(norm)


def _append_span(
    *,
    found: list[dict[str, Any]],
    consumed: list[tuple[int, int]],
    question: str,
    start: int,
    end: int,
    entry: dict[str, str],
    entry_type: str,
    match_source: str,
    allow_consumed_overlap: bool = False,
) -> None:
    raw = question[start:end].strip()
    if not raw:
        return
    if not allow_consumed_overlap and _overlaps(start, end, consumed):
        return
    if not allow_consumed_overlap:
        consumed.append((start, end))
    span_result: dict[str, Any] = {
        "text": raw,
        "start": start,
        "end": end,
        "match_source": match_source,
    }
    if entry_type == "literal":
        span_result["is_literal"] = True
        span_result["node_type"] = "literal"
    else:
        span_result["is_literal"] = False
        span_result["node_type"] = entry_type or "instance"
    span_result["uri"] = entry.get("uri", "")
    span_result["label"] = entry.get("label", "")
    found.append(span_result)
    logger.info(
        "[DICT SPAN] Detected span: '%s' at [%s:%s] type=%s source=%s",
        raw,
        start,
        end,
        span_result["node_type"],
        match_source,
    )


def _scan_raw_surfaces(
    question: str,
    existing_texts_lower: set[str],
    index: dict[str, dict[str, str]],
    display_by_normalized: dict[str, str],
    consumed: list[tuple[int, int]],
    found: list[dict[str, Any]],
) -> None:
    items = sorted(display_by_normalized.items(), key=lambda kv: len(kv[1]), reverse=True)
    for norm_key, surface in items:
        surf = surface.strip()
        if len(surf) < 3:
            continue
        slo = surf.lower()
        if slo in existing_texts_lower:
            continue
        entry = index.get(norm_key) or {}
        entry_type = str(entry.get("type") or "instance").strip().lower()
        try:
            escaped = re.escape(surf)
            if " " in surf and not surf.lower().endswith("s"):
                escaped = escaped + r"(?:s)?"
            pat = r"(?<!\w)" + escaped + r"(?!\w)"
        except re.error:
            continue
        for m in re.finditer(pat, question, flags=re.IGNORECASE):
            start, end = m.start(), m.end()
            raw = question[start:end].strip()
            if not raw:
                continue
            if raw.lower() in existing_texts_lower:
                continue
            _append_span(
                found=found,
                consumed=consumed,
                question=question,
                start=start,
                end=end,
                entry=entry,
                entry_type=entry_type,
                match_source="dictionary_surface_match",
            )


def _scan_lemma_token_matches(
    question: str,
    existing_texts_lower: set[str],
    lemma_index: dict[str, dict[str, str]],
    consumed: list[tuple[int, int]],
    found: list[dict[str, Any]],
) -> None:
    """
    Match dictionary ``lemma_normalized`` keys using per-token lemmas aligned to ``question``.

    Offsets are always taken from the original question token spans, not from a collapsed
    lemmatized string (``lemmatize_normalized_text`` drops stop words on full sentences).
    """
    tokens = _tokenize_question(question)
    if not tokens:
        return
    token_lemmas = [_lemma_for_token(text) for _start, _end, text in tokens]
    lemma_keys = sorted(
        lemma_index.keys(),
        key=lambda k: (len(k.split()), len(k)),
        reverse=True,
    )
    for lemma_key in lemma_keys:
        if len(lemma_key) < 3:
            continue
        key_words = lemma_key.split()
        n_words = len(key_words)
        if n_words < 1 or n_words > len(tokens):
            continue
        if lemma_key in existing_texts_lower:
            continue
        entry = lemma_index.get(lemma_key) or {}
        entry_type = str(entry.get("type") or "instance").strip().lower()
        for i in range(len(tokens) - n_words + 1):
            window_lemmas = token_lemmas[i : i + n_words]
            if window_lemmas != key_words:
                continue
            start = tokens[i][0]
            end = tokens[i + n_words - 1][1]
            raw = question[start:end].strip()
            if not raw:
                continue
            if raw.lower() in existing_texts_lower or lemma_key in existing_texts_lower:
                continue
            entry_uri = str(entry.get("uri", "")).strip()
            if _lemma_overlap_blocked(start, end, consumed, found, entry_uri):
                continue
            _append_span(
                found=found,
                consumed=consumed,
                question=question,
                start=start,
                end=end,
                entry=entry,
                entry_type=entry_type,
                match_source="dictionary_lemma_match",
                allow_consumed_overlap=True,
            )


def scan_dictionary_surfaces(
    question: str,
    existing_texts_lower: set[str],
) -> list[dict[str, Any]]:
    """
    Return span dicts for dictionary surfaces found in ``question``.

    Each dict has: text, start, end, is_literal, node_type, uri, label.
    Longest surfaces are applied first; overlapping shorter matches are skipped.

    Pass 1 matches ``surface_raw`` forms on the original question.
    Pass 2 matches ``lemma_normalized`` keys via per-token lemmas (same lemmatizer as build).
    """
    if not (question or "").strip():
        return []
    try:
        bundle = _get_bundle(_DEFAULT_JSONL_STR)
        index: dict[str, dict[str, str]] = bundle["index"]
        display_by_normalized: dict[str, str] = bundle["display_by_normalized"]
        lemma_index: dict[str, dict[str, str]] = bundle.get("lemma_index") or {}
        consumed: list[tuple[int, int]] = []
        found: list[dict[str, Any]] = []

        _scan_raw_surfaces(
            question,
            existing_texts_lower,
            index,
            display_by_normalized,
            consumed,
            found,
        )
        _scan_lemma_token_matches(
            question,
            existing_texts_lower,
            lemma_index,
            consumed,
            found,
        )

        found.sort(key=lambda t: (t["start"], t["end"]))
        return found
    except Exception as ex:
        logger.warning("[DICT SPAN] scan_dictionary_surfaces failed: %s", ex)
        return []


_get_bundle(_DEFAULT_JSONL_STR)
