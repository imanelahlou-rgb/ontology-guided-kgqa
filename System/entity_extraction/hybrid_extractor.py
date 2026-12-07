"""
Hybrid mention extraction: rule-based n-gram spans + optional Hugging Face NER, then shared normalization and filtering.

Outputs are compatible with ``dictionnaire.span_candidate_retrieval.retrieve_candidates_for_spans``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from typing import Any

from dictionnaire.question_span_prep import (
    CandidateSpan,
    PreprocessResult,
    build_preprocess_result,
)
from dictionnaire.lemmatization_shared import normalize_and_lemmatize_text
from dictionnaire.shared_normalize import normalize_text

from entity_extraction import config
from entity_extraction.ernie_extractor import ErnieMentionExtractor
from entity_extraction.literal_extractor import extract_literal_entities
from entity_extraction.span_extractor import SpanExtractor

logger = logging.getLogger(__name__)

_ernie_singleton: ErnieMentionExtractor | None = None
CAMEL_CASE = re.compile(r"\b([A-Z][a-z]+(?:[A-Z][a-z]+)+)\b")

# "Does <subject> exhibit/have …" — subject lies between auxiliary and first stop verb (≤8 tokens).
INTERROGATIVE_AUX_DOES = frozenset({"does", "do", "did"})
_STOP_VERB_FOR_SUBJECT = frozenset(
    {
        "exhibit",
        "exhibits",
        "exhibiting",
        "have",
        "has",
        "having",
        "show",
        "shows",
        "showing",
        "display",
        "displays",
        "displaying",
        "possess",
        "possesses",
        "possessing",
        "manifest",
        "manifests",
        "manifesting",
        "suffer",
        "suffers",
        "suffering",
        "experience",
        "experiences",
        "experiencing",
        "carry",
        "carries",
        "carrying",
        "develop",
        "develops",
        "developing",
    }
)
_ARTICLE_START = frozenset({"a", "an", "the"})
_GENERIC_SUBJECT_ONLY = frozenset(
    {
        "person",
        "individual",
        "someone",
        "somebody",
        "everybody",
        "everyone",
        "anyone",
        "patient",
        "subject",
        "one",
        "people",
        "individuals",
    }
)


def _token_word_casefold(tok: str) -> str:
    return re.sub(r"[^\w]", "", tok).casefold()


def _extract_does_pattern_mentions(pre: PreprocessResult) -> list[dict[str, Any]]:
    """Subject NP between Does/Do/Did and first stop verb (stop index ≤ 8)."""
    tokens = pre.tokens
    offsets = pre.token_offsets
    if len(tokens) < 3:
        return []
    if _token_word_casefold(tokens[0]) not in INTERROGATIVE_AUX_DOES:
        return []
    stop_idx: int | None = None
    limit = min(len(tokens), 9)
    for i in range(1, limit):
        if _token_word_casefold(tokens[i]) in _STOP_VERB_FOR_SUBJECT:
            stop_idx = i
            break
    if stop_idx is None or stop_idx <= 1:
        return []
    subj_start_tok = 1
    subj_end_tok = stop_idx - 1
    subj_tokens = tokens[subj_start_tok : subj_end_tok + 1]
    if not subj_tokens:
        return []
    if _token_word_casefold(subj_tokens[0]) in _ARTICLE_START:
        return []
    words = [_token_word_casefold(t) for t in subj_tokens]
    words = [w for w in words if w]
    if words and all(w in _GENERIC_SUBJECT_ONLY for w in words):
        return []
    char_start = offsets[subj_start_tok][0]
    char_end = offsets[subj_end_tok][1]
    subj_text = pre.original_text[char_start:char_end].strip()
    if not subj_text:
        return []
    return [
        {
            "text": subj_text,
            "normalized_text": normalize_text(subj_text),
            "lemmatized_text": normalize_and_lemmatize_text(subj_text),
            "source": "rule:does_pattern",
            "start": char_start,
            "end": char_end,
            "label": "does_pattern",
            "extraction_pattern": "rule:does_pattern",
            "score": None,
        }
    ]


def _get_ernie_singleton() -> ErnieMentionExtractor:
    """
    Lazy shared extractor instance (one load per process).

    Call only when ``enable_ernie`` is true at the hybrid layer; ``config.ENABLE_ERNIE_EXTRACTION``
    only sets the default for callers that do not pass an explicit flag.
    """
    global _ernie_singleton
    if _ernie_singleton is None:
        _ernie_singleton = ErnieMentionExtractor(
            model_name_or_path=config.ERNIE_MODEL_NAME_OR_PATH,
            device=config.ERNIE_DEVICE,
            aggregation_strategy=config.ERNIE_AGGREGATION_STRATEGY,
        )
    return _ernie_singleton


def _copy_span(span: CandidateSpan) -> CandidateSpan:
    """Shallow copy so filter mutations do not affect cached rule-based results."""
    return replace(span, dropped_reasons=[], kept=True)


def _resolve_char_span(
    question: str,
    surface: str,
    start_hint: int | None,
    end_hint: int | None,
) -> tuple[int, int] | None:
    """Map a mention surface to character offsets in the original question."""
    st = surface.strip()
    if not st:
        return None
    if (
        start_hint is not None
        and end_hint is not None
        and 0 <= start_hint < end_hint <= len(question)
    ):
        chunk = question[start_hint:end_hint].strip()
        if chunk.casefold() == st.casefold():
            return (start_hint, end_hint)
    low = question.casefold()
    idx = low.find(st.casefold())
    if idx >= 0:
        return (idx, idx + len(st))
    return None


def _char_span_to_tokens(pre: PreprocessResult, char_start: int, char_end: int) -> tuple[int, int, int]:
    """Find inclusive token indices covering ``[char_start, char_end)``."""
    ts: int | None = None
    te: int | None = None
    for i, (a, b) in enumerate(pre.token_offsets):
        if min(b, char_end) > max(a, char_start):
            if ts is None:
                ts = i
            te = i
    if ts is None or te is None:
        return 0, 0, 1
    return ts, te, te - ts + 1


def _subtract_overlaps(
    base_start: int,
    base_end: int,
    blockers: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return uncovered subranges of ``[base_start, base_end)`` after removing overlaps."""
    if base_start >= base_end:
        return []
    uncovered: list[tuple[int, int]] = [(base_start, base_end)]
    for b_start, b_end in sorted(blockers):
        if b_start >= b_end:
            continue
        next_uncovered: list[tuple[int, int]] = []
        for u_start, u_end in uncovered:
            if b_end <= u_start or b_start >= u_end:
                next_uncovered.append((u_start, u_end))
                continue
            if u_start < b_start:
                next_uncovered.append((u_start, b_start))
            if b_end < u_end:
                next_uncovered.append((b_end, u_end))
        uncovered = next_uncovered
        if not uncovered:
            break
    return uncovered


def _dict_to_candidate_span(
    pre: PreprocessResult,
    mention: dict[str, Any],
) -> CandidateSpan | None:
    """Build a ``CandidateSpan`` from an ERNIE/NER mention dict."""
    text = (mention.get("text") or "").strip()
    if not text:
        return None
    norm = normalize_text((mention.get("normalized_text") or text))
    start_hint = mention.get("start")
    end_hint = mention.get("end")
    aligned = _resolve_char_span(pre.original_text, text, start_hint, end_hint)
    if aligned is None:
        return None
    char_start, char_end = aligned
    ts, te, gram = _char_span_to_tokens(pre, char_start, char_end)
    pattern = mention.get("extraction_pattern")
    if not pattern:
        label = mention.get("label") or "ner"
        pattern = f"ernie:{label}"
    else:
        pattern = str(pattern)
    return CandidateSpan(
        text=text,
        normalized_text=norm,
        token_start=ts,
        token_end=te,
        char_start=char_start,
        char_end=char_end,
        gram_size=gram,
        extraction_pattern=pattern,
        dropped_reasons=[],
        kept=True,
    )


def _rule_span_to_mention_dict(span: CandidateSpan) -> dict[str, Any]:
    return {
        "text": span.text,
        "normalized_text": span.normalized_text,
        "lemmatized_text": normalize_and_lemmatize_text(span.text),
        "source": "rule_based",
        "start": span.char_start,
        "end": span.char_end,
        "label": span.extraction_pattern,
        "score": None,
    }


def _ernie_dict_to_public_mention(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    out["normalized_text"] = normalize_text(out.get("text") or "")
    out["lemmatized_text"] = normalize_and_lemmatize_text(out.get("text") or "")
    return out


def _extract_camelcase_mentions(question: str) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for match in CAMEL_CASE.finditer(question):
        raw = match.group(0)
        normalized = re.sub(r"([A-Z])", r" \1", raw).strip().lower()
        spans.append(
            {
                "text": raw,
                "normalized_text": normalize_text(normalized),
                "source": "rule_camelcase",
                "start": match.start(),
                "end": match.end(),
                "label": "class",
                "score": None,
            }
        )
    return spans


def extract_mentions_hybrid(
    question: str,
    debug: bool = False,
    enable_rule_based: bool | None = None,
    enable_ernie: bool | None = None,
    *,
    ernie_extractor: ErnieMentionExtractor | None = None,
) -> dict[str, Any]:
    """
    Extract mentions from rule-based spans, optional NER, merge, normalize, filter, and dedupe.

    Normalization uses ``dictionnaire.shared_normalize.normalize_text`` (same as Chroma lookup).

    When ``enable_rule_based`` / ``enable_ernie`` are omitted, ``entity_extraction.config`` defaults apply.

    Returns keys:
        ``question``, ``rule_based_mentions``, ``ernie_mentions``, ``merged_mentions_raw``,
        ``merged_mentions_normalized``, ``removed_mentions``, ``final_mentions``, ``debug_trace``.
    """
    rb = enable_rule_based if enable_rule_based is not None else config.ENABLE_RULE_BASED_EXTRACTION
    er = enable_ernie if enable_ernie is not None else config.ENABLE_ERNIE_EXTRACTION

    debug_trace: list[dict[str, Any]] = []
    empty = {
        "question": question,
        "rule_based_mentions": [],
        "ernie_mentions": [],
        "merged_mentions_raw": [],
        "merged_mentions_normalized": [],
        "removed_mentions": [],
        "final_mentions": [],
        "debug_trace": debug_trace,
    }
    if not (question or "").strip():
        debug_trace.append({"stage": "init", "detail": "empty_question"})
        return empty

    pre = build_preprocess_result(question)
    debug_trace.append(
        {
            "stage": "preprocess",
            "normalized_question": pre.normalized_text,
            "n_tokens": len(pre.tokens),
            "exclusion_ranges": pre.exclusion_char_ranges,
        }
    )

    rule_based_mentions: list[dict[str, Any]] = []
    extractor_trace: dict[str, Any] | None = None
    if rb:
        extractor_trace = SpanExtractor().extract_with_trace(question)
        for item in extractor_trace.get("final_spans", []):
            aligned = _resolve_char_span(
                pre.original_text,
                str(item.get("text", "")),
                None,
                None,
            )
            if aligned is None:
                continue
            rule_based_mentions.append(
                {
                    "text": str(item.get("text", "")),
                    "normalized_text": str(item.get("normalized", "")),
                    "lemmatized_text": normalize_and_lemmatize_text(str(item.get("text", ""))),
                    "source": item.get("source", "kg_rule"),
                    "start": aligned[0],
                    "end": aligned[1],
                    "label": f"kg:{item.get('type', 'concept')}",
                    "score": None,
                }
            )
        debug_trace.append(
            {
                "stage": "rule_based",
                "kept_count": len(rule_based_mentions),
                "span_summary": [m["text"] for m in rule_based_mentions],
                "structured_constraints": (extractor_trace or {}).get("structured_constraints", []),
            }
        )
    else:
        debug_trace.append({"stage": "rule_based", "skipped": True})

    camelcase_mentions = _extract_camelcase_mentions(question)
    if camelcase_mentions:
        rule_based_mentions.extend(camelcase_mentions)
        debug_trace.append(
            {
                "stage": "camelcase_rule",
                "kept_count": len(camelcase_mentions),
                "span_summary": [m["text"] for m in camelcase_mentions],
            }
        )

    does_pattern_mentions = _extract_does_pattern_mentions(pre)
    if does_pattern_mentions:
        rule_based_mentions.extend(does_pattern_mentions)
        debug_trace.append(
            {
                "stage": "does_pattern_rule",
                "kept_count": len(does_pattern_mentions),
                "span_summary": [m["text"] for m in does_pattern_mentions],
            }
        )

    ernie_mentions: list[dict[str, Any]] = []
    ernie_trace: dict[str, Any] = {"stage": "ernie"}
    if er:
        ext = ernie_extractor if ernie_extractor is not None else _get_ernie_singleton()
        try:
            raw_ernie = ext.extract(
                question,
                max_mentions=config.ERNIE_MAX_MENTIONS,
                debug=debug,
            )
            ernie_mentions = [_ernie_dict_to_public_mention(x) for x in raw_ernie]
        except Exception as ex:  # pragma: no cover
            logger.exception("ERNIE extraction raised unexpectedly: %s", ex)
            ernie_trace["error"] = repr(ex)
        ernie_trace["count"] = len(ernie_mentions)
        ernie_trace["surface_forms"] = [m["text"] for m in ernie_mentions]
        debug_trace.append(ernie_trace)
    else:
        ernie_trace["skipped"] = True
        ernie_trace["count"] = 0
        debug_trace.append(ernie_trace)

    merged_raw = [*rule_based_mentions, *[dict(m) for m in ernie_mentions]]
    for m in merged_raw:
        if "normalized_text" not in m or m.get("normalized_text") is None:
            m["normalized_text"] = normalize_text(m.get("text") or "")
        if "lemmatized_text" not in m or m.get("lemmatized_text") is None:
            m["lemmatized_text"] = normalize_and_lemmatize_text(m.get("text") or "")

    merged_normalized = [dict(m) for m in merged_raw]
    debug_trace.append(
        {
            "stage": "merge_normalize",
            "raw_count": len(merged_raw),
            "samples": [
                {"text": m.get("text"), "normalized": m.get("normalized_text")} for m in merged_raw[:8]
            ],
        }
    )

    combined_spans: list[CandidateSpan] = []
    sources_by_id: dict[int, set[str]] = {}

    if rb:
        for raw_m in rule_based_mentions:
            base = {
                "text": raw_m.get("text"),
                "normalized_text": raw_m.get("normalized_text"),
                "source": "rule_based",
                "start": raw_m.get("start"),
                "end": raw_m.get("end"),
                "label": raw_m.get("label"),
                "score": None,
            }
            csp = _dict_to_candidate_span(pre, base)
            if csp is None:
                continue
            if csp.extraction_pattern.startswith("rule:"):
                pass
            else:
                csp = replace(csp, extraction_pattern=f"rule:{csp.extraction_pattern}")
            combined_spans.append(csp)
            sources_by_id.setdefault(id(csp), set()).add("rule_based")

    rule_ranges = sorted(
        [
            (int(sp.char_start), int(sp.char_end))
            for sp in combined_spans
            if "rule_based" in sources_by_id.get(id(sp), set())
        ]
    )

    if er:
        for raw_m in ernie_mentions:
            text = str(raw_m.get("text") or "")
            base_start = raw_m.get("start")
            base_end = raw_m.get("end")
            aligned = _resolve_char_span(pre.original_text, text, base_start, base_end)
            if aligned is None:
                debug_trace.append(
                    {
                        "stage": "ernie_align",
                        "dropped": raw_m.get("text"),
                        "reason": "char_span_unresolved",
                    }
                )
                continue
            ernie_start, ernie_end = aligned
            uncovered_ranges = _subtract_overlaps(ernie_start, ernie_end, rule_ranges)
            if not uncovered_ranges:
                debug_trace.append(
                    {
                        "stage": "fusion_overlap",
                        "text": text,
                        "start": ernie_start,
                        "end": ernie_end,
                        "action": "dropped_ernie_full_overlap_with_rule_based",
                    }
                )
                continue

            if uncovered_ranges != [(ernie_start, ernie_end)]:
                debug_trace.append(
                    {
                        "stage": "fusion_overlap",
                        "text": text,
                        "start": ernie_start,
                        "end": ernie_end,
                        "action": "trimmed_ernie_partial_overlap_with_rule_based",
                        "kept_ranges": uncovered_ranges,
                    }
                )

            for seg_start, seg_end in uncovered_ranges:
                seg_text = pre.original_text[seg_start:seg_end].strip()
                if not seg_text:
                    continue
                base = {
                    "text": seg_text,
                    "normalized_text": None,
                    "source": "ernie",
                    "start": seg_start,
                    "end": seg_end,
                    "label": raw_m.get("label"),
                    "score": raw_m.get("score"),
                }
                csp = _dict_to_candidate_span(pre, base)
                if csp is None:
                    continue
                combined_spans.append(csp)
                sources_by_id.setdefault(id(csp), set()).add("ernie")

    removed_mentions: list[dict[str, Any]] = []
    kept_spans = [s for s in combined_spans if normalize_text(s.text)]
    debug_trace.append(
        {
            "stage": "filter",
            "kept": len(kept_spans),
            "dropped": 0,
            "note": "legacy n-gram span filtering disabled; primary KG extractor is authoritative",
        }
    )

    # Deduplicate primarily on normalized_text; merge provenance and keep richest surface form.
    by_norm: dict[str, list[CandidateSpan]] = {}
    for sp in kept_spans:
        key = normalize_text(sp.normalized_text)
        by_norm.setdefault(key, []).append(sp)

    final_mentions: list[dict[str, Any]] = []
    for norm_key, group in sorted(by_norm.items(), key=lambda x: x[0]):
        merged_sources: set[str] = set()
        for sp in group:
            merged_sources |= sources_by_id.get(id(sp), set())
            parsed = _sources_from_extraction_pattern(sp.extraction_pattern)
            merged_sources |= parsed
        best = max(group, key=lambda s: (len(s.text.strip()), -abs(s.char_end - s.char_start)))
        src_field = "rule_based" if "rule_based" in merged_sources else "ernie"
        final_mentions.append(
            {
                "text": best.text,
                "normalized_text": norm_key,
                "lemmatized_text": normalize_and_lemmatize_text(best.text),
                "source": src_field,
                "start": best.char_start,
                "end": best.char_end,
                "label": best.extraction_pattern,
                "score": None,
            }
        )

    debug_trace.append(
        {
            "stage": "dedupe",
            "unique_normalized": len(final_mentions),
        }
    )

    return {
        "question": question,
        "rule_based_mentions": rule_based_mentions,
        "ernie_mentions": ernie_mentions,
        "merged_mentions_raw": merged_raw,
        "merged_mentions_normalized": merged_normalized,
        "removed_mentions": removed_mentions,
        "final_mentions": final_mentions,
        "debug_trace": debug_trace,
    }


def _candidate_spans_from_person_surfaces(
    pre: PreprocessResult,
    surfaces: list[tuple[str, int, int]],
    extraction_pattern: str,
) -> list[CandidateSpan]:
    """Build rule-tagged ``CandidateSpan`` rows for KG whitelist / regex person surfaces."""
    out: list[CandidateSpan] = []
    for text, cs, ce in surfaces:
        text = text.strip()
        if not text:
            continue
        cs = max(0, min(int(cs), len(pre.original_text)))
        ce = max(cs, min(int(ce), len(pre.original_text)))
        ts, te, gram = _char_span_to_tokens(pre, cs, ce)
        norm = normalize_text(text)
        out.append(
            CandidateSpan(
                text=text,
                normalized_text=norm,
                token_start=ts,
                token_end=te,
                char_start=cs,
                char_end=ce,
                gram_size=gram,
                extraction_pattern=extraction_pattern,
                dropped_reasons=[],
                kept=True,
            )
        )
    return out


def _candidate_spans_from_final_mentions(
    pre: PreprocessResult, final_mentions: list[dict[str, Any]]
) -> list[CandidateSpan]:
    """Rebuild ``CandidateSpan`` objects for Chroma retrieval (downstream contract)."""
    out: list[CandidateSpan] = []
    for m in final_mentions:
        text = (m.get("text") or "").strip()
        norm = normalize_text(m.get("normalized_text") or text)
        cs = int(m.get("start") or 0)
        ce = int(m.get("end") or 0)
        ts, te, gram = _char_span_to_tokens(pre, cs, ce)
        src = m.get("source")
        if isinstance(src, list):
            pat = "hybrid:" + "+".join(sorted(str(x) for x in src))
        else:
            pat = f"hybrid:{src}"
        out.append(
            CandidateSpan(
                text=text,
                normalized_text=norm,
                token_start=ts,
                token_end=te,
                char_start=cs,
                char_end=ce,
                gram_size=gram,
                extraction_pattern=pat,
                dropped_reasons=[],
                kept=True,
            )
        )
    return out


def _sources_from_extraction_pattern(pattern: str) -> set[str]:
    if pattern.startswith("rule:"):
        return {"rule_based"}
    if pattern.startswith("ernie:"):
        return {"ernie"}
    if pattern.startswith("hybrid:"):
        parts = pattern.split(":", 1)[-1].split("+")
        return {p for p in parts if p in ("rule_based", "ernie")}
    return set()


def extract_spans_for_chroma_retrieval(
    question: str,
    *,
    debug: bool = False,
    enable_rule_based: bool | None = None,
    enable_ernie: bool | None = None,
    ernie_extractor: ErnieMentionExtractor | None = None,
    kg_whitelist: dict[str, tuple[str, str]] | None = None,
) -> tuple[list[CandidateSpan], dict[str, Any]]:
    """
    Run hybrid extraction respecting module config when flags are omitted.

    Returns candidate spans suitable for ``retrieve_candidates_for_spans``, plus the hybrid dict
    for optional logging.

    ``kg_whitelist``: accepted for backward compatibility with callers; span detection uses
    ``kg_dictionary.jsonl`` via ``scan_dictionary_surfaces``. Regex person fallback runs only
    if the dictionary scan finds no surfaces.
    """
    payload = extract_mentions_hybrid(
        question,
        debug=debug,
        enable_rule_based=enable_rule_based,
        enable_ernie=enable_ernie,
        ernie_extractor=ernie_extractor,
    )
    pre = build_preprocess_result(question)
    spans = _candidate_spans_from_final_mentions(pre, payload["final_mentions"])

    _ = kg_whitelist  # Callers still pass graph-derived whitelist; dictionary spans do not use it.

    from entity_linking.dictionary_span_extractor import scan_dictionary_surfaces
    from entity_linking.person_whitelist import scan_regex_person_surfaces

    existing_lower = {s.text.strip().lower() for s in spans}
    wl_spans = scan_dictionary_surfaces(question=question, existing_texts_lower=existing_lower)
    anchor_spans = [s for s in wl_spans if not s.get("is_literal")]
    literal_spans = [s for s in wl_spans if s.get("is_literal")]
    payload["extracted_literals"] = [
        {
            "surface_form": str(s.get("text", "")).strip(),
            "uri": str(s.get("uri", "")).strip(),
            "label": str(s.get("label", "")).strip(),
            "node_type": "literal",
        }
        for s in literal_spans
        if str(s.get("uri", "")).strip()
    ]

    if not anchor_spans:
        person_surfaces = scan_regex_person_surfaces(question, existing_lower)
        pattern = "rule:person_regex"
    else:
        person_surfaces = [
            (str(s["text"]), int(s["start"]), int(s["end"])) for s in anchor_spans
        ]
        pattern = "rule:kg_dictionary"

    person_spans = _candidate_spans_from_person_surfaces(pre, person_surfaces, pattern)
    merged: list[CandidateSpan] = []
    seen_norm: set[str] = set()
    for sp in person_spans + spans:
        key = normalize_text(sp.normalized_text or sp.text).strip().lower()
        if not key or key in seen_norm:
            continue
        seen_norm.add(key)
        merged.append(sp)

    # Inject literal entities (cities, sex, symptoms, outcomes)
    literal_hits = extract_literal_entities(question)
    existing_lit_uris = {
        l.get("uri", "") for l in payload.get("extracted_literals", [])
    }
    for lit in literal_hits:
        if lit["uri"] not in existing_lit_uris:
            payload.setdefault("extracted_literals", []).append(lit)
            existing_lit_uris.add(lit["uri"])

    return merged, payload


def extract_candidate_spans_hybrid_for_chroma(
    question: str,
    *,
    debug: bool = False,
) -> tuple[list[CandidateSpan], dict[str, Any]]:
    """
    Convenience alias: hybrid spans + trace using ``entity_extraction.config`` flags.
    """
    return extract_spans_for_chroma_retrieval(question, debug=debug)


def legacy_extract_candidate_spans_from_question_only(
    question: str,
) -> list[CandidateSpan]:
    """Rule-based only using primary KG extractor."""
    spans, _payload = extract_spans_for_chroma_retrieval(
        question,
        enable_ernie=False,
        enable_rule_based=True,
    )
    return spans
