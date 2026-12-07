from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import rdflib

from dictionnaire.question_span_prep import build_preprocess_result
from dictionnaire.lemmatization_shared import normalize_and_lemmatize_text
from dictionnaire.shared_normalize import normalize_text
from dictionnaire.span_candidate_retrieval import (
    ChromaRetriever,
    RetrievalResult,
    RetrievedCandidate,
    SpanCandidates,
    TextEmbedder,
    rerank_source_for_span,
    retrieve_candidates_for_spans,
)
from entity_extraction.hybrid_extractor import extract_mentions_hybrid, extract_spans_for_chroma_retrieval
from entity_linking.anchor_selector import AnchorSelector, collect_final_useful_entities
from entity_linking.config import CrossEncoderRerankConfig, load_cross_encoder_rerank_config
from entity_linking.cross_encoder_reranker import rerank_span_candidates
from entity_linking.dictionary_paths import KG_DICTIONARY_JSONL
from entity_linking.dictionary_span_extractor import get_dictionary_index, scan_dictionary_surfaces
from entity_linking.kg_dictionary_fields import label_normalized_from_row
from entity_linking.entity_typer import type_retained_candidates
from entity_linking.kg_existence_validator import validate_candidates_against_active_kg
from entity_linking.person_whitelist import apply_person_whitelist_singleton_candidates, get_person_whitelist
from entity_linking.span_functional_typer import SpanFunctionalType, SpanFunctionalTyper
from entity_linking.structural_disambiguation import apply_structural_disambiguation_to_spans

from config import EMBEDDING_MODEL_NAME

log = logging.getLogger(__name__)


def _direct_property_hint_uris_from_typed_spans(typed_spans: list[Any]) -> list[str]:
    """Property URIs from functional typing direct_match (validated dictionary hits)."""
    uris: list[str] = []
    seen: set[str] = set()
    for row in typed_spans:
        if row.functional_type != SpanFunctionalType.PROPERTY_CANDIDATE:
            continue
        dm = row.direct_match
        if not dm or str(dm.get("type", "")).strip().lower() != "property":
            continue
        u = str(dm.get("uri", "")).strip()
        if u and u not in seen:
            seen.add(u)
            uris.append(u)
    return uris


_COUNT_PATTERN = re.compile(r"\b(how many|total number|count(?: of)?|number of)\b", re.IGNORECASE)
_BOOLEAN_PATTERN = re.compile(
    r"^\s*(is|are|was|were|do|does|did|has|have|had|can|could|will|would|should)\b",
    re.IGNORECASE,
)


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _remove_ranges(text: str, ranges: list[tuple[int, int]]) -> str:
    if not ranges:
        return normalize_text(text)
    parts: list[str] = []
    cursor = 0
    n = len(text)
    for start, end in sorted(ranges):
        st = max(0, min(int(start), n))
        ed = max(0, min(int(end), n))
        if st > cursor:
            parts.append(text[cursor:st])
        cursor = max(cursor, ed)
    if cursor < n:
        parts.append(text[cursor:])
    return normalize_text(" ".join(parts))


def _is_rule_based_span(span: Any) -> bool:
    pattern = str(getattr(span, "extraction_pattern", "") or "").strip().lower()
    return pattern.startswith("rule:") or pattern.endswith(":rule_based") or "+rule_based" in pattern


def _is_kg_dictionary_span(span: Any) -> bool:
    return str(getattr(span, "extraction_pattern", "") or "").strip() == "rule:kg_dictionary"


def _is_filter_value_entity(entity: dict[str, Any]) -> bool:
    functional = str(
        entity.get("type_functional")
        or entity.get("operational_type")
        or entity.get("functional_type")
        or ""
    ).strip().lower()
    return functional == "filter_value"


def _load_filter_value_field_index() -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    if not KG_DICTIONARY_JSONL.is_file():
        return index
    with KG_DICTIONARY_JSONL.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            if str(row.get("type", "")).strip().lower() != "filter_value":
                continue
            uri = str(row.get("uri", "")).strip()
            if not uri:
                continue
            index[uri] = {
                "property": str(row.get("property", "") or ""),
                "filter_role": str(row.get("filter_role", "") or ""),
            }
    return index


_FILTER_VALUE_FIELD_INDEX: dict[str, dict[str, str]] | None = None


def _filter_value_fields_for_uri(uri: str) -> dict[str, str]:
    global _FILTER_VALUE_FIELD_INDEX
    if _FILTER_VALUE_FIELD_INDEX is None:
        _FILTER_VALUE_FIELD_INDEX = _load_filter_value_field_index()
    return _FILTER_VALUE_FIELD_INDEX.get(str(uri or "").strip(), {})


def _filter_value_payload(entity: dict[str, Any]) -> dict[str, Any]:
    uri = str(entity.get("uri", "") or "").strip()
    fields = _filter_value_fields_for_uri(uri)
    return {
        "surface": entity.get("span") or entity.get("mention") or entity.get("span_text") or "",
        "uri": uri,
        "property": _fix_place_property(uri, entity.get("property") or fields.get("property", ""),
                                        entity.get("filter_role") or fields.get("filter_role", "")),
        "filter_role": entity.get("filter_role") or fields.get("filter_role", ""),
    }


def _fix_place_property(uri: str, prop: str, filter_role: str) -> str:
    """City fix C4 (KGQA_CITY_FIXES=1): kg_dictionary.jsonl gives covid:hasCity / covid:hasCountry for the places,
    the graph uses icontact.owl#hasCity / hasCountry. The dictionary file is not edited; unchanged when off."""
    import city_fixes

    return city_fixes.fix_filter_value_property(uri, prop, filter_role)


def _dictionary_direct_span_candidates(
    span: Any,
    *,
    entry: dict[str, str],
    functional_type: str,
) -> SpanCandidates:
    uri = str(entry.get("uri", "")).strip()
    label = str(entry.get("label", "") or span.text).strip()
    node_type = str(entry.get("node_type", "instance")).strip().lower() or "instance"
    cand = RetrievedCandidate(
        uri=uri,
        label=label,
        description=None,
        type=node_type,
        score=1.0,
        rank=1,
        indexed_text=normalize_text(span.text),
    )
    return SpanCandidates(
        span_text=span.text,
        normalized_span=normalize_text(span.normalized_text or span.text),
        lemmatized_span=normalize_and_lemmatize_text(span.text),
        char_start=span.char_start,
        char_end=span.char_end,
        candidates=[cand],
        functional_type=functional_type,
        diagnostics=["dictionary_direct_fast_path"],
        trace={
            "routing": "dictionary_direct",
            "linker_source": "dictionary_direct",
            "matching_strategy": "dictionary_direct",
            "span_functional_type": functional_type,
        },
    )


def _dedupe_rule_based_spans(spans: list[Any]) -> list[Any]:
    by_norm: dict[str, Any] = {}
    for span in spans:
        norm = normalize_text(str(getattr(span, "normalized_text", "") or getattr(span, "text", "")))
        if not norm:
            continue
        current = by_norm.get(norm)
        candidate_score = _safe_float(getattr(span, "score", None))
        current_score = _safe_float(getattr(current, "score", None)) if current is not None else None
        if current is None or (candidate_score or 0.0) > (current_score or 0.0):
            by_norm[norm] = span
    return list(by_norm.values())


def _summarize_list(values: list[Any]) -> str:
    preview = [str(v) for v in values[:3]]
    return f"count={len(values)} first3={preview}"


def _summarize_dict(values: dict[str, Any], selected_keys: list[str] | None = None) -> str:
    keys = sorted(values.keys())
    summary = {"keys": keys[:8]}
    if selected_keys:
        for key in selected_keys:
            if key in values:
                summary[key] = values.get(key)
    return str(summary)


def _summarize_text(value: str, limit: int = 80) -> str:
    text = (value or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _detect_question_category(question: str) -> str:
    q = (question or "").strip()
    if not q:
        return "undetected"
    if _COUNT_PATTERN.search(q):
        return "B_count"
    if _BOOLEAN_PATTERN.match(q):
        return "A_boolean"
    return "A_lookup"


def _ensure_root_logging() -> None:
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        )
    else:
        root_logger.setLevel(logging.INFO)


class EntityLinkingPipelineOrchestrator:
    """
    End-to-end entity extraction + linking orchestration.

    This class intentionally reuses existing extraction/retrieval/reranking modules and only
    adds thin integration/trace logic.
    """

    def __init__(
        self,
        *,
        top_k: int = 5,
        retriever: ChromaRetriever | None = None,
        embedder: TextEmbedder | None = None,
        config: CrossEncoderRerankConfig | None = None,
        kg_graph: rdflib.Graph | None = None,
    ) -> None:
        self.top_k = top_k
        self.config = config or load_cross_encoder_rerank_config()
        self.retriever = retriever or ChromaRetriever(
            top_k=top_k,
            collection_name=None,
        )
        self.embedder = embedder or TextEmbedder()
        log.info("[orchestrator] EMBEDDING_MODEL_NAME=%s", EMBEDDING_MODEL_NAME)
        self.anchor_selector = AnchorSelector()
        self.span_functional_typer = SpanFunctionalTyper()
        self._dictionary_uris, self._dictionary_labels = self._load_dictionary_index()
        self._dict_surface_index = get_dictionary_index(str(KG_DICTIONARY_JSONL))
        self._kg_graph = kg_graph

    @staticmethod
    def _load_dictionary_index() -> tuple[set[str], set[str]]:
        dictionary_path = KG_DICTIONARY_JSONL
        uris: set[str] = set()
        labels: set[str] = set()
        if not dictionary_path.is_file():
            return uris, labels
        with dictionary_path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                uri = str(row.get("uri", "")).strip()
                if uri:
                    uris.add(uri)
                label_norm = label_normalized_from_row(row)
                if label_norm:
                    labels.add(label_norm)
        return uris, labels

    def _exists_in_dictionary(self, uri: str, label: str) -> bool:
        if uri and uri in self._dictionary_uris:
            return True
        return normalize_text(label) in self._dictionary_labels

    def _lookup_dictionary_surface_entry(self, span_text: str) -> dict[str, str] | None:
        norm = normalize_text(span_text)
        if not norm:
            return None
        hit = self._dict_surface_index.get(norm)
        if hit:
            return {
                "uri": str(hit.get("uri", "")).strip(),
                "label": str(hit.get("label", "") or span_text).strip(),
                "node_type": str(hit.get("type", "instance")).strip().lower() or "instance",
            }
        lemma = normalize_and_lemmatize_text(span_text)
        if lemma and lemma != norm:
            hit = self._dict_surface_index.get(lemma)
            if hit:
                return {
                    "uri": str(hit.get("uri", "")).strip(),
                    "label": str(hit.get("label", "") or span_text).strip(),
                    "node_type": str(hit.get("type", "instance")).strip().lower() or "instance",
                }
        return None

    def _build_dictionary_uri_map(
        self,
        question: str,
        spans_for_retrieval: list[Any],
    ) -> dict[str, dict[str, str]]:
        """Normalized surface -> {uri, label, node_type} for dictionary-resolved anchors."""
        uri_map: dict[str, dict[str, str]] = {}
        for surf in scan_dictionary_surfaces(question, set()):
            if surf.get("is_literal"):
                continue
            norm = normalize_text(str(surf.get("text", "")))
            uri = str(surf.get("uri", "")).strip()
            if not norm or not uri:
                continue
            uri_map[norm] = {
                "uri": uri,
                "label": str(surf.get("label") or surf.get("text", "")).strip(),
                "node_type": str(surf.get("node_type") or "instance").strip().lower() or "instance",
            }
        for span in spans_for_retrieval:
            if not _is_kg_dictionary_span(span):
                continue
            norm = normalize_text(span.normalized_text or span.text)
            if norm in uri_map:
                continue
            entry = self._lookup_dictionary_surface_entry(span.text)
            if entry and entry.get("uri"):
                uri_map[norm] = entry
        return uri_map

    def _dictionary_direct_rerank_output(
        self,
        *,
        span: SpanCandidates,
        question_cleaned: str,
        question_normalized: str,
    ) -> dict[str, Any]:
        """Synthetic rerank payload for dictionary_direct spans (skip Chroma + cross-encoder)."""
        cand = span.candidates[0]
        candidate_row: dict[str, Any] = {
            "uri": cand.uri,
            "label": cand.label,
            "description": cand.description,
            "types": [cand.type] if cand.type else [],
            "chroma_score": 1.0,
            "initial_rank": 1,
            "source": "dictionary_direct",
            "linker_source": "dictionary_direct",
            "final_score": 1.0,
            "cross_encoder_score": None,
            "rank_after_rerank": 1,
        }
        span_metadata = {
            "normalized_span": span.normalized_span,
            "char_start": span.char_start,
            "char_end": span.char_end,
            "functional_type": span.functional_type,
            "retrieval_trace": span.trace,
            "retrieval_diagnostics": span.diagnostics,
        }
        kg_validation = validate_candidates_against_active_kg(
            candidates=[candidate_row],
            config=self.config,
        )
        typed_candidates = type_retained_candidates(list(kg_validation.get("candidates") or []))
        filtered = [dict(row) for row in typed_candidates]
        if not filtered:
            filtered = [dict(candidate_row)]
        top = filtered[0]
        return {
            "span_text": span.span_text,
            "question": question_cleaned,
            "normalized_question": question_normalized,
            "span_metadata": span_metadata,
            "candidates_before_rerank": [dict(candidate_row)],
            "candidates_after_rerank": [dict(candidate_row)],
            "kg_validation_applied": True,
            "candidates_before_kg_validation": [dict(candidate_row)],
            "candidates_after_kg_validation": filtered,
            "top1_uri": top.get("uri"),
            "top2_uri": None,
            "top1_score": top.get("final_score", 1.0),
            "top2_score": None,
            "margin_top1_top2": None,
            "is_potentially_ambiguous": False,
            "post_rerank_validation_status": "validated",
            "post_rerank_validation_reason": "dictionary_direct_fast_path",
            "valid_candidate_count": len(filtered),
            "trace": {
                "linker_source": "dictionary_direct",
                "cross_encoder_skipped": True,
                "cross_encoder_skip_reason": "dictionary_direct_fast_path",
                "kg_validation": kg_validation.get("trace", {}),
            },
        }

    def run(self, question: str, kg_graph: rdflib.Graph | None = None) -> dict[str, Any]:
        _ensure_root_logging()
        warnings: list[str] = []
        errors: list[str] = []
        question_category = _detect_question_category(question)
        log.info("[orchestrator] question_category=%s", question_category)

        result: dict[str, Any] = {
            "question_original": question,
            "question_normalized": "",
            "constraints_and_literals": {"items": [], "exclusion_ranges": []},
            "question_cleaned": "",
            "raw_spans": [],
            "merged_spans": [],
            "span_transforms": [],
            "candidate_generation": [],
            "functional_typing": [],
            "cross_encoder_reranking": [],
            "kg_validation_and_typing": [],
            "structural_disambiguation": {"applied": False, "reason": "not_evaluated", "details": []},
            "final_entities": [],
            "target_property_hints": [],
            "rejected_property_anchors": [],
            "anchor_entity": None,
            "persistent_ambiguity": {
                "detected": False,
                "ambiguous_spans": [],
                "user_choices": [],
            },
            "status": "failure",
            "warnings": warnings,
            "errors": errors,
        }

        if not (question or "").strip():
            errors.append("empty_question")
            return result

        link_graph = kg_graph if kg_graph is not None else self._kg_graph

        import v8_improvements as _v8

        import v10_fixes as _v10_q

        if _v8.enabled() or _v10_q.enabled():  # the question seen by the answer checks (v8; v10 fix C4); their graph
            _v8.set_current_question(question)
            _v8.register_graph(link_graph)

        # 1 + 2: question normalization and constraint/literal extraction
        t0 = time.perf_counter()
        log.info(
            "[span_extraction] enter | input_summary=%s",
            _summarize_text(question),
        )
        try:
            question_normalized = normalize_text(question)
            pre = build_preprocess_result(question_normalized)
            result["question_normalized"] = question_normalized
            result["constraints_and_literals"] = {
                "items": [asdict(item) for item in pre.constraint_spans],
                "exclusion_ranges": pre.exclusion_char_ranges,
            }
        except Exception as ex:
            errors.append(f"normalization_or_constraint_extraction_failed:{ex}")
            question_normalized = normalize_text(question)
            pre = None
            result["question_normalized"] = question_normalized

        # 3 + 4: question cleaning
        try:
            ranges = pre.exclusion_char_ranges if pre is not None else []
            question_cleaned = _remove_ranges(question_normalized, ranges)
            result["question_cleaned"] = question_cleaned
        except Exception as ex:
            warnings.append(f"question_cleaning_failed_fallback_to_normalized:{ex}")
            question_cleaned = question_normalized
            result["question_cleaned"] = question_cleaned

        # 5 + 6: span extraction and fusion/consolidation
        hybrid_payload: dict[str, Any] = {}
        spans_for_retrieval: list[Any] = []
        try:
            # Keep original casing for rule extraction (e.g., CamelCase class mentions).
            hybrid_payload = extract_mentions_hybrid(question, enable_ernie=False)
            graph_active = link_graph
            kg_whitelist_arg: dict[str, tuple[str, str]] | None = (
                get_person_whitelist(graph_active) if graph_active is not None else None
            )
            spans_for_retrieval, span_payload = extract_spans_for_chroma_retrieval(
                question,
                enable_ernie=False,
                kg_whitelist=kg_whitelist_arg,
            )
            for lit in span_payload.get("extracted_literals") or []:
                uri = str(lit.get("uri", "")).strip()
                if not uri:
                    continue
                surface = str(lit.get("surface_form", "")).strip()
                result["constraints_and_literals"]["items"].append(
                    {
                        "span": surface,
                        "surface_form": surface,
                        "text": surface,
                        "uri": uri,
                        "value": uri,
                        "literal_value": uri,
                        "node_type": "literal",
                    }
                )

            rule_mentions = [
                m
                for m in hybrid_payload.get("final_mentions", [])
                if str(m.get("source", "")).strip().lower() == "rule_based"
            ]
            mention_by_norm: dict[str, dict[str, Any]] = {}
            for mention in rule_mentions:
                norm = normalize_text(str(mention.get("normalized_text", "") or mention.get("text", "")))
                if not norm:
                    continue
                current = mention_by_norm.get(norm)
                mention_score = _safe_float(mention.get("score"))
                current_score = _safe_float((current or {}).get("score")) if current is not None else None
                if current is None or (mention_score or 0.0) > (current_score or 0.0):
                    mention_by_norm[norm] = mention

            rule_based_spans = [span for span in spans_for_retrieval if _is_rule_based_span(span)]
            spans_for_retrieval = _dedupe_rule_based_spans(rule_based_spans)

            result["raw_spans"] = [m.get("text") for m in mention_by_norm.values()]
            result["merged_spans"] = list(mention_by_norm.values())
            result["span_transforms"] = [
                {
                    "raw_span": m.get("text"),
                    "normalized_span": normalize_text(str(m.get("normalized_text", "") or m.get("text", ""))),
                    "lemmatized_span": normalize_and_lemmatize_text(str(m.get("text", ""))),
                }
                for m in mention_by_norm.values()
            ]
        except Exception as ex:
            errors.append(f"span_extraction_failed:{ex}")
        log.info(
            "[span_extraction] exit  | output_summary=%s | elapsed=%dms",
            _summarize_list(result.get("raw_spans", [])),
            int((time.perf_counter() - t0) * 1000),
        )

        dict_uri_map: dict[str, dict[str, str]] = {}
        try:
            dict_uri_map = self._build_dictionary_uri_map(question, spans_for_retrieval)
        except Exception as ex:
            warnings.append(f"dictionary_uri_map_failed:{ex}")

        # 6b: functional typing before retrieval
        t0 = time.perf_counter()
        log.info(
            "[functional_typing] enter | input_summary=%s",
            _summarize_list([getattr(s, "text", "") for s in spans_for_retrieval]),
        )
        typed_spans = self.span_functional_typer.type_spans(spans_for_retrieval)
        result["functional_typing"] = [
            {
                "span": row.span.text,
                "normalized_span": normalize_text(row.span.normalized_text or row.span.text),
                "char_start": row.span.char_start,
                "char_end": row.span.char_end,
                "functional_type": row.functional_type.value,
                "typing_reason": row.typing_reason,
                "literal_value": row.literal_value,
                "direct_match": row.direct_match,
            }
            for row in typed_spans
        ]
        log.info(
            "[functional_typing] exit  | output_summary=%s | elapsed=%dms",
            _summarize_list([row["functional_type"] for row in result["functional_typing"]]),
            int((time.perf_counter() - t0) * 1000),
        )

        property_hint_uris = _direct_property_hint_uris_from_typed_spans(typed_spans)
        result["property_hints_from_typing"] = [
            {"uri": u, "source": "direct_property_alias_match"} for u in property_hint_uris
        ]

        # 7: candidate generation with functional routing
        retrieval = RetrievalResult(query=question_cleaned, spans=[])
        try:
            t0 = time.perf_counter()
            log.info(
                "[chroma_retrieval] enter | input_summary=%s",
                _summarize_text(question_cleaned),
            )
            span_type_map = {
                (row.span.char_start, row.span.char_end, normalize_text(row.span.normalized_text or row.span.text)): row.functional_type.value
                for row in typed_spans
            }

            instance_typed = [
                row for row in typed_spans if row.functional_type == SpanFunctionalType.INSTANCE_CANDIDATE
            ]
            dictionary_direct_instance: list[SpanCandidates] = []
            chroma_instance_spans: list[Any] = []
            for row in instance_typed:
                span = row.span
                norm = normalize_text(span.normalized_text or span.text)
                entry = dict_uri_map.get(norm) if _is_kg_dictionary_span(span) else None
                node_type = str((entry or {}).get("node_type", "instance")).strip().lower()
                if (
                    entry
                    and str(entry.get("uri", "")).strip()
                    and node_type != "instance"
                ):
                    dictionary_direct_instance.append(
                        _dictionary_direct_span_candidates(
                            span,
                            entry=entry,
                            functional_type=row.functional_type.value,
                        )
                    )
                    log.info(
                        "[DICT FAST-PATH] %s → %s (skip Chroma+CE)",
                        span.text,
                        entry["uri"],
                    )
                else:
                    chroma_instance_spans.append(span)

            class_fallback_spans = [
                row.span
                for row in typed_spans
                if row.functional_type == SpanFunctionalType.CLASS_CANDIDATE and row.direct_match is None
            ]

            instance_retrieval = retrieve_candidates_for_spans(
                question=question_cleaned,
                spans=chroma_instance_spans,
                retriever=self.retriever,
                top_k=self.top_k,
                embedder=self.embedder,
                use_lexical_id_channel=True,
                span_functional_types=span_type_map,
            )
            class_retrieval = retrieve_candidates_for_spans(
                question=question_cleaned,
                spans=class_fallback_spans,
                retriever=self.retriever,
                top_k=self.top_k,
                embedder=self.embedder,
                use_lexical_id_channel=False,
                span_functional_types=span_type_map,
                metadata_type_filter="class",
            )
            property_chroma_spans = [
                row.span
                for row in typed_spans
                if row.functional_type == SpanFunctionalType.PROPERTY_CANDIDATE and row.direct_match is None
            ]
            property_retrieval = retrieve_candidates_for_spans(
                question=question_cleaned,
                spans=property_chroma_spans,
                retriever=self.retriever,
                top_k=self.top_k,
                embedder=self.embedder,
                use_lexical_id_channel=False,
                span_functional_types=span_type_map,
                metadata_type_filter="property",
            )
            named_individual_chroma_spans = [
                row.span
                for row in typed_spans
                if row.functional_type == SpanFunctionalType.NAMED_INDIVIDUAL_CANDIDATE
                and row.direct_match is None
            ]
            named_individual_retrieval = retrieve_candidates_for_spans(
                question=question_cleaned,
                spans=named_individual_chroma_spans,
                retriever=self.retriever,
                top_k=self.top_k,
                embedder=self.embedder,
                use_lexical_id_channel=False,
                span_functional_types=span_type_map,
                metadata_type_filter="named_individual",
            )
            filter_value_retrieval = retrieve_candidates_for_spans(
                question=question_cleaned,
                spans=named_individual_chroma_spans,
                retriever=self.retriever,
                top_k=self.top_k,
                embedder=self.embedder,
                use_lexical_id_channel=False,
                span_functional_types=span_type_map,
                metadata_type_filter="filter_value",
            )
            direct_spans: list[SpanCandidates] = []
            for row in typed_spans:
                if row.functional_type == SpanFunctionalType.LITERAL_CONSTRAINT:
                    direct_spans.append(
                        SpanCandidates(
                            span_text=row.span.text,
                            normalized_span=normalize_text(row.span.normalized_text or row.span.text),
                            lemmatized_span=normalize_and_lemmatize_text(row.span.text),
                            char_start=row.span.char_start,
                            char_end=row.span.char_end,
                            candidates=[],
                            functional_type=row.functional_type.value,
                            diagnostics=["literal_constraint_filter_only"],
                            trace={
                                "routing": "literal_constraint",
                                "typing_reason": row.typing_reason,
                                "literal_value": row.literal_value,
                                "span_functional_type": row.functional_type.value,
                            },
                        )
                    )
                    continue
                if row.direct_match is None:
                    continue
                cand = RetrievedCandidate(
                    uri=str(row.direct_match.get("uri", "")),
                    label=str(row.direct_match.get("label", "")),
                    description=(
                        str(row.direct_match.get("description"))
                        if row.direct_match.get("description") is not None
                        else None
                    ),
                    type=str(row.direct_match.get("type", "")) or None,
                    score=1.0,
                    rank=1,
                    indexed_text=normalize_text(row.span.text),
                )
                direct_spans.append(
                    SpanCandidates(
                        span_text=row.span.text,
                        normalized_span=normalize_text(row.span.normalized_text or row.span.text),
                            lemmatized_span=normalize_and_lemmatize_text(row.span.text),
                        char_start=row.span.char_start,
                        char_end=row.span.char_end,
                        candidates=[cand],
                        functional_type=row.functional_type.value,
                        diagnostics=[],
                        trace={
                            "routing": "direct_alias_lookup",
                            "typing_reason": row.typing_reason,
                            "span_functional_type": row.functional_type.value,
                        },
                    )
                )
            retrieval = RetrievalResult(
                query=question_cleaned,
                spans=[
                    *dictionary_direct_instance,
                    *instance_retrieval.spans,
                    *class_retrieval.spans,
                    *property_retrieval.spans,
                    *named_individual_retrieval.spans,
                    *filter_value_retrieval.spans,
                    *direct_spans,
                ],
            )
            if link_graph is not None:
                whitelist_targets = [
                    sc
                    for sc in retrieval.spans
                    if (sc.trace or {}).get("routing") != "dictionary_direct"
                ]
                apply_person_whitelist_singleton_candidates(
                    whitelist_targets,
                    get_person_whitelist(link_graph),
                )
            result["candidate_generation"] = [
                {
                    "span": span.span_text,
                    "normalized_span": span.normalized_span,
                    "lemmatized_span": span.lemmatized_span,
                    "chroma_query_text": (span.trace or {}).get("chroma_query_text"),
                    "functional_type": span.functional_type,
                    "candidates": [
                        {
                            "uri": cand.uri,
                            "label": cand.label,
                            "score": cand.score,
                            "rank": cand.rank,
                            "source": (span.trace or {}).get("linker_source")
                            or rerank_source_for_span(span),
                        }
                        for cand in span.candidates
                    ],
                    "diagnostics": list(span.diagnostics),
                    "trace": span.trace,
                }
                for span in retrieval.spans
            ]
        except Exception as ex:
            errors.append(f"candidate_generation_failed:{ex}")
        log.info(
            "[chroma_retrieval] exit  | output_summary=%s | elapsed=%dms",
            _summarize_list([span.span_text for span in retrieval.spans]),
            int((time.perf_counter() - t0) * 1000),
        )

        kg_graph = None
        try:
            from kg_config import load_kg_graph as _load_kg_graph_for_hints

            kg_graph, _kg_sig = _load_kg_graph_for_hints()
        except (FileNotFoundError, OSError, RuntimeError):
            kg_graph = None

        # 8 + 9: reranking, KG validation, typing
        span_outputs: list[dict[str, Any]] = []
        try:
            t0 = time.perf_counter()
            log.info(
                "[cross_encoder] enter | input_summary=%s",
                _summarize_list([span.span_text for span in retrieval.spans]),
            )
            for span in retrieval.spans:
                if str(span.functional_type).strip().lower() == SpanFunctionalType.LITERAL_CONSTRAINT.value:
                    result["cross_encoder_reranking"].append(
                        {
                            "span": span.span_text,
                            "functional_type": span.functional_type,
                            "status": "skipped_literal_constraint",
                            "reason": "literal_constraints_are_filter_only",
                        }
                    )
                    continue
                if (span.trace or {}).get("routing") == "dictionary_direct":
                    reranked = self._dictionary_direct_rerank_output(
                        span=span,
                        question_cleaned=question_cleaned,
                        question_normalized=result["question_normalized"],
                    )
                    span_outputs.append(reranked)
                    result["cross_encoder_reranking"].append(
                        {
                            "span": span.span_text,
                            "functional_type": span.functional_type,
                            "status": "skipped_dictionary_direct",
                            "reason": "dictionary_direct_fast_path",
                            "linker_source": "dictionary_direct",
                            "top1": reranked.get("top1_uri"),
                            "top1_score": reranked.get("top1_score"),
                        }
                    )
                    validations = {
                        row.get("uri"): row
                        for row in reranked.get("trace", {})
                        .get("kg_validation", {})
                        .get("candidate_validations", [])
                    }
                    kg_cands = reranked.get("candidates_after_kg_validation") or []
                    if not kg_cands:
                        continue
                    selected_rows = [kg_cands[0]]
                    for selected in selected_rows:
                        validation_row = validations.get(selected.get("uri"), {})
                        functional_type = str(selected.get("operational_type", "")).strip().lower()
                        result["kg_validation_and_typing"].append(
                            {
                                "span": reranked.get("span_text"),
                                "selected_candidate": {
                                    "uri": selected.get("uri"),
                                    "label": selected.get("label"),
                                    "score": selected.get("final_score"),
                                },
                                "uri": selected.get("uri"),
                                "label": selected.get("label"),
                                "type_functional": functional_type or "unknown",
                                "ontology_types": selected.get("types", []),
                                "exists_in_dictionary": self._exists_in_dictionary(
                                    str(selected.get("uri", "")),
                                    str(selected.get("label", "")),
                                ),
                                "exists_in_kg": bool(validation_row.get("exists_in_kg", False)),
                                "is_connected": bool(validation_row.get("is_connected", False)),
                                "dictionary_type": validation_row.get("dictionary_type"),
                                "validation_status": validation_row.get("kg_status", "unknown"),
                                "linker_source": "dictionary_direct",
                            }
                        )
                    continue
                ft = str(span.functional_type).strip().lower()
                reranked = rerank_span_candidates(
                    question=question_cleaned,
                    normalized_question=result["question_normalized"],
                    span_text=span.span_text,
                    span_metadata={
                        "normalized_span": span.normalized_span,
                        "char_start": span.char_start,
                        "char_end": span.char_end,
                        "functional_type": span.functional_type,
                        "retrieval_trace": span.trace,
                        "retrieval_diagnostics": span.diagnostics,
                    },
                    candidates=[
                        {
                            "uri": cand.uri,
                            "label": cand.label,
                            "description": cand.description,
                            "types": [cand.type] if cand.type else [],
                            "chroma_score": cand.score,
                            "initial_rank": cand.rank,
                            "source": rerank_source_for_span(span),
                        }
                        for cand in span.candidates
                    ],
                    config=self.config,
                    rdflib_graph=kg_graph,
                    validated_property_hint_uris=property_hint_uris if ft in {"instance", "class"} else None,
                )
                span_outputs.append(reranked)
                result["cross_encoder_reranking"].append(
                    {
                        "span": reranked.get("span_text"),
                        "functional_type": span.functional_type,
                        "candidates_before_rerank": reranked.get("candidates_before_rerank", []),
                        "candidates_after_rerank": reranked.get("candidates_after_rerank", []),
                        "top1": reranked.get("top1_uri"),
                        "top2": reranked.get("top2_uri"),
                        "top1_score": reranked.get("top1_score"),
                        "top2_score": reranked.get("top2_score"),
                        "margin_top1_top2": reranked.get("margin_top1_top2"),
                        "is_potentially_ambiguous": reranked.get("is_potentially_ambiguous", False),
                        "post_rerank_validation_status": reranked.get(
                            "post_rerank_validation_status", "rejected"
                        ),
                        "post_rerank_validation_reason": reranked.get("post_rerank_validation_reason"),
                        "structural_tiebreak_applied": reranked.get("structural_tiebreak_applied", False),
                        "structural_tiebreak_property_hints": reranked.get("structural_tiebreak_property_hints", []),
                        "structural_tiebreak_supported_candidates": reranked.get(
                            "structural_tiebreak_supported_candidates", []
                        ),
                        "ambiguous_candidates": reranked.get("ambiguous_candidates", []),
                        "linked_candidates_before_disambiguation": reranked.get(
                            "linked_candidates_before_disambiguation", []
                        ),
                        "property_hint_structural_tiebreak": (reranked.get("trace") or {}).get(
                            "property_hint_structural_tiebreak"
                        ),
                    }
                )

                validations = {
                    row.get("uri"): row
                    for row in reranked.get("trace", {})
                    .get("kg_validation", {})
                    .get("candidate_validations", [])
                }
                kg_cands = reranked.get("candidates_after_kg_validation") or []
                if not kg_cands:
                    continue
                emit_multi = bool(reranked.get("emit_all_kg_validated_for_span"))
                selected_rows = kg_cands if emit_multi else [kg_cands[0]]
                for selected in selected_rows:
                    validation_row = validations.get(selected.get("uri"), {})
                    functional_type = str(selected.get("operational_type", "")).strip().lower()
                    result["kg_validation_and_typing"].append(
                        {
                            "span": reranked.get("span_text"),
                            "selected_candidate": {
                                "uri": selected.get("uri"),
                                "label": selected.get("label"),
                                "score": selected.get("final_score"),
                            },
                            "uri": selected.get("uri"),
                            "label": selected.get("label"),
                            "type_functional": functional_type or "unknown",
                            "ontology_types": selected.get("types", []),
                            "exists_in_dictionary": self._exists_in_dictionary(
                                str(selected.get("uri", "")),
                                str(selected.get("label", "")),
                            ),
                            "exists_in_kg": bool(validation_row.get("exists_in_kg", False)),
                            "is_connected": bool(validation_row.get("is_connected", False)),
                            "dictionary_type": validation_row.get("dictionary_type"),
                            "validation_status": validation_row.get("kg_status", "unknown"),
                        }
                    )
            log.info(
                "[cross_encoder] exit  | output_summary=%s | elapsed=%dms",
                _summarize_list([row.get("span_text") for row in span_outputs]),
                int((time.perf_counter() - t0) * 1000),
            )
            log.info(
                "[kg_validation] exit  | output_summary=%s | elapsed=%dms",
                _summarize_list([row.get("uri") for row in result["kg_validation_and_typing"]]),
                int((time.perf_counter() - t0) * 1000),
            )
        except Exception as ex:
            errors.append(f"reranking_or_validation_failed:{ex}")

        # 10: structural disambiguation only when needed (inside module trigger logic)
        structural_spans: list[dict[str, Any]] = span_outputs
        try:
            t0 = time.perf_counter()
            log.info(
                "[structural_disambiguation] enter | input_summary=%s",
                _summarize_list([row.get("span_text") for row in span_outputs]),
            )
            structural_spans = apply_structural_disambiguation_to_spans(span_outputs, self.config)
            applied_count = sum(1 for span in structural_spans if span.get("was_structural_applied"))
            result["structural_disambiguation"] = {
                "applied": applied_count > 0,
                "reason": (
                    "applied_on_ambiguous_spans"
                    if applied_count > 0
                    else "skipped_by_trigger_or_unavailable_cache"
                ),
                "details": [
                    {
                        "span": span.get("span_text"),
                        "applied": span.get("was_structural_applied", False),
                        "reason": span.get("reason_applied_or_skipped"),
                        "semantic_gap": span.get("semantic_gap"),
                        "final_gap": span.get("final_gap"),
                        "ambiguity_flag": span.get("ambiguity_flag"),
                    }
                    for span in structural_spans
                ],
            }
            log.info(
                "[structural_disambiguation] exit  | output_summary=%s | elapsed=%dms",
                _summarize_dict(result["structural_disambiguation"], ["applied", "reason"]),
                int((time.perf_counter() - t0) * 1000),
            )
        except Exception as ex:
            warnings.append(f"structural_disambiguation_failed_or_skipped:{ex}")

        # 11: final useful entities
        t0 = time.perf_counter()
        log.info(
            "[final_selection] enter | input_summary=%s",
            _summarize_list([row.get("span_text") for row in structural_spans]),
        )
        final_entities = collect_final_useful_entities(structural_spans)
        unique_final: list[dict[str, Any]] = []
        seen_uri: set[str] = set()
        for entity in final_entities:
            uri = str(entity.get("uri", "")).strip()
            if not uri or uri in seen_uri:
                continue
            seen_uri.add(uri)
            functional = str(entity.get("operational_type", "")).strip().lower()
            unique_final.append(
                {
                    "span": entity.get("mention") or entity.get("span_text"),
                    "uri": uri,
                    "label": entity.get("label"),
                    "type_functional": functional or "unknown",
                    "property": entity.get("property"),
                    "filter_role": entity.get("filter_role"),
                    "score_summary": {
                        "cross_encoder_score": entity.get("cross_encoder_score"),
                        "final_score": entity.get("final_score"),
                        "final_gap": entity.get("final_gap"),
                    },
                    "operational_type": entity.get("operational_type"),
                    "mention": entity.get("mention"),
                    "final_score": entity.get("final_score"),
                }
            )
        filter_values = [_filter_value_payload(entity) for entity in unique_final if _is_filter_value_entity(entity)]
        anchor_entities = [entity for entity in unique_final if not _is_filter_value_entity(entity)]
        import v10_fixes as _v10

        if _v10.enabled():  # v10 fix C2: instances named by their identifier (IRI local name), not their label
            _id_graph = link_graph if link_graph is not None else _v8.get_graph()
            if _id_graph is not None:
                _id_entities = _v10.identifier_entities(question, _id_graph, {str(e.get("uri")) for e in unique_final})
                if _id_entities:
                    unique_final.extend(_id_entities)
                    anchor_entities = _id_entities + anchor_entities
                    warnings.append("v10_identifier_instance_linked")
                # v10 fix C1b (step 8): an individual named by its full label (>= 3 words, unique) is linked, and an
                # instance whose label lies inside that longer label (a person inside "Household of <person>") dropped
                _ll_entities = _v10.long_label_entities(question, _id_graph, {str(e.get("uri")) for e in unique_final})
                if _ll_entities:
                    unique_final.extend(_ll_entities)
                    anchor_entities = _ll_entities + anchor_entities
                    warnings.append("v10_long_label_instance_linked")
                _kept = _v10.drop_contained_instances(anchor_entities, question, _id_graph)
                if len(_kept) < len(anchor_entities):
                    _dropped = {str(e.get("uri")) for e in anchor_entities} - {str(e.get("uri")) for e in _kept}
                    anchor_entities = _kept
                    unique_final = [e for e in unique_final if str(e.get("uri")) not in _dropped]
                    warnings.append("v10_contained_instance_dropped")
        result["filter_values"] = filter_values
        result["final_entities"] = anchor_entities
        result["target_property_hints"] = [
            {
                "uri": entity.get("uri"),
                "label": entity.get("label"),
                "mention": entity.get("mention"),
                "score": entity.get("final_score"),
            }
            for entity in final_entities
            if str(entity.get("operational_type", "")).strip().lower() == "property"
        ]
        result["linking_diagnostics"] = {
            "raw_spans": list(result.get("raw_spans") or []),
            "merged_spans": result.get("merged_spans"),
            "property_hints": list(result.get("property_hints_from_typing") or []),
            "final_linked_entities": list(unique_final),
            "final_anchor_candidates": [
                e
                for e in unique_final
                if str(e.get("type_functional", "")).strip().lower() in {"instance", "class"}
            ],
        }
        log.info(
            "[final_selection] exit  | output_summary=%s | elapsed=%dms",
            _summarize_list([row.get("uri") for row in unique_final]),
            int((time.perf_counter() - t0) * 1000),
        )

        # 12: anchor selection
        try:
            t0 = time.perf_counter()
            log.info(
                "[anchor_selection] enter | input_summary=%s",
                _summarize_list([row.get("uri") for row in unique_final]),
            )
            anchor_payload = self.anchor_selector.select_anchor(
                question=question_cleaned,
                final_entities=anchor_entities,
                property_hints=result["target_property_hints"],
                trace=True,
            )
            anchor_entity = anchor_payload.get("anchor_entity")
            if anchor_entity is None and _v8.enabled():
                # v8 improvement 5: exact (normalised) label lookup with a type filter, only when it is unique
                _fb_graph = link_graph if link_graph is not None else _v8.get_graph()
                anchor_entity = _v8.exact_label_anchor(question, _fb_graph) if _fb_graph is not None else None
                if anchor_entity is not None:
                    warnings.append("v8_exact_label_fallback_anchor")
            result["rejected_property_anchors"] = list(anchor_payload.get("rejected_property_anchors") or [])
            result["anchor_entity"] = {
                **(anchor_entity or {}),
                "selection_trace": anchor_payload.get("trace", {}),
                "selection_warnings": anchor_payload.get("warnings", []),
            } if anchor_entity is not None else None
            if anchor_entity is None:
                errors.append("no_valid_instance_or_class_anchor_found")
            log.info(
                "[anchor_selection] exit  | output_summary=%s | elapsed=%dms",
                _summarize_dict(result.get("anchor_entity") or {}, ["uri", "functional_type", "reason"]),
                int((time.perf_counter() - t0) * 1000),
            )
        except Exception as ex:
            warnings.append(f"anchor_selection_failed:{ex}")

        # 13 + 14: persistent ambiguity and user choices
        ambiguous_spans: list[dict[str, Any]] = []
        user_choices: list[dict[str, Any]] = []
        for span in structural_spans:
            if not span.get("ambiguity_flag"):
                continue
            candidates = span.get("candidates_after_kg_validation") or []
            if len(candidates) < 2:
                continue
            ambiguous = {
                "span": span.get("span_text"),
                "reason": span.get("reason_applied_or_skipped"),
                "margin_top1_top2": span.get("final_gap"),
            }
            ambiguous_spans.append(ambiguous)
            user_choices.append(
                {
                    "span": span.get("span_text"),
                    "choices": [
                        {
                            "uri": cand.get("uri"),
                            "label": cand.get("label"),
                            "type_functional": str(cand.get("operational_type", "")).strip().lower()
                            or "unknown",
                            "ontology_types": cand.get("types", []),
                            "score": cand.get("final_score"),
                            "reason": "valid_kg_typed_candidate_after_full_pipeline",
                        }
                        for cand in candidates[:3]
                    ],
                }
            )

        result["persistent_ambiguity"] = {
            "detected": bool(ambiguous_spans),
            "ambiguous_spans": ambiguous_spans,
            "user_choices": user_choices,
        }

        if errors:
            result["status"] = "partial_success" if result["final_entities"] else "failure"
        elif warnings:
            result["status"] = "partial_success" if result["final_entities"] else "failure"
        else:
            result["status"] = "success" if result["final_entities"] else "partial_success"
        return result
