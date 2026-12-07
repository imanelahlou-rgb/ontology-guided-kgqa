from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from sentence_transformers import CrossEncoder

from dictionnaire.shared_normalize import normalize_text
from dictionnaire.span_candidate_retrieval import RetrievalResult, rerank_source_for_span
from entity_linking.anchor_selector import AnchorSelector, collect_final_useful_entities
from entity_linking.config import CrossEncoderRerankConfig, load_cross_encoder_rerank_config
from entity_linking.entity_typer import type_retained_candidates
from entity_linking.span_functional_typer import SpanFunctionalTyper
from entity_linking.kg_existence_validator import validate_candidates_against_active_kg
from entity_linking.property_hint_structural_disambiguation import (
    compute_tie_band_candidates,
    resolve_ambiguous_anchor_with_property_hint,
)
from entity_linking.structural_disambiguation import apply_structural_disambiguation_to_spans

logger = logging.getLogger(__name__)

GENERIC_INSTANCE_PREFIXES = (
    "Manifestation_",
    "calendar_day_",
    "duration_measure_",
    "State_person_",
    "durationAge_",
)
_INSTANCE_ID_PATTERN_RE = re.compile(r"\b[a-z]+[\s_-]?\d{2,}\b|\b[a-z0-9]*\d+[a-z0-9]*\b", flags=re.IGNORECASE)
_PERSON_NAME_TOKEN_RE = re.compile(r"[A-Z][a-z]+")

_cross_encoder_singleton: CrossEncoder | None = None
_cross_encoder_singleton_model_name: str | None = None


@lru_cache(maxsize=1)
def _alias_lexicon_singleton() -> SpanFunctionalTyper:
    """Reuse kg_dictionary.jsonl alias indexes across spans (loads jsonl once)."""
    return SpanFunctionalTyper()


@dataclass(slots=True)
class CandidateForRerank:
    uri: str
    label: str
    aliases: list[str]
    description: str | None
    types: list[str]
    chroma_score: float | None
    initial_rank: int | None
    metadata: dict[str, Any]


def _to_float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_types(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    if isinstance(raw, (list, tuple, set)):
        out: list[str] = []
        for item in raw:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                out.append(text)
        return out
    text = str(raw).strip()
    return [text] if text else []


def _normalize_aliases(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    if isinstance(raw, (list, tuple, set)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return []


def _candidate_from_mapping(candidate: dict[str, Any], fallback_rank: int) -> CandidateForRerank:
    initial_rank = candidate.get("initial_rank", candidate.get("rank", fallback_rank))
    return CandidateForRerank(
        uri=str(candidate.get("uri", "")),
        label=str(candidate.get("label", "")),
        aliases=_normalize_aliases(candidate.get("aliases") or candidate.get("synonyms")),
        description=str(candidate["description"]) if candidate.get("description") is not None else None,
        types=_normalize_types(candidate.get("types", candidate.get("type"))),
        chroma_score=_to_float_or_none(
            candidate.get("chroma_score", candidate.get("score"))
        ),
        initial_rank=int(initial_rank) if isinstance(initial_rank, int) else fallback_rank,
        metadata=dict(candidate),
    )


def _deduplicate_candidates_by_uri(
    candidates: list[CandidateForRerank],
) -> tuple[list[CandidateForRerank], dict[str, int]]:
    """
    Keep exactly one representation per URI before cross-encoder scoring.

    Canonical representative selection priority:
    1) higher chroma_score
    2) lower initial_rank
    3) first-seen order
    """
    grouped: dict[str, CandidateForRerank] = {}
    duplicates_removed = 0

    def _rank_value(value: int | None) -> int:
        return value if isinstance(value, int) else 10**9

    def _is_better(candidate: CandidateForRerank, current: CandidateForRerank) -> bool:
        candidate_score = candidate.chroma_score if candidate.chroma_score is not None else float("-inf")
        current_score = current.chroma_score if current.chroma_score is not None else float("-inf")
        if candidate_score != current_score:
            return candidate_score > current_score
        return _rank_value(candidate.initial_rank) < _rank_value(current.initial_rank)

    for candidate in candidates:
        uri = candidate.uri.strip()
        if not uri:
            # No stable URI key -> keep candidate as-is.
            uri = f"__no_uri__{id(candidate)}"
        existing = grouped.get(uri)
        if existing is None:
            grouped[uri] = candidate
            continue

        duplicates_removed += 1
        best = candidate if _is_better(candidate, existing) else existing
        other = existing if best is candidate else candidate

        # Keep optional alias info internally, but never as separate rerank candidates.
        merged_aliases: list[str] = []
        for alias in [*best.aliases, *other.aliases]:
            if alias and alias not in merged_aliases:
                merged_aliases.append(alias)

        merged_types: list[str] = []
        for type_value in [*best.types, *other.types]:
            if type_value and type_value not in merged_types:
                merged_types.append(type_value)

        best.aliases = merged_aliases
        best.types = merged_types
        best.metadata["aliases"] = merged_aliases
        grouped[uri] = best

    return list(grouped.values()), {
        "input_count": len(candidates),
        "deduplicated_count": len(grouped),
        "duplicates_removed": duplicates_removed,
    }


def _build_query_context(question: str, normalized_question: str | None, span_text: str) -> str:
    chosen_question = (normalized_question or "").strip() or question.strip()
    return f"Question: {chosen_question} | Span: {span_text.strip()}"


def _build_candidate_context(candidate: CandidateForRerank) -> str:
    parts = [f"Candidate: {candidate.label or '<missing_label>'}"]
    if candidate.types:
        parts.append(f"Type: {', '.join(candidate.types)}")
    if candidate.aliases:
        parts.append(f"Aliases: {', '.join(candidate.aliases[:4])}")
    if candidate.description:
        parts.append(f"Description: {candidate.description}")
    return " | ".join(parts)


def is_polluting_instance(uri: str, question: str) -> bool:
    frag = str(uri or "").split("#")[-1].strip()
    if not frag:
        return False
    if not any(frag.startswith(prefix) for prefix in GENERIC_INSTANCE_PREFIXES):
        return False
    question_lower = str(question or "").lower()
    # Keep when the URI local ID fragment is explicitly asked for.
    instance_id = frag.split("_")[-1].strip().lower()
    if instance_id and instance_id in question_lower:
        return False

    # Keep when person-identifying tokens from the fragment appear in the question.
    for token in frag.split("_"):
        cleaned = token.strip().lower()
        if len(cleaned) >= 3 and cleaned.isalpha() and cleaned in question_lower:
            return False
    return True


def _span_looks_explicit_instance_candidate(span_text: str) -> bool:
    text = str(span_text or "").strip()
    if not text:
        return False
    if _INSTANCE_ID_PATTERN_RE.search(text):
        return True
    # Proper nouns typically indicate intended concrete instances.
    return bool(_PERSON_NAME_TOKEN_RE.search(text))


def _apply_generic_instance_filter(
    *,
    reranked: list[dict[str, Any]],
    question: str,
    span_text: str,
    functional_type: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not reranked:
        return reranked, []

    if str(functional_type or "").strip().lower() == "instance" and _span_looks_explicit_instance_candidate(span_text):
        return reranked, []

    top_uri = str(reranked[0].get("uri", "")).strip()
    if not is_polluting_instance(top_uri, question):
        return reranked, []

    kept: list[dict[str, Any]] = []
    demoted: list[dict[str, Any]] = []
    demoted_uris: list[str] = []
    for row in reranked:
        uri = str(row.get("uri", "")).strip()
        if is_polluting_instance(uri, question):
            demoted.append(row)
            demoted_uris.append(uri)
            logger.debug("[GENERIC_FILTER] demoted %s for span '%s'", uri, span_text)
        else:
            kept.append(row)

    if not kept:
        return [], demoted_uris
    return [*kept, *demoted], demoted_uris


def _safe_get_cross_encoder(config: CrossEncoderRerankConfig) -> CrossEncoder | None:
    global _cross_encoder_singleton
    global _cross_encoder_singleton_model_name
    if (
        _cross_encoder_singleton is not None
        and _cross_encoder_singleton_model_name == config.model_name
    ):
        return _cross_encoder_singleton
    try:
        _cross_encoder_singleton = CrossEncoder(
            config.model_name,
            max_length=config.max_length,
            device=config.device,
        )
        _cross_encoder_singleton_model_name = config.model_name
        return _cross_encoder_singleton
    except Exception as ex:  # pragma: no cover
        logger.exception("Cross-encoder loading failed for model '%s': %s", config.model_name, ex)
        return None


def _final_score(
    cross_encoder_score: float | None,
    chroma_score: float | None,
    config: CrossEncoderRerankConfig,
) -> float:
    mode = (config.combine_mode or "").strip().lower()
    if cross_encoder_score is None:
        return chroma_score if chroma_score is not None else -1.0
    if mode == "weighted_sum":
        total_weight = config.cross_encoder_weight + config.chroma_weight
        if total_weight <= 0:
            return cross_encoder_score
        ce = config.cross_encoder_weight * cross_encoder_score
        ch = config.chroma_weight * (chroma_score if chroma_score is not None else 0.0)
        return (ce + ch) / total_weight
    return cross_encoder_score


def _threshold_for_operational_type(
    operational_type: str | None,
    config: CrossEncoderRerankConfig,
) -> float:
    normalized = str(operational_type or "").strip().upper()
    if normalized == "CLASS":
        return config.ce_min_score_class
    if normalized in {"PROPERTY", "DATATYPE_PROPERTY"}:
        return config.ce_min_score_property
    return config.ce_min_score_instance


def _resolve_confidence_threshold(
    *,
    functional_type: str | None,
    candidate_source: str | None,
    operational_type: str | None,
    config: CrossEncoderRerankConfig,
) -> float:
    source = str(candidate_source or "").strip().lower()
    ftype = str(functional_type or "").strip().lower()
    otype = str(operational_type or "").strip().upper()
    if not ftype:
        if otype == "CLASS":
            ftype = "class"
        elif otype in {"PROPERTY", "DATATYPE_PROPERTY"}:
            ftype = "property"
        else:
            ftype = "instance"

    # Lexical overrides from retrieval / dictionary — never gated by CE score.
    if source == "owl_class_exact_override":
        return float("-inf")

    if source in {"direct_alias_class"} or (source.startswith("direct_alias_") and ftype == "class"):
        return config.ce_min_score_direct_class
    if source in {"direct_alias_property"} or (source.startswith("direct_alias_") and ftype == "property"):
        return config.ce_min_score_direct_property

    # ID-like / URI-local surfaces (narrow numeric / fragment matches).
    if source in {"id_variant", "uri_local"} or "id_variant" in source:
        return config.ce_min_score_id_variant_uri_local

    # Dense ``alias`` channel hits for class spans need the permissive class floor.
    if source == "alias" and ftype == "class":
        return config.ce_min_score_class

    if ftype == "class":
        return config.ce_min_score_class
    if ftype == "property":
        return config.ce_min_score_property
    return config.ce_min_score_instance


def _post_rerank_span_decision(
    *,
    reranked: list[dict[str, Any]],
    span_metadata: dict[str, Any],
    config: CrossEncoderRerankConfig,
) -> dict[str, Any]:
    if not reranked:
        return {
            "status": "rejected",
            "decision_reason": "no_candidates_after_rerank",
            "top1_score": None,
            "top2_score": None,
            "margin_top1_top2": None,
            "validated_candidates_for_kg": [],
        }

    top1 = reranked[0]
    top1_score = _to_float_or_none(top1.get("final_score"))
    top2_score = _to_float_or_none(reranked[1].get("final_score")) if len(reranked) > 1 else None
    margin = None
    if top1_score is not None and top2_score is not None:
        margin = float(top1_score) - float(top2_score)

    top1_source = str(top1.get("source", "")).strip()
    if top1_source == "owl_class_exact_override":
        return {
            "status": "validated",
            "decision_reason": "bypassed_ce_threshold_owl_class_exact_override",
            "top1_score": top1_score,
            "top2_score": top2_score,
            "margin_top1_top2": margin,
            "validated_candidates_for_kg": [dict(top1)],
        }
    if top1_source in {"direct_alias_property", "direct_alias_class"} and _to_float_or_none(top1.get("chroma_score")) == 1.0:
        return {"status": "validated", "decision_reason": "direct_alias_exact_match", "top1_score": top1_score, "top2_score": top2_score, "margin_top1_top2": margin, "validated_candidates_for_kg": [dict(top1)]}

    top1_threshold = _resolve_confidence_threshold(
        functional_type=span_metadata.get("functional_type"),
        candidate_source=top1_source,
        operational_type=top1.get("operational_type"),
        config=config,
    )
    global_floor = config.minimum_top1_confidence
    effective_threshold = min(global_floor, top1_threshold)
    if top1_score is None or top1_score < effective_threshold:
        return {
            "status": "rejected",
            "decision_reason": "low_confidence_top1",
            "top1_score": top1_score,
            "top2_score": top2_score,
            "margin_top1_top2": margin,
            "applied_top1_threshold": effective_threshold,
            "validated_candidates_for_kg": [],
        }

    if margin is not None and margin < config.ambiguity_margin_threshold:
        return {
            "status": "ambiguous",
            "decision_reason": "margin_below_ambiguity_threshold",
            "top1_score": top1_score,
            "top2_score": top2_score,
            "margin_top1_top2": margin,
            "validated_candidates_for_kg": [],
        }

    return {
        "status": "validated",
        "decision_reason": "top1_confident_and_clear_margin",
        "top1_score": top1_score,
        "top2_score": top2_score,
        "margin_top1_top2": margin,
        "applied_top1_threshold": effective_threshold,
        "validated_candidates_for_kg": [dict(top1)],
    }


def rerank_span_candidates(
    *,
    question: str,
    span_text: str,
    candidates: list[dict[str, Any]],
    normalized_question: str | None = None,
    span_metadata: dict[str, Any] | None = None,
    config: CrossEncoderRerankConfig | None = None,
    rdflib_graph: Any | None = None,
    validated_property_hint_uris: list[str] | None = None,
) -> dict[str, Any]:
    cfg = config or load_cross_encoder_rerank_config()
    safe_question = (question or "").strip()
    safe_span = (span_text or "").strip()
    structured_span_meta = span_metadata or {}
    prepared_raw = [_candidate_from_mapping(c, idx) for idx, c in enumerate(candidates, start=1)]
    prepared, dedup_stats = _deduplicate_candidates_by_uri(prepared_raw)

    output: dict[str, Any] = {
        "span_text": safe_span,
        "question": safe_question,
        "normalized_question": normalized_question,
        "span_metadata": structured_span_meta,
        "candidates_before_rerank": [dict(c.metadata) for c in prepared],
        "candidates_after_rerank": [],
        "kg_validation_applied": False,
        "candidates_before_kg_validation": [],
        "candidates_after_kg_validation": [],
        "top1_uri": None,
        "top2_uri": None,
        "top1_score": None,
        "top2_score": None,
        "margin_top1_top2": None,
        "is_potentially_ambiguous": False,
        "trace": {
            "combine_mode": cfg.combine_mode,
            "ambiguity_margin_threshold": cfg.ambiguity_margin_threshold,
            "cross_encoder_model_name": cfg.model_name,
            "candidate_count": len(prepared),
            "candidate_count_before_uri_dedup": dedup_stats["input_count"],
            "candidate_count_after_uri_dedup": dedup_stats["deduplicated_count"],
            "uri_duplicates_removed": dedup_stats["duplicates_removed"],
            "warnings": [],
            "kg_validation": {},
            "entity_typing": {},
        },
        "valid_candidate_count": 0,
        "semantic_gap": None,
        "final_gap": None,
        "was_structural_applied": False,
        "reason_applied_or_skipped": "pending_structural_disambiguation",
        "candidates_before": [],
        "candidates_after": [],
        "top1_final": None,
        "ambiguity_flag": False,
        "post_rerank_validation_status": "rejected",
        "post_rerank_validation_reason": "pending_post_rerank_validation",
        "structural_tiebreak_applied": False,
        "structural_tiebreak_property_hints": [],
        "structural_tiebreak_supported_candidates": [],
        "ambiguous_candidates": [],
        "linked_candidates_before_disambiguation": [],
        "emit_all_kg_validated_for_span": False,
    }

    if not safe_question:
        output["trace"]["warnings"].append("empty_question")
    if not safe_span:
        output["trace"]["warnings"].append("empty_span")
    if not prepared:
        output["trace"]["warnings"].append("no_candidates")
        return output

    ftype_skip = str(structured_span_meta.get("functional_type") or "").strip().lower()
    norm_skip = str(structured_span_meta.get("normalized_span") or "").strip()
    norm_skip = normalize_text(norm_skip) if norm_skip else normalize_text(safe_span)
    skip_ce_exact_class_alias = False
    if ftype_skip == "class":
        lexicon = _alias_lexicon_singleton()
        top_chroma = max(
            prepared,
            key=lambda c: float(c.chroma_score) if c.chroma_score is not None else float("-inf"),
        )
        if lexicon.span_is_exact_class_alias_for_uri(norm_skip, top_chroma.uri):
            skip_ce_exact_class_alias = True

    model = _safe_get_cross_encoder(cfg)
    ce_scores: list[float | None]
    if skip_ce_exact_class_alias:
        ce_scores = [None for _ in prepared]
    elif model is None:
        output["trace"]["warnings"].append("cross_encoder_unavailable")
        ce_scores = [None for _ in prepared]
    else:
        query_ctx = _build_query_context(
            question=safe_question,
            normalized_question=normalized_question if cfg.use_normalized_question else None,
            span_text=safe_span,
        )
        pairs = [(query_ctx, _build_candidate_context(c)) for c in prepared]
        try:
            predicted = model.predict(pairs, batch_size=cfg.batch_size, show_progress_bar=False)
            ce_scores = [float(s) for s in predicted]
        except Exception as ex:  # pragma: no cover
            logger.exception("Cross-encoder scoring failed: %s", ex)
            output["trace"]["warnings"].append("cross_encoder_scoring_failed")
            ce_scores = [None for _ in prepared]

    reranked: list[dict[str, Any]] = []
    for candidate, ce_score in zip(prepared, ce_scores):
        final = _final_score(ce_score, candidate.chroma_score, cfg)
        reranked.append(
            {
                "uri": candidate.uri,
                "label": candidate.label,
                "cross_encoder_score": ce_score,
                "chroma_score": candidate.chroma_score,
                "final_score": final,
                "rank_after_rerank": -1,
                "initial_rank": candidate.initial_rank,
                "types": candidate.types,
                "description": candidate.description,
                "source": candidate.metadata.get("source"),
            }
        )

    reranked.sort(key=lambda row: row["final_score"], reverse=True)
    reranked_count = len(reranked)
    for idx, row in enumerate(reranked, start=1):
        row["rank_after_rerank"] = idx
        if reranked_count <= 1:
            row["score_percentile_in_batch"] = 1.0
        else:
            row["score_percentile_in_batch"] = (reranked_count - idx) / (reranked_count - 1)

    if skip_ce_exact_class_alias:
        output["trace"]["cross_encoder_skipped"] = True
        output["trace"]["cross_encoder_skip_reason"] = (
            "class_span_top_chroma_uri_matches_exact_alias_kg_dictionary"
        )

    reranked, demoted_generic_uris = _apply_generic_instance_filter(
        reranked=reranked,
        question=normalized_question if normalized_question else safe_question,
        span_text=safe_span,
        functional_type=structured_span_meta.get("functional_type"),
    )
    output["trace"]["generic_instance_filter"] = {
        "applied": True,
        "demoted_count": len(demoted_generic_uris),
        "demoted_uris": demoted_generic_uris,
    }
    output["candidates_after_rerank"] = reranked
    if not reranked:
        output["trace"]["warnings"].append("all_candidates_demoted_by_generic_instance_filter")
        output["post_rerank_validation_status"] = "rejected"
        output["post_rerank_validation_reason"] = "all_candidates_demoted_by_generic_instance_filter"
        output["trace"]["post_rerank_validation"] = {
            "minimum_top1_confidence_threshold": cfg.minimum_top1_confidence,
            "applied_top1_threshold": None,
            "ambiguity_margin_threshold": cfg.ambiguity_margin_threshold,
            "top1_score": None,
            "top2_score": None,
            "margin_top1_top2": None,
            "decision": "rejected",
            "decision_reason": "all_candidates_demoted_by_generic_instance_filter",
        }
        output["trace"]["kg_validation"] = {
            "kg_validation_applied": False,
            "warnings": ["kg_validation_skipped_by_generic_instance_filter"],
            "candidates_before_kg_validation": 0,
            "candidates_after_kg_validation": 0,
            "candidate_validations": [],
        }
        output["candidates_before_kg_validation"] = []
        output["candidates_after_type_thresholding"] = []
        output["candidates_after_kg_validation"] = []
        output["valid_candidate_count"] = 0
        return output

    post_rerank_validation = _post_rerank_span_decision(
        reranked=reranked,
        span_metadata=structured_span_meta,
        config=cfg,
    )
    hints_list = list(validated_property_hint_uris or [])
    output["linked_candidates_before_disambiguation"] = [dict(r) for r in reranked]

    if (
        post_rerank_validation["status"] == "ambiguous"
        and rdflib_graph is not None
        and hints_list
    ):
        resolution = resolve_ambiguous_anchor_with_property_hint(
            reranked=reranked,
            graph=rdflib_graph,
            validated_property_hint_uris=hints_list,
            ambiguity_margin_threshold=cfg.ambiguity_margin_threshold,
            functional_type=structured_span_meta.get("functional_type"),
        )
        tb_trace = resolution.get("trace") or {}
        output["trace"]["property_hint_structural_tiebreak"] = tb_trace
        top_score = float(reranked[0].get("final_score", float("-inf")))
        amb_band = compute_tie_band_candidates(
            reranked, top1_score=top_score, ambiguity_margin_threshold=cfg.ambiguity_margin_threshold
        )
        output["ambiguous_candidates"] = [
            {"uri": r.get("uri"), "label": r.get("label"), "final_score": r.get("final_score")}
            for r in amb_band
        ]
        if resolution.get("status") == "validated":
            output["structural_tiebreak_applied"] = True
            output["structural_tiebreak_property_hints"] = list(hints_list)
            output["structural_tiebreak_supported_candidates"] = list(tb_trace.get("supported_uris", []))
            amb_margin = post_rerank_validation.get("margin_top1_top2")
            post_rerank_validation = {
                "status": "validated",
                "decision_reason": str(resolution.get("decision_reason") or "property_hint_structural_tiebreak"),
                "top1_score": post_rerank_validation.get("top1_score"),
                "top2_score": post_rerank_validation.get("top2_score"),
                "margin_top1_top2": amb_margin,
                "validated_candidates_for_kg": list(resolution.get("validated_candidates_for_kg") or []),
                "applied_top1_threshold": post_rerank_validation.get("applied_top1_threshold"),
            }
    elif post_rerank_validation["status"] == "ambiguous":
        top_score = float(reranked[0].get("final_score", float("-inf")))
        amb_band = compute_tie_band_candidates(
            reranked, top1_score=top_score, ambiguity_margin_threshold=cfg.ambiguity_margin_threshold
        )
        output["ambiguous_candidates"] = [
            {"uri": r.get("uri"), "label": r.get("label"), "final_score": r.get("final_score")}
            for r in amb_band
        ]

    output["post_rerank_validation_status"] = post_rerank_validation["status"]
    output["post_rerank_validation_reason"] = post_rerank_validation["decision_reason"]
    output["top1_score"] = post_rerank_validation["top1_score"]
    output["top2_score"] = post_rerank_validation["top2_score"]
    output["margin_top1_top2"] = post_rerank_validation["margin_top1_top2"]
    output["is_potentially_ambiguous"] = post_rerank_validation["status"] == "ambiguous"
    output["trace"]["post_rerank_validation"] = {
        "minimum_top1_confidence_threshold": cfg.minimum_top1_confidence,
        "applied_top1_threshold": post_rerank_validation.get("applied_top1_threshold"),
        "ambiguity_margin_threshold": cfg.ambiguity_margin_threshold,
        "top1_score": post_rerank_validation["top1_score"],
        "top2_score": post_rerank_validation["top2_score"],
        "margin_top1_top2": post_rerank_validation["margin_top1_top2"],
        "decision": post_rerank_validation["status"],
        "decision_reason": post_rerank_validation["decision_reason"],
    }
    logger.info(
        "post_rerank_validation span=%r top1_score=%s top2_score=%s margin=%s decision=%s",
        safe_span,
        post_rerank_validation["top1_score"],
        post_rerank_validation["top2_score"],
        post_rerank_validation["margin_top1_top2"],
        post_rerank_validation["status"],
    )

    if post_rerank_validation["status"] != "validated":
        output["trace"]["kg_validation"] = {
            "kg_validation_applied": False,
            "warnings": ["kg_validation_skipped_by_post_rerank_validation"],
            "candidates_before_kg_validation": 0,
            "candidates_after_kg_validation": 0,
            "candidate_validations": [],
        }
        output["trace"]["warnings"].append("kg_validation_skipped_by_post_rerank_validation")
        output["candidates_before_kg_validation"] = []
        output["candidates_after_type_thresholding"] = []
        output["candidates_after_kg_validation"] = []
        output["valid_candidate_count"] = 0
        return output

    output["kg_validation_applied"] = bool(cfg.kg_validation_enabled)
    candidates_for_kg = list(post_rerank_validation["validated_candidates_for_kg"])
    output["candidates_before_kg_validation"] = [dict(row) for row in candidates_for_kg]
    kg_validation = validate_candidates_against_active_kg(candidates=candidates_for_kg, config=cfg)
    output["trace"]["kg_validation"] = kg_validation["trace"]
    output["trace"]["warnings"].extend(kg_validation["trace"].get("warnings", []))
    typed_candidates = type_retained_candidates(list(kg_validation["candidates"]))
    thresholded_candidates: list[dict[str, Any]] = []
    filtered: list[dict[str, Any]] = []
    for row in typed_candidates:
        candidate_row = dict(row)
        min_score_threshold_for_type = _resolve_confidence_threshold(
            functional_type=structured_span_meta.get("functional_type"),
            candidate_source=candidate_row.get("source"),
            operational_type=candidate_row.get("operational_type"),
            config=cfg,
        )
        candidate_chroma_score = _to_float_or_none(candidate_row.get("chroma_score"))
        candidate_source = str(candidate_row.get("source", "")).strip()
        bypass_type_confidence_threshold = (
            candidate_source == "owl_class_exact_override"
            or (candidate_source in {"direct_alias_property", "direct_alias_class"} and candidate_chroma_score == 1.0)
        )
        final_score = float(candidate_row.get("final_score", -1.0))
        candidate_row["min_score_threshold_for_type"] = min_score_threshold_for_type
        candidate_row["below_confidence_threshold"] = (
            False if bypass_type_confidence_threshold else final_score < min_score_threshold_for_type
        )
        thresholded_candidates.append(candidate_row)
        if not candidate_row["below_confidence_threshold"]:
            filtered.append(candidate_row)

    output["trace"]["entity_typing"] = {
        "typing_applied": True,
        "typed_candidates_count": len(typed_candidates),
        "typing_sources": [str(c.get("typing_source", "")) for c in typed_candidates],
        "type_minimum_score_thresholds": {
            "INSTANCE": cfg.ce_min_score_instance,
            "CLASS": cfg.ce_min_score_class,
            "PROPERTY": cfg.ce_min_score_property,
            "DATATYPE_PROPERTY": cfg.ce_min_score_property,
            "DIRECT_CLASS": cfg.ce_min_score_direct_class,
            "DIRECT_PROPERTY": cfg.ce_min_score_direct_property,
            "ID_VARIANT_URI_LOCAL": cfg.ce_min_score_id_variant_uri_local,
        },
        "candidates_below_confidence_threshold_count": sum(
            1 for c in thresholded_candidates if c.get("below_confidence_threshold")
        ),
    }
    output["trace"]["confidence_thresholding"] = {
        "applied": True,
        "excluded_count": sum(
            1 for c in thresholded_candidates if c.get("below_confidence_threshold")
        ),
    }
    output["candidates_after_type_thresholding"] = thresholded_candidates
    output["candidates_after_kg_validation"] = filtered
    output["valid_candidate_count"] = len(filtered)
    if output.get("structural_tiebreak_applied") and len(filtered) > 1:
        output["emit_all_kg_validated_for_span"] = True
        output.setdefault("trace", {}).setdefault("property_hint_structural_tiebreak", {})[
            "multiple_emit_to_final_entities"
        ] = True

    if not filtered:
        output["trace"]["warnings"].append("no_candidates_after_confidence_thresholding")
        output["post_rerank_validation_status"] = "rejected"
        output["post_rerank_validation_reason"] = "rejected_by_type_confidence_threshold"
        output["trace"]["post_rerank_validation"]["decision"] = "rejected"
        output["trace"]["post_rerank_validation"]["decision_reason"] = (
            "rejected_by_type_confidence_threshold"
        )
        return output

    top1 = filtered[0]
    output["top1_uri"] = top1["uri"]
    output["top1_score"] = top1["final_score"]
    if len(filtered) > 1:
        top2 = filtered[1]
        output["top2_uri"] = top2["uri"]
        output["top2_score"] = top2["final_score"]
        margin = float(top1["final_score"]) - float(top2["final_score"])
        output["margin_top1_top2"] = margin
        output["semantic_gap"] = margin
        output["is_potentially_ambiguous"] = margin < cfg.ambiguity_margin_threshold
    return output


def rerank_retrieval_result(
    retrieval: RetrievalResult,
    *,
    normalized_question: str | None = None,
    config: CrossEncoderRerankConfig | None = None,
) -> dict[str, Any]:
    cfg = config or load_cross_encoder_rerank_config()
    spans_output: list[dict[str, Any]] = []
    for span in retrieval.spans:
        candidates_as_dicts: list[dict[str, Any]] = []
        _src = rerank_source_for_span(span)
        for cand in span.candidates:
            candidates_as_dicts.append(
                {
                    "uri": cand.uri,
                    "label": cand.label,
                    "description": cand.description,
                    "types": [cand.type] if cand.type else [],
                    "chroma_score": cand.score,
                    "initial_rank": cand.rank,
                    "source": _src,
                }
            )
        spans_output.append(
            rerank_span_candidates(
                question=retrieval.query,
                normalized_question=normalized_question,
                span_text=span.span_text,
                span_metadata={
                    "normalized_span": span.normalized_span,
                    "char_start": span.char_start,
                    "char_end": span.char_end,
                    "functional_type": span.functional_type,
                    "retrieval_trace": span.trace,
                    "retrieval_diagnostics": span.diagnostics,
                },
                candidates=candidates_as_dicts,
                config=cfg,
            )
        )
    spans_output = apply_structural_disambiguation_to_spans(spans_output, cfg)
    final_useful_entities = collect_final_useful_entities(spans_output)
    anchor_payload = AnchorSelector().select_anchor(
        question=retrieval.query,
        final_entities=final_useful_entities,
        trace=True,
    )
    return {
        "question": retrieval.query,
        "normalized_question": normalized_question,
        "spans": spans_output,
        "final_useful_entities": final_useful_entities,
        "anchor_entity": anchor_payload.get("anchor_entity"),
        "ranked_anchor_candidates": anchor_payload.get("ranked_anchor_candidates", []),
        "anchor_selection_trace": anchor_payload.get("trace", {}),
        "anchor_selection_warnings": anchor_payload.get("warnings", []),
    }
