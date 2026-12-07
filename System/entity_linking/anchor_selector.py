from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

COUNT_PATTERNS = re.compile(
    r"\b(how many|total number|count of|number of)\b",
    re.IGNORECASE,
)


def is_count_question(question: str) -> bool:
    return bool(COUNT_PATTERNS.search(question or ""))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _final_score_for_ranking(row: dict[str, Any]) -> float:
    return _safe_float(row.get("final_score"), float("-inf"))


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _normalize_functional_type(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"instance", "individual", "entity"}:
        return "instance"
    if text in {"filter_value", "named_individual", "literal"}:
        return text
    if text in {"class", "owl_class", "rdfs_class"}:
        return "class"
    if text in {"property", "rdf_property", "object_property", "datatype_property"}:
        return "property"
    return text


@dataclass(frozen=True, slots=True)
class AnchorSelectionConfig:
    type_instance_bonus: float
    type_class_bonus: float
    weight_type: float
    weight_cross_encoder: float
    weight_margin: float
    weight_explicit_id: float
    weight_degree: float
    weight_centrality: float
    weight_question_role: float
    weight_explicit_mention: float
    weight_generic_penalty: float
    generic_class_penalty_value: float
    explicit_id_bonus_value: float
    explicit_mention_bonus_value: float
    min_confidence_threshold: float
    strict_kg_uri_check: bool


def load_anchor_selection_config() -> AnchorSelectionConfig:
    return AnchorSelectionConfig(
        type_instance_bonus=float(os.environ.get("KGQA_ANCHOR_TYPE_INSTANCE_BONUS", "1.0")),
        type_class_bonus=float(os.environ.get("KGQA_ANCHOR_TYPE_CLASS_BONUS", "0.72")),
        weight_type=float(os.environ.get("KGQA_ANCHOR_W_TYPE", "0.10")),
        weight_cross_encoder=float(os.environ.get("KGQA_ANCHOR_W_CE", "0.30")),
        weight_margin=float(os.environ.get("KGQA_ANCHOR_W_MARGIN", "0.14")),
        weight_explicit_id=float(os.environ.get("KGQA_ANCHOR_W_ID", "0.18")),
        weight_degree=float(os.environ.get("KGQA_ANCHOR_W_DEGREE", "0.10")),
        weight_centrality=float(os.environ.get("KGQA_ANCHOR_W_CENTRALITY", "0.08")),
        weight_question_role=float(os.environ.get("KGQA_ANCHOR_W_ROLE", "0.26")),
        weight_explicit_mention=float(os.environ.get("KGQA_ANCHOR_W_EXPLICIT", "0.08")),
        weight_generic_penalty=float(os.environ.get("KGQA_ANCHOR_W_GENERIC", "0.14")),
        generic_class_penalty_value=float(os.environ.get("KGQA_ANCHOR_GENERIC_PENALTY", "1.0")),
        explicit_id_bonus_value=float(os.environ.get("KGQA_ANCHOR_ID_BONUS", "1.0")),
        explicit_mention_bonus_value=float(os.environ.get("KGQA_ANCHOR_EXPLICIT_MENTION_BONUS", "1.0")),
        min_confidence_threshold=float(os.environ.get("KGQA_ANCHOR_MIN_CONFIDENCE", "0.0")),
        strict_kg_uri_check=os.environ.get("KGQA_ANCHOR_STRICT_KG_URI_CHECK", "true").lower()
        in {"1", "true", "yes"},
    )


def collect_final_useful_entities(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for span in spans or []:
        if span.get("emit_all_kg_validated_for_span"):
            for cand in span.get("candidates_after_kg_validation") or []:
                if not isinstance(cand, dict):
                    continue
                row = dict(cand)
                row.setdefault("mention", span.get("span_text"))
                row.setdefault("span_metadata", span.get("span_metadata"))
                selected.append(row)
            continue
        top = span.get("top1_final")
        if top is None:
            candidates = span.get("candidates_after_kg_validation") or []
            top = candidates[0] if candidates else None
        if not isinstance(top, dict):
            continue
        row = dict(top)
        row.setdefault("mention", span.get("span_text"))
        row.setdefault("span_metadata", span.get("span_metadata"))
        selected.append(row)
    return selected


class AnchorSelector:
    """Select one operational KG anchor from validated entities."""

    def __init__(self, config: AnchorSelectionConfig | None = None) -> None:
        self.config = config or load_anchor_selection_config()

    def select_anchor(
        self,
        *,
        question: str,
        final_entities: list[dict[str, Any]],
        schema_hints: list[dict[str, Any]] | None = None,
        property_hints: list[dict[str, Any]] | None = None,
        kg_context: dict[str, Any] | None = None,
        trace: bool = False,
    ) -> dict[str, Any]:
        """
        Strict anchor priority (instances → classes → none), using ``final_score`` only.

        Count / aggregation questions: if at least one class entity exists, anchor MUST be
        that class (best by ``final_score`` among classes), not suppressed by instances.
        """
        warnings: list[str] = []
        rejected: list[dict[str, Any]] = []
        eligible: list[dict[str, Any]] = []
        target_property_hints: list[dict[str, Any]] = []
        rejected_property_anchors: list[dict[str, Any]] = []

        for candidate in final_entities or []:
            row = dict(candidate)
            uri = str(row.get("uri", "")).strip()
            ftype = _normalize_functional_type(
                row.get("functional_type") or row.get("operational_type") or row.get("real_rdf_type")
            )
            if not uri:
                rejected.append({"candidate": row, "reason": "missing_uri"})
                continue
            if ftype not in {"instance", "class"}:
                rejected_row = {"candidate": row, "reason": f"ineligible_type:{ftype or 'unknown'}"}
                rejected.append(rejected_row)
                if ftype == "property":
                    target_property_hints.append(
                        {
                            "uri": row.get("uri"),
                            "label": row.get("label"),
                            "mention": row.get("mention"),
                            "functional_type": "property",
                            "score": _final_score_for_ranking(row),
                        }
                    )
                    rejected_property_anchors.append(rejected_row)
                continue
            if _as_bool(row.get("discarded")) or _as_bool(row.get("rejected")):
                rejected.append({"candidate": row, "reason": "discarded_or_rejected"})
                continue

            mention = str(row.get("mention", "") or row.get("span_text", "")).strip()
            if not mention:
                warnings.append(f"missing_mention_for:{uri}")
            row["mention"] = mention
            row["functional_type"] = ftype
            fs = _final_score_for_ranking(row)
            row["anchor_score"] = fs
            eligible.append(row)

        count_q = is_count_question(question)
        instances = [e for e in eligible if e.get("functional_type") == "instance"]
        classes = [e for e in eligible if e.get("functional_type") == "class"]

        winner: dict[str, Any] | None = None
        winner_reason = "no_anchor"

        import v10_fixes as _v10

        _named = _v10.named_instance_in_question(instances, question) if _v10.enabled() and count_q else None
        if _named is not None:  # v10 fix C1: a count of things of a named instance keeps the instance anchor
            winner = _named
            winner_reason = "v10_count_question_named_instance"
        elif count_q and classes:
            winner = max(classes, key=_final_score_for_ranking)
            winner_reason = "count_question_force_class"
        elif instances:
            winner = max(instances, key=_final_score_for_ranking)
            winner_reason = "best_instance_by_final_score"
        elif classes:
            winner = max(classes, key=_final_score_for_ranking)
            winner_reason = "best_class_no_instance"

        fallback_class_mode = bool(not instances and classes and winner is not None and not count_q)

        if winner is None:
            warnings.append("no_eligible_anchor_candidates")
            return {
                "anchor_entity": None,
                "ranked_anchor_candidates": [],
                "target_property_hints": target_property_hints,
                "rejected_property_anchors": rejected_property_anchors,
                "warnings": warnings,
                "trace": {
                    "selection_mode": "strict_priority_final_score",
                    "is_count_question": count_q,
                    "eligible_candidates_count": len(eligible),
                    "instance_count": len(instances),
                    "class_count": len(classes),
                    "rejected_candidates": rejected,
                    "fallback_to_class_mode": fallback_class_mode,
                    "winner_uri": None,
                    "winner_reason": winner_reason,
                    "schema_hints_count": len(schema_hints or []),
                    "property_hints_count": len(property_hints or []),
                    "kg_context_present": bool(kg_context),
                    "trace_requested": trace,
                },
            }

        ranked: list[dict[str, Any]] = []
        if count_q and classes:
            ranked.extend(sorted(classes, key=_final_score_for_ranking, reverse=True))
            ranked.extend(sorted(instances, key=_final_score_for_ranking, reverse=True))
        else:
            ranked.extend(sorted(instances, key=_final_score_for_ranking, reverse=True))
            ranked.extend(sorted(classes, key=_final_score_for_ranking, reverse=True))

        anchor_entity = {
            "uri": winner.get("uri"),
            "label": winner.get("label"),
            "mention": winner.get("mention"),
            "functional_type": winner.get("functional_type"),
            "anchor_score": winner.get("anchor_score"),
            "reason": winner_reason,
            "selected": True,
        }
        return {
            "anchor_entity": anchor_entity,
            "ranked_anchor_candidates": [
                {
                    "uri": c.get("uri"),
                    "label": c.get("label"),
                    "mention": c.get("mention"),
                    "functional_type": c.get("functional_type"),
                    "anchor_score": c.get("anchor_score"),
                    "eligible": True,
                    "reason": "strict_priority_candidate",
                }
                for c in ranked
            ],
            "target_property_hints": target_property_hints,
            "rejected_property_anchors": rejected_property_anchors,
            "warnings": warnings,
            "trace": {
                "selection_mode": "strict_priority_final_score",
                "is_count_question": count_q,
                "eligible_candidates_count": len(eligible),
                "instance_count": len(instances),
                "class_count": len(classes),
                "rejected_candidates": rejected,
                "fallback_to_class_mode": fallback_class_mode,
                "winner_uri": winner.get("uri"),
                "winner_reason": winner_reason,
                "winner_type": winner.get("functional_type"),
                "missing_metadata_warnings": warnings,
                "schema_hints_count": len(schema_hints or []),
                "property_hints_count": len(property_hints or []),
                "kg_context_present": bool(kg_context),
                "trace_requested": trace,
            },
        }
