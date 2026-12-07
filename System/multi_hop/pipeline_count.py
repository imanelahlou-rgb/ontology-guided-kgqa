"""Retrieval-only multi-hop schema/path orchestrator."""

from __future__ import annotations

import json
import hashlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import importlib
import logging

import rdflib
from rdflib.namespace import OWL, RDF, RDFS

from dictionnaire.kgqa_whitelist import (
    INFERRED_CLASSES,
    get_surface_for_uri,
    is_allowed_property,
    uri_local_name,
)
from multi_hop.anchor_validator import Anchor, validate_sq1_anchor
from multi_hop.bi_encoder_ranker import BiEncoderRanker
from multi_hop.chain_hop_selector import (
    is_terminal_retrieval_hop,
    retrieval_subquestion_indices,
    select_terminal_hop_path_index,
    supplement_terminal_event_hop,
    try_extend_chain_last_hop,
    validate_chain_direction,
)
from multi_hop.class_property_cache import ClassPropertyCache
from multi_hop.config import MultiHopConfig
from multi_hop.cross_encoder_ranker import CrossEncoderRanker
from multi_hop.next_anchor_resolver import derive_next_anchor
from multi_hop.node_classifier import classify_node
from multi_hop.path_generator import generate_paths
from multi_hop.path_verbalizer import verbalize_chain
from multi_hop.prompt_builder_multihop_count import (
    build_prompt_multihop_count,
    extract_prefixes_from_chain,
)
from reification_registry import attach_active_reification_patterns
from multi_hop.routing.bundle_router import route_question
from multi_hop.subquestion_normalizer import normalize_subquestion
from multi_hop.trace_logger import TraceLogger
from sparql_generator import (
    _default_chat_model,
    _get_openai_client,
    execute_sparql,
    generate_sparql,
)
from multi_hop.query_decomposer_count import decompose_question_count
from multi_hop.pipeline_class_anchor import (
    build_class_anchor_prompt,
    detect_class_anchor,
)
from routing.inferred_class_resolver import resolve_inferred_class_membership
from schema_retrieval.triple_retriever import TripleRetriever

from config import EMBEDDING_MODEL_NAME

from entity_linking.person_whitelist import HAS_MULTIWORD_CAPITALIZED_NAME


logger = logging.getLogger(__name__)

_all_traces: list[dict[str, Any]] = []


def clear_pipeline_traces() -> None:
    """Reset accumulated pipeline traces before a full eval run."""
    _all_traces.clear()


def write_pipeline_traces(output_path: Path | str) -> None:
    """Write accumulated pipeline traces to a single JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_all_traces, handle, ensure_ascii=False, indent=2, default=str)


@dataclass(slots=True)
class RetrievalResult:
    retained_chain: list[dict[str, Any]]
    candidate_properties: list[dict[str, Any]]
    top5_properties: list[dict[str, Any]]
    candidate_paths: list[dict[str, Any]]
    best_path_per_subquestion: list[dict[str, Any]]
    next_anchor_chaining: list[dict[str, Any]]
    trace_files: list[str]
    final_answer: str | None


class MultiHopCountPipeline:
    """Orchestrates schema retrieval + path retrieval only (no SPARQL layer)."""

    def __init__(self, config: MultiHopConfig) -> None:
        self.config = config
        self.graph = rdflib.Graph()
        self.graph.parse(str(config.ontology_path))
        orchestrator_module = importlib.import_module("entity_linking.pipeline_orchestrator")
        self.entity_linker = orchestrator_module.EntityLinkingPipelineOrchestrator(kg_graph=self.graph)
        self.cache = ClassPropertyCache(cache_path=config.cache_path, ontology_path=config.ontology_path)
        self.bi_ranker = BiEncoderRanker(config)
        self.cross_ranker = CrossEncoderRanker(config)
        self.trace_logger = TraceLogger(config.trace_dir)
        logger.info("[multihop-count] EMBEDDING_MODEL_NAME=%s", EMBEDDING_MODEL_NAME)
        self.triple_filter = TripleRetriever(self.graph)
        self._selected_bundles: list[dict[str, Any]] = []
        self.inferred_class_uris = INFERRED_CLASSES
        self._auto_typed_classes: set[str] = set()

    def _compact_type_iri(self, term: rdflib.URIRef) -> str:
        try:
            prefix, _, local = self.graph.namespace_manager.compute_qname(term)
            return f"{prefix}:{local}"
        except ValueError:
            return str(term)

    def _entity_types_for_routing(self, linked_entities: list[dict[str, Any]]) -> list[str]:
        # Router rules expect ontology class CURIEs from rdf:type on linked instance/class anchors.
        entity_types: list[str] = []
        for entity in linked_entities:
            if entity.get("node_type") not in {"instance", "class"}:
                continue
            uri = rdflib.URIRef(str(entity["uri"]))
            for rdf_type in self.graph.objects(uri, RDF.type):
                if isinstance(rdf_type, rdflib.URIRef):
                    entity_types.append(self._compact_type_iri(rdf_type))
        return list(dict.fromkeys(entity_types))

    def _is_property_node(self, uri_text: str) -> bool:
        node = rdflib.URIRef(uri_text)
        return (
            (node, RDF.type, RDF.Property) in self.graph
            or (node, RDF.type, OWL.ObjectProperty) in self.graph
            or (node, RDF.type, OWL.DatatypeProperty) in self.graph
            or (node, RDFS.domain, None) in self.graph
            or (node, RDFS.range, None) in self.graph
        )

    def _linked_entities_from_payload(self, linked: dict[str, Any]) -> list[dict[str, Any]]:
        entities: list[dict[str, Any]] = []
        seen_uri: set[str] = set()

        def _append_entity(
            mention: str,
            uri: str,
            label: str,
            raw_type: str,
            linker_score: float = 0.0,
        ) -> None:
            if not mention or not uri or uri in seen_uri:
                return
            seen_uri.add(uri)
            if raw_type not in {"instance", "class", "property", "literal"}:
                if self._is_property_node(uri):
                    raw_type = "property"
                else:
                    raw_type = "instance"
            entities.append(
                {
                    "surface_form": mention,
                    "surface_form_normalized": normalize_subquestion(mention),
                    "uri": uri,
                    "label": label,
                    "linker_score": linker_score,
                    "node_type": raw_type,
                }
            )

        for entity in linked.get("final_entities", []):
            mention = str(entity.get("mention") or entity.get("span") or entity.get("label") or "").strip()
            uri = str(entity.get("uri", "")).strip()
            if not mention or not uri:
                continue
            raw_type = str(entity.get("type_functional") or entity.get("operational_type") or "").strip().lower()
            _append_entity(
                mention,
                uri,
                str(entity.get("label", "")),
                raw_type,
                float(entity.get("final_score") or 0.0),
            )

        constraints = linked.get("constraints_and_literals")
        if isinstance(constraints, dict):
            for item in constraints.get("items") or []:
                if not isinstance(item, dict):
                    continue
                uri = str(item.get("uri", "")).strip()
                if not uri:
                    continue
                node_type = str(item.get("node_type", "")).strip().lower()
                if node_type != "literal":
                    continue
                surface = str(
                    item.get("surface_form") or item.get("span") or item.get("text") or ""
                ).strip()
                _append_entity(surface, uri, surface, "literal")
        return entities

    def _extracted_literals_for_prompt(self, linker_payload: dict[str, Any] | None) -> list[dict[str, Any]]:
        if not isinstance(linker_payload, dict):
            return []
        literals: list[dict[str, Any]] = []
        constraints = linker_payload.get("constraints_and_literals")
        if isinstance(constraints, dict):
            for item in constraints.get("items") or []:
                if not isinstance(item, dict):
                    continue
                uri = str(item.get("uri", "")).strip()
                if not uri:
                    continue
                if str(item.get("node_type", "")).strip().lower() != "literal":
                    continue
                literals.append(
                    {
                        "surface_form": item.get("surface_form") or item.get("span") or item.get("text"),
                        "uri": uri,
                    }
                )
        return literals

    def _extract_linked_entities(self, question: str) -> list[dict[str, Any]]:
        linked = self.entity_linker.run(question)
        return self._linked_entities_from_payload(linked)

    def _extract_linked_anchors(self, question: str) -> list[Anchor]:
        entities = self._extract_linked_entities(question)
        return [
            Anchor(
                surface_form=e["surface_form"],
                surface_form_normalized=e["surface_form_normalized"],
                uri=e["uri"],
                label=e["label"],
                linker_score=e["linker_score"],
            )
            for e in entities
            if e.get("node_type") in {"instance", "class"}
        ]

    def _select_anchor_for_subquestion(
        self,
        linked_entities: list[dict[str, Any]],
        propagated_anchor: Any | None,
        global_backup_candidates: list[dict[str, Any]] | None,
        is_first_subquestion: bool,
        question: str | None = None,
        *,
        is_type_constraint: bool = False,
        type_constraint_class_uri: str | None = None,
    ) -> dict[str, Any]:
        anchor_candidates = [e for e in linked_entities if e.get("node_type") in {"instance", "class"}]
        property_hints = [e for e in linked_entities if e.get("node_type") == "property"]
        rejected_property_anchors = list(property_hints)

        explicit_candidate: dict[str, Any] | None = None
        if anchor_candidates:
            anchors_sorted = sorted(
                anchor_candidates,
                key=lambda e: (0 if e.get("node_type") == "instance" else 1, -(float(e.get("linker_score") or 0.0))),
            )
            explicit_candidate = anchors_sorted[0]

        def _propagated_instance_uri() -> rdflib.URIRef | None:
            if propagated_anchor is None or isinstance(propagated_anchor, rdflib.Literal):
                return None
            if not isinstance(propagated_anchor, rdflib.URIRef):
                return None
            if self._is_property_node(str(propagated_anchor)):
                return None
            if classify_node(propagated_anchor, self.graph) == "instance":
                return propagated_anchor
            return None

        def _selection_payload(
            selected_anchor: rdflib.URIRef | None,
            selection_reason: str,
            **extra: Any,
        ) -> dict[str, Any]:
            return {
                "selected_anchor": selected_anchor,
                "selection_reason": selection_reason,
                "anchor_candidates": anchor_candidates,
                "target_property_hints": property_hints,
                "rejected_property_anchors": rejected_property_anchors,
                **extra,
            }

        if is_type_constraint:
            class_uri = str(type_constraint_class_uri or "").strip()
            if not class_uri:
                for candidate in anchor_candidates:
                    if candidate.get("node_type") == "class":
                        class_uri = str(candidate.get("uri", "")).strip()
                        break
            if class_uri:
                logger.info(
                    "[CLASS anchor] Type-constraint SQ — using class anchor %s",
                    class_uri,
                )
                return _selection_payload(
                    rdflib.URIRef(class_uri),
                    "class_level_question_anchor",
                )

        if explicit_candidate is not None and explicit_candidate.get("node_type") == "class":
            class_uri = str(explicit_candidate.get("uri", ""))
            if (
                is_type_constraint
                or (
                    is_first_subquestion
                    and question
                    and not HAS_MULTIWORD_CAPITALIZED_NAME.search(question)
                )
            ):
                logger.info(
                    "[CLASS anchor allowed] Using class anchor %s for class-level question",
                    class_uri,
                )
                return _selection_payload(
                    rdflib.URIRef(class_uri),
                    "class_level_question_anchor",
                )
            propagated_instance = _propagated_instance_uri()
            if propagated_instance is not None:
                return _selection_payload(propagated_instance, "fallback_to_propagated_anchor")
            return _selection_payload(
                None,
                "No valid instance/class anchor found for subquestion",
                global_backup_candidates_considered=list(global_backup_candidates or []),
            )

        if explicit_candidate is not None and explicit_candidate.get("node_type") == "instance":
            return _selection_payload(
                rdflib.URIRef(str(explicit_candidate["uri"])),
                "explicit_subquestion_anchor",
            )

        propagated_instance = _propagated_instance_uri()
        if propagated_instance is not None:
            return _selection_payload(propagated_instance, "fallback_to_propagated_anchor")

        backup = list(global_backup_candidates or [])
        if backup:
            backup_sorted = sorted(
                backup,
                key=lambda e: (0 if e.get("node_type") == "instance" else 1, -(float(e.get("linker_score") or 0.0))),
            )
            selected_backup = backup_sorted[0]
            if selected_backup.get("node_type") == "class":
                class_uri = str(selected_backup.get("uri", "")).strip()
                if class_uri:
                    return _selection_payload(
                        rdflib.URIRef(class_uri),
                        "class_level_question_anchor",
                        global_backup_candidates_considered=backup_sorted,
                    )
            return _selection_payload(
                rdflib.URIRef(str(selected_backup["uri"])),
                "fallback_to_global_backup_anchor",
                global_backup_candidates_considered=backup_sorted,
            )

        reason = "No valid instance/class anchor found for sq_1" if is_first_subquestion else "No valid instance/class anchor found for subquestion"
        if property_hints:
            reason = "Only property candidates were found; properties cannot be anchors"
        return _selection_payload(
            None,
            reason,
            global_backup_candidates_considered=backup,
        )

    def _filter_pairs(self, current_anchor: str, outgoing: list[tuple[str, Any]], incoming: list[tuple[str, Any]]) -> list[dict[str, Any]]:
        triples: list[tuple[str, str, str]] = []
        for p_uri, obj in outgoing:
            triples.append((current_anchor, p_uri, str(obj)))
        for p_uri, subj in incoming:
            triples.append((str(subj), p_uri, current_anchor))
        filtered_triples = self.triple_filter._filter(  # noqa: SLF001
            triples,
            [current_anchor],
            {"properties": [], "classes": []},
        )
        out: list[dict[str, Any]] = []
        for s, p, o in filtered_triples:
            if not is_allowed_property(p):
                continue
            if p == str(rdflib.RDF.type) and o in {str(OWL.NamedIndividual), "owl:NamedIndividual"}:
                continue
            direction = "outgoing" if s == current_anchor else "incoming"
            out.append({"prop_uri": p, "direction": direction})
        dedup: dict[tuple[str, str], dict[str, Any]] = {}
        for row in out:
            dedup[(row["prop_uri"], row["direction"])] = row
        return list(dedup.values())

    def _retrieve_candidate_properties(self, current_anchor: Any) -> list[dict[str, Any]]:
        return self._retrieve_candidate_properties_with_stats(current_anchor)["candidates"]

    def _retrieve_candidate_properties_with_stats(self, current_anchor: Any) -> dict[str, Any]:
        anchor_uri = str(current_anchor).strip()
        if anchor_uri in INFERRED_CLASSES:
            if anchor_uri not in self._auto_typed_classes:
                # First encounter: signal that an rdf:type hop must be inserted.
                logger.warning(
                    "Inferred class detected: %s → forcing rdf:type, skipping retrieval",
                    anchor_uri,
                )
                return {
                    "candidates": [],
                    "total_before_filters": 0,
                    "after_non_relevant_filter": 0,
                    "after_whitelist": 0,
                    "outgoing": [],
                    "incoming": [],
                    "inferred_class_auto_route": True,
                }
            # Already auto-typed: use the class property cache so the bi-encoder
            # gets real candidates without re-triggering the rdf:type hop.
            logger.info(
                "[inferred-class-cache] %s already auto-typed — using class property cache",
                anchor_uri,
            )
        node_type = classify_node(current_anchor, self.graph)
        if node_type == "class":
            cached = self.cache.get(str(current_anchor))
            outgoing_all = [{"prop_uri": p, "direction": "outgoing"} for p in cached["outgoing"]]
            incoming_all = [{"prop_uri": p, "direction": "incoming"} for p in cached["incoming"]]
            whitelisted = [row for row in [*outgoing_all, *incoming_all] if is_allowed_property(row["prop_uri"])]
            return {
                "candidates": whitelisted,
                "total_before_filters": len(outgoing_all) + len(incoming_all),
                "after_non_relevant_filter": len(outgoing_all) + len(incoming_all),
                "after_whitelist": len(whitelisted),
                "outgoing": [row["prop_uri"] for row in whitelisted if row["direction"] == "outgoing"],
                "incoming": [row["prop_uri"] for row in whitelisted if row["direction"] == "incoming"],
            }
        if node_type == "literal":
            return {
                "candidates": [],
                "total_before_filters": 0,
                "after_non_relevant_filter": 0,
                "after_whitelist": 0,
                "outgoing": [],
                "incoming": [],
            }
        anchor_uri = rdflib.URIRef(str(current_anchor))
        outgoing_raw = [(str(p), o) for p, o in self.graph.predicate_objects(anchor_uri)]
        incoming_raw = [(str(p), s) for s, p in self.graph.subject_predicates(anchor_uri)]
        filtered = self._filter_pairs(str(anchor_uri), outgoing_raw, incoming_raw)
        if node_type == "instance":
            seen_uris: dict[str, dict[str, Any]] = {}
            resolved: list[dict[str, Any]] = []
            for candidate in filtered:
                uri = candidate["prop_uri"]
                direction = candidate.get("direction", "outgoing")
                if uri not in seen_uris:
                    seen_uris[uri] = candidate
                    resolved.append(candidate)
                else:
                    existing = seen_uris[uri]
                    existing_dir = existing.get("direction", "outgoing")
                    if existing_dir == "incoming" and direction == "outgoing":
                        resolved = [c if c["prop_uri"] != uri else candidate for c in resolved]
                        seen_uris[uri] = candidate
            filtered = resolved
        return {
            "candidates": filtered,
            "total_before_filters": len(outgoing_raw) + len(incoming_raw),
            "after_non_relevant_filter": len(filtered),
            "after_whitelist": len(filtered),
            "outgoing": [row["prop_uri"] for row in filtered if row["direction"] == "outgoing"],
            "incoming": [row["prop_uri"] for row in filtered if row["direction"] == "incoming"],
        }

    def _expand_curie_or_uri(self, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            return ""
        if cleaned.startswith("http://") or cleaned.startswith("https://"):
            return cleaned
        try:
            return str(self.graph.namespace_manager.expand_curie(cleaned))
        except Exception:
            return cleaned

    def _extract_type_constraints(
        self,
        structured_subquestions: list[dict[str, Any]],
        decomposition_steps: list[dict[str, Any]],
        full_entities_by_surface: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        type_constraints: list[dict[str, Any]] = []
        seen_indices: set[int] = set()
        for i, sq in enumerate(structured_subquestions):
            sq_index = i + 1
            sq_text = str(sq.get("text", ""))
            step = decomposition_steps[i] if i < len(decomposition_steps) else {}
            class_uri: str | None = None

            for entity in sq.get("entities") or []:
                entity_key = normalize_subquestion(str(entity).strip())
                linked = full_entities_by_surface.get(entity_key)
                if not linked:
                    continue
                uri = str(linked.get("uri", "")).strip()
                if uri in self.inferred_class_uris:
                    class_uri = uri
                    break

            if class_uri is None:
                expected_anchor = str(step.get("expected_anchor_type", "")).strip().lower()
                expected_prop = str(step.get("expected_property_or_relation", "")).strip()
                expected_tail = str(step.get("expected_tail_type", "")).strip()
                if expected_anchor == "class" or expected_prop in {"rdf:type", str(RDF.type)}:
                    if expected_tail:
                        expanded_tail = self._expand_curie_or_uri(expected_tail)
                        if expanded_tail in self.inferred_class_uris:
                            class_uri = expanded_tail

            if class_uri and sq_index not in seen_indices:
                type_constraints.append(
                    {
                        "class_uri": class_uri,
                        "class_label": get_surface_for_uri(class_uri, "class"),
                        "sq_index": sq_index,
                        "sq_text": str(step.get("sub_question") or sq_text),
                    }
                )
                seen_indices.add(sq_index)
        return type_constraints

    def _expand_bundle_predicate_uri(self, predicate: str) -> str:
        hint_uri = predicate
        if not hint_uri.startswith("http"):
            try:
                hint_uri = str(self.graph.namespace_manager.expand_curie(hint_uri))
            except Exception:
                pass
        return hint_uri

    def _bundle_names_for_property(self, prop_uri: str, bundles: list[dict[str, Any]]) -> list[str]:
        names: list[str] = []
        for bundle in bundles:
            for prop in bundle.get("properties", []):
                predicate = str(prop.get("predicate", "")).strip()
                if not predicate:
                    continue
                expanded = self._expand_bundle_predicate_uri(predicate)
                if prop_uri in {predicate, expanded}:
                    bundle_name = str(bundle.get("name", "")).strip()
                    if bundle_name and bundle_name not in names:
                        names.append(bundle_name)
        return names

    def _trace_extracted_entities(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        traced: list[dict[str, Any]] = []
        for entity in entities:
            traced.append(
                {
                    "surface_form": entity.get("surface_form"),
                    "uri": entity.get("uri"),
                    "node_type": entity.get("node_type"),
                    "linker_score": float(entity.get("linker_score") or 0.0),
                }
            )
        return traced

    def _trace_extracted_literals(self, linker_payload: dict[str, Any] | None) -> list[dict[str, Any]]:
        if not isinstance(linker_payload, dict):
            return []
        constraints = linker_payload.get("constraints_and_literals")
        if not isinstance(constraints, dict):
            return []
        items = constraints.get("items")
        if not isinstance(items, list):
            return []
        traced: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            traced.append(
                {
                    "surface_form": item.get("surface_form") or item.get("span") or item.get("text"),
                    "uri": item.get("uri"),
                    "value": item.get("value") or item.get("literal_value"),
                    "datatype": item.get("datatype"),
                    "node_type": item.get("node_type"),
                }
            )
        return traced

    def _trace_decomposition(self, structured_subquestions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "sq_index": idx,
                "text": str(sq.get("text", "")),
                "entities": [str(x) for x in (sq.get("entities") or [])],
            }
            for idx, sq in enumerate(structured_subquestions, start=1)
        ]

    def _trace_anchor(self, anchor_uri: Any | None, selection_reason: str | None) -> dict[str, Any] | None:
        if anchor_uri is None:
            return None
        uri_text = str(anchor_uri)
        node_type = classify_node(rdflib.URIRef(uri_text), self.graph) if uri_text.startswith("http") else "instance"
        if node_type not in {"instance", "class"}:
            node_type = "instance"
        return {
            "uri": uri_text,
            "node_type": node_type,
            "selection_reason": selection_reason,
        }

    def _trace_top5_properties(
        self,
        ranked_rows: list[dict[str, Any]],
        bundles: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        traced: list[dict[str, Any]] = []
        for rank, row in enumerate(ranked_rows, start=1):
            prop_uri = str(row.get("prop_uri", ""))
            traced.append(
                {
                    "rank": rank,
                    "prop_uri": prop_uri,
                    "direction": row.get("direction"),
                    "bi_encoder_score": row.get("bi_encoder_score"),
                    "rank_dense": row.get("rank_dense"),
                    "rank_lexical": row.get("rank_lexical"),
                    "lexical_score": row.get("lexical_score"),
                    "score_rrf": row.get("score_rrf"),
                    "exact_uri_override": row.get("exact_uri_override"),
                    "final_score": row.get("final_property_score", row.get("final_score")),
                    "belongs_to_bundles": self._bundle_names_for_property(prop_uri, bundles),
                }
            )
        return traced

    def _trace_candidate_paths(self, candidate_paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
        traced: list[dict[str, Any]] = []
        for path_index, path_row in enumerate(candidate_paths, start=1):
            traced.append(
                {
                    "path_index": path_index,
                    "head": path_row.get("head_uri") or path_row.get("head"),
                    "property_uri": path_row.get("property_uri"),
                    "tail": path_row.get("tail_uri") or path_row.get("tail_uri_or_literal") or path_row.get("tail"),
                    "direction": path_row.get("direction"),
                    "verbalization": path_row.get("verbalized_path") or path_row.get("verbalization"),
                }
            )
        return traced

    def _trace_chosen_path(
        self,
        best_path: dict[str, Any] | None,
        path_index: int | None,
        verbalization: str | None,
        cross_encoder_score: float | None,
        tail_node_type: str | None = None,
    ) -> dict[str, Any] | None:
        if not best_path:
            return None
        traced = {
            "path_index": path_index,
            "head": best_path.get("head_uri") or best_path.get("head"),
            "property_uri": best_path.get("property_uri"),
            "tail": best_path.get("tail_uri") or best_path.get("tail_uri_or_literal") or best_path.get("tail"),
            "direction": best_path.get("direction"),
            "verbalization": verbalization,
            "cross_encoder_score": cross_encoder_score,
        }
        if tail_node_type:
            traced["tail_node_type"] = tail_node_type
        return traced

    def _is_inferred_class_anchor(self, anchor: Any) -> bool:
        return str(anchor).strip() in INFERRED_CLASSES

    def _first_instance_of_class(self, class_uri: str) -> rdflib.URIRef:
        class_ref = rdflib.URIRef(class_uri)
        for subj in sorted(self.graph.subjects(RDF.type, class_ref), key=str):
            if classify_node(subj, self.graph) == "instance":
                return subj
        return class_ref

    def _maybe_auto_route_inferred_class(
        self,
        *,
        current_anchor: Any,
    ) -> dict[str, Any] | None:
        """When anchor is an inferred OWL class, append rdf:type hop and skip property retrieval.

        Returns None when the class has already been auto-typed in this run (prevents
        repeated type hops and infinite loops when the class URI is kept as propagated anchor).
        """
        anchor_uri = str(current_anchor).strip()
        if not self._is_inferred_class_anchor(current_anchor):
            return None
        if anchor_uri in self._auto_typed_classes:
            return None
        logger.warning(
            "Inferred class detected: %s → forcing rdf:type, skipping retrieval",
            anchor_uri,
        )
        class_ref = rdflib.URIRef(anchor_uri)
        type_label = get_surface_for_uri(anchor_uri, "class") or uri_local_name(anchor_uri)
        verbal = f"?target is of type {type_label}"
        return {
            "hop": ("?target", RDF.type, class_ref, "outgoing"),
            "verbalization": verbal,
            # Keep the class URI as the propagated anchor so subsequent SQs use the
            # class property cache rather than a concrete instance's triples.
            "next_anchor": class_ref,
            "class_uri": anchor_uri,
        }

    def _apply_inferred_class_auto_route_sq(
        self,
        *,
        sq_index: int,
        sq_text: str,
        anchor_before: Any,
        auto_route: dict[str, Any],
        retained_chain: list[tuple[Any, rdflib.URIRef, Any, str]],
        hop_top3_candidates: list[list[dict[str, Any]]],
        verbalizations_per_hop: list[str],
        warnings: list[str],
        pipeline_trace: dict[str, Any],
    ) -> rdflib.URIRef:
        self._auto_typed_classes.add(auto_route["class_uri"])
        retained_chain.append(auto_route["hop"])
        hop_top3_candidates.append([])
        verbalizations_per_hop.append(auto_route["verbalization"])
        warnings.append(
            f"subquestion_{sq_index}: inferred class auto-type hop for {auto_route['class_uri']}"
        )
        pipeline_trace["subquestion_traces"].append(
            {
                "sq_index": sq_index,
                "sq_text": sq_text,
                "anchor": self._trace_anchor(
                    anchor_before, "inferred_class_auto_rdf_type"
                ),
                "auto_typed": True,
                "top5_properties": [],
                "chosen_property": {
                    "prop_uri": str(RDF.type),
                    "direction": "outgoing",
                },
                "candidate_paths": [],
                "chosen_path": {
                    "head": "?target",
                    "property_uri": str(RDF.type),
                    "tail": auto_route["class_uri"],
                    "direction": "outgoing",
                },
                "tail_propagated_to_next": str(auto_route["next_anchor"]),
            }
        )
        return auto_route["next_anchor"]

    def _coerce_generic_person_class_anchor(
        self,
        subq_selection: dict[str, Any],
        propagated_anchor: Any,
    ) -> dict[str, Any]:
        """Do not replace a propagated instance with the generic Person class."""
        selected = subq_selection.get("selected_anchor")
        if (
            propagated_anchor is not None
            and selected is not None
            and classify_node(propagated_anchor, self.graph) == "instance"
            and classify_node(selected, self.graph) == "class"
            and uri_local_name(str(selected)) == "Person"
        ):
            return {
                **subq_selection,
                "selected_anchor": propagated_anchor,
                "selection_reason": "keep_propagated_instance_over_generic_person_class",
            }
        return subq_selection

    def _instance_anchor_or_keep(self, previous: Any, next_anchor: Any) -> Any:
        """Avoid propagating the generic Person class when an instance anchor is active."""
        if (
            next_anchor is not None
            and previous is not None
            and classify_node(next_anchor, self.graph) == "class"
            and uri_local_name(str(next_anchor)) == "Person"
            and classify_node(previous, self.graph) == "instance"
        ):
            return previous
        return next_anchor

    def _declared_entities_are_property_hints_only(
        self,
        declared_entities: list[str],
        entities_by_surface: dict[str, dict[str, Any]],
    ) -> bool:
        """True when every declared entity is a property/literal hint, not a class anchor."""
        if not declared_entities:
            return False
        for entity in declared_entities:
            candidate = entities_by_surface.get(normalize_subquestion(entity))
            if candidate is None:
                return False
            if candidate.get("node_type") == "class":
                uri = str(candidate.get("uri") or "")
                if uri and is_allowed_property(uri):
                    continue
                return False
        return True

    def _is_person_instance_anchor(self, anchor: Any) -> bool:
        if anchor is None or classify_node(anchor, self.graph) != "instance":
            return False
        uri = str(anchor)
        return "/Person/" in uri or "/person_" in uri.lower()

    def _trace_retained_chain(
        self,
        retained_chain: list[tuple[Any, rdflib.URIRef, Any, str]],
        verbalizations: list[str] | None = None,
        top3_per_hop: list[list[dict[str, Any]]] | None = None,
    ) -> list[dict[str, Any]]:
        traced: list[dict[str, Any]] = []
        for hop_idx, (head, prop, tail, direction) in enumerate(retained_chain, start=1):
            hop = {
                "hop": hop_idx,
                "head": str(head),
                "property_uri": str(prop),
                "tail": str(tail),
                "direction": direction,
            }
            if str(head) == "?target" and str(prop) == str(RDF.type):
                hop["auto_typed"] = True
            if verbalizations and hop_idx - 1 < len(verbalizations):
                hop["verbalization"] = verbalizations[hop_idx - 1]
            if top3_per_hop and hop_idx - 1 < len(top3_per_hop):
                hop["top3_candidates"] = top3_per_hop[hop_idx - 1]
            traced.append(hop)
        return traced

    def _append_pipeline_trace(self, pipeline_trace: dict[str, Any]) -> None:
        _all_traces.append(pipeline_trace)

    def run_diagnostic(self, question: str, question_id: str = "q_runtime") -> dict[str, Any]:
        """Run retrieval branch and preserve partial traceability on failure."""
        self._auto_typed_classes = set()
        warnings: list[str] = []
        error: str | None = None
        linker_payload: dict[str, Any] | None = None
        full_linked_entities: list[dict[str, Any]] = []
        try:
            linker_payload = self.entity_linker.run(question)
            full_linked_entities = self._linked_entities_from_payload(linker_payload)
        except Exception:
            linker_payload = None
            full_linked_entities = self._extract_linked_entities(question)
        pipeline_trace: dict[str, Any] = {
            "question_id": question_id,
            "question_text": question,
            "extracted_entities": self._trace_extracted_entities(full_linked_entities),
            "extracted_literals": self._trace_extracted_literals(linker_payload),
            "selected_bundles": None,
            "decomposition": None,
            "subquestion_traces": [],
            "retained_chain": None,
            "final_answer": None,
            "error": None,
        }
        full_entities_by_surface = {
            str(e.get("surface_form_normalized", "")).strip(): e
            for e in full_linked_entities
            if str(e.get("surface_form_normalized", "")).strip()
        }
        entity_types = self._entity_types_for_routing(full_linked_entities)
        selected_bundles = route_question(
            question=question,
            entity_types=entity_types,
            bundles_path=self.config.bundles_path,
            linked_entities=full_linked_entities,
        )
        self._selected_bundles = selected_bundles
        selected_bundle_names = [
            str(bundle.get("name", "")) for bundle in selected_bundles if bundle.get("name")
        ]
        pipeline_trace["selected_bundles"] = selected_bundle_names

        decomposition = decompose_question_count(
            question,
            [
                {
                    "mention": e.get("surface_form"),
                    "uri": e.get("uri"),
                    "label": e.get("label"),
                }
                for e in full_linked_entities
            ],
            selected_bundles=selected_bundles,
        )
        decomposition_steps = list(decomposition.get("decomposition") or [])
        raw_subqs = decomposition.get("subquestions")
        if isinstance(raw_subqs, list) and all(isinstance(x, dict) for x in raw_subqs):
            structured_subquestions = raw_subqs
        else:
            structured_subquestions = [
                {"text": sq, "entities": []}
                for sq in decomposition.get("subqueries", [])
            ]
        subquestions = [normalize_subquestion(str(sq.get("text", ""))) for sq in structured_subquestions]
        pipeline_trace["decomposition"] = self._trace_decomposition(structured_subquestions)
        if not subquestions:
            pipeline_trace["error"] = "Decomposition returned no sub-questions."
            self._append_pipeline_trace(pipeline_trace)
            return {
                "status": "error",
                "error": "Decomposition returned no sub-questions.",
                "warnings": warnings,
                "anchors": [],
                "subquestions": [],
                "global_anchor_candidates": [],
                "global_target_property_hints": [],
                "selected_initial_anchor": None,
                "selected_bundles": [],
                "retrieval_trace": [],
                "retrieval_result": None,
                "entity_linking_payload": linker_payload,
            }

        global_anchor_candidates = [
            e for e in full_linked_entities if e.get("node_type") in {"instance", "class"}
        ]
        global_target_property_hints = [e for e in full_linked_entities if e.get("node_type") == "property"]
        full_anchors = [
            Anchor(
                surface_form=e["surface_form"],
                surface_form_normalized=e["surface_form_normalized"],
                uri=e["uri"],
                label=e["label"],
                linker_score=e["linker_score"],
            )
            for e in full_linked_entities
            if e.get("node_type") in {"instance", "class"}
        ]

        structured_for_type_constraints = (
            structured_subquestions[:-1] if len(subquestions) >= 2 else structured_subquestions
        )
        steps_for_type_constraints = decomposition_steps[: len(structured_for_type_constraints)]
        type_constraints = self._extract_type_constraints(
            structured_for_type_constraints,
            steps_for_type_constraints,
            full_entities_by_surface,
        )
        class_sq_indices = {tc["sq_index"] for tc in type_constraints}
        pipeline_trace["type_constraints"] = type_constraints
        sq1_type_constraint = next(
            (tc for tc in type_constraints if tc["sq_index"] == 1),
            None,
        )

        sq1_declared_entities = [
            str(x).strip()
            for x in (structured_subquestions[0].get("entities") or [])
            if str(x).strip()
        ]
        sq1_explicit_candidates = [
            full_entities_by_surface.get(normalize_subquestion(entity))
            for entity in sq1_declared_entities
            if full_entities_by_surface.get(normalize_subquestion(entity)) is not None
        ]
        sq1_linked_entities = sq1_explicit_candidates if sq1_explicit_candidates else self._extract_linked_entities(subquestions[0])
        no_anchor_fallback = False
        sq1_selection = self._select_anchor_for_subquestion(
            linked_entities=sq1_linked_entities,
            propagated_anchor=None,
            global_backup_candidates=global_anchor_candidates,
            is_first_subquestion=True,
            question=question,
            is_type_constraint=1 in class_sq_indices,
            type_constraint_class_uri=(
                str(sq1_type_constraint["class_uri"]) if sq1_type_constraint else None
            ),
        )
        selected_initial_anchor_uri = sq1_selection["selected_anchor"]
        selected_initial_anchor = None
        if selected_initial_anchor_uri is not None:
            sq1_uri_text = str(selected_initial_anchor_uri)
            matching_full = [a for a in full_anchors if a.uri == sq1_uri_text]
            if matching_full:
                selected_initial_anchor = matching_full[0]
            else:
                ref = (sq1_selection["anchor_candidates"] or [{}])[0]
                if not ref.get("uri") and sq1_type_constraint:
                    ref = {
                        "surface_form": sq1_type_constraint.get("class_label", ""),
                        "surface_form_normalized": sq1_type_constraint.get("class_label", ""),
                        "label": sq1_type_constraint.get("class_label", ""),
                        "linker_score": 0.0,
                    }
                selected_initial_anchor = Anchor(
                    surface_form=str(ref.get("surface_form", "")),
                    surface_form_normalized=str(ref.get("surface_form_normalized", "")),
                    uri=sq1_uri_text,
                    label=str(ref.get("label", "")),
                    linker_score=float(ref.get("linker_score") or 0.0),
                )
        sq1_anchor_failure_trace: dict[str, Any] | None = None
        if selected_initial_anchor is None:
            no_anchor_fallback = True
            pipeline_trace["subquestion_traces"].append(
                {
                    "sq_index": 1,
                    "sq_text": subquestions[0],
                    "anchor": self._trace_anchor(None, str(sq1_selection["selection_reason"])),
                    "top5_properties": None,
                    "chosen_property": None,
                    "candidate_paths": None,
                    "chosen_path": None,
                    "tail_propagated_to_next": None,
                }
            )
            sq1_anchor_failure_trace = {
                "subquestion_index": 1,
                "subquestion_text": subquestions[0],
                "normalized_subquestion": subquestions[0],
                "extracted_anchor_candidates": sq1_selection["anchor_candidates"],
                "target_property_hints": sq1_selection["target_property_hints"],
                "propagated_anchor_from_previous_path": None,
                "selected_anchor_for_subquestion": None,
                "anchor_selection_reason": sq1_selection["selection_reason"],
                "rejected_property_anchors": sq1_selection["rejected_property_anchors"],
                "global_backup_candidates_considered": sq1_selection.get("global_backup_candidates_considered", []),
            }
        current_anchor_node: Any | None = None
        retained_chain: list[tuple[Any, rdflib.URIRef, Any, str]] = []
        last_subject_change_hop_var: str | None = None
        hop_top3_candidates: list[list[dict[str, Any]]] = []
        verbalizations_per_hop: list[str] = []
        all_candidates: list[dict[str, Any]] = []
        all_top5: list[dict[str, Any]] = []
        all_paths: list[dict[str, Any]] = []
        best_paths: list[dict[str, Any]] = []
        anchor_chaining: list[dict[str, Any]] = []
        trace_files: list[str] = []
        final_answer: str | None = None
        retrieval_trace: list[dict[str, Any]] = []
        if sq1_anchor_failure_trace is not None:
            retrieval_trace.append(sq1_anchor_failure_trace)
        count_sq = subquestions[-1] if subquestions else ""
        retrieval_sq_indices: list[int] = []

        # The last sub-question is the COUNT terminal step.
        # It is excluded from the retrieval loop — the loop
        # runs only on SQ1...SQ_{n-1}.
        if not subquestions:
            # handled below by existing empty-check
            pass
        elif len(subquestions) < 2:
            pipeline_trace["error"] = (
                "COUNT question must have at least 2 "
                "sub-questions (SQ1...SQn-1 + COUNT)."
            )
            self._append_pipeline_trace(pipeline_trace)
            return {
                "status": "error",
                "error": pipeline_trace["error"],
                "warnings": warnings,
                "anchors": [],
                "subquestions": subquestions,
                "global_anchor_candidates": [],
                "global_target_property_hints": [],
                "selected_initial_anchor": None,
                "selected_bundles": [],
                "retrieval_trace": [],
                "retrieval_result": None,
                "entity_linking_payload": linker_payload,
            }
        else:
            # Drop the last SQ (COUNT terminal) from the loop
            subquestions_for_retrieval = subquestions[:-1]
            structured_subquestions_for_retrieval = (
                structured_subquestions[:-1]
            )
            retrieval_sq_indices = retrieval_subquestion_indices(
                len(subquestions_for_retrieval),
                class_sq_indices,
            )

        if 1 not in class_sq_indices and selected_initial_anchor is not None:
            current_anchor_node = rdflib.URIRef(selected_initial_anchor.uri)

        # ── CLASS-ANCHOR FAST PATH ──────────────────────────────
        _is_class_anchor, _class_uri, _class_label = detect_class_anchor(
            decomposition_steps=decomposition_steps,
            type_constraints=type_constraints,
            selected_initial_anchor_uri=(
                selected_initial_anchor.uri
                if selected_initial_anchor
                else None
            ),
            full_linked_entities=full_linked_entities,
            question=question,
        )
        _inferred_membership, _ = resolve_inferred_class_membership(question)
        if _is_class_anchor and (len(subquestions_for_retrieval) > 1 or _inferred_membership):
            # PATH C — class anchor, with COUNT.
            # No path retrieval behind this branch.
            # ValueError from decomposer propagates intentionally
            # (caught at eval harness level, not here).
            logger.info(
                "[class-anchor fast path COUNT] %s — skipping path retriever",
                _class_uri,
            )
            _count_variable = "?target"
            _count_sq_text = count_sq
            _use_count_target = bool(
                (structured_subquestions[-1] if structured_subquestions else {})
                .get("count_target", False)
            )
            if _use_count_target:
                hop_index = 0
                for s in decomposition_steps[:-1]:
                    prop = s.get("expected_property_or_relation", "")
                    if prop in ("rdf:type", "COUNT DISTINCT"):
                        continue
                    hop_index += 1
                    if s.get("subject_change", False):
                        _count_variable = f"?hop_{hop_index}"
            _prompt_pkg = build_class_anchor_prompt(
                question=question,
                class_uri=_class_uri,
                class_label=_class_label,
                decomposition_steps=decomposition_steps,
                selected_bundles=self._selected_bundles or [],
                count_sq=_count_sq_text,
                count_variable=_count_variable,
                is_count=True,
                # used only with KGQA_GENERATION_FIXES=1 (fix 1: literal constants / city filter)
                extracted_literals=self._extracted_literals_for_prompt(linker_payload),
            )
            _router_reif = attach_active_reification_patterns(
                {"selected_bundles": selected_bundle_names}
            )
            pipeline_trace["active_reification_patterns"] = (
                _router_reif.get("active_reification_patterns") or []
            )
            pipeline_trace["system_prompt"] = str(_prompt_pkg.get("system", ""))
            pipeline_trace["user_prompt"] = str(_prompt_pkg.get("user", ""))
            pipeline_trace["reification_injected"] = bool(
                pipeline_trace["active_reification_patterns"]
            )
            _anchor_prefixes = dict(_prompt_pkg.get("prefixes") or {})
            try:
                sparql = generate_sparql(
                    system_prompt=str(_prompt_pkg.get("system", "")),
                    user_prompt=str(_prompt_pkg.get("user", "")),
                )
                success, results, error_msg = execute_sparql(
                    sparql, self.graph, known_prefixes=_anchor_prefixes
                )

                # Retry once on SPARQL parse/execution error
                if not success:
                    _retry_user = (
                        str(_prompt_pkg.get("user", ""))
                        + f"\n\nThe previous SPARQL query failed with "
                        + f"error: {error_msg}\n"
                        + "Please fix the query and return ONLY the "
                        + "corrected SPARQL, no explanation."
                    )
                    sparql = generate_sparql(
                        system_prompt=str(_prompt_pkg.get("system", "")),
                        user_prompt=_retry_user,
                    )
                    success, results, error_msg = execute_sparql(
                        sparql, self.graph, known_prefixes=_anchor_prefixes
                    )

                # Generation fixes v1 (flag KGQA_GENERATION_FIXES=1): grounding check and one correction round
                # for an empty result / COUNT of 0 (the value stays as it is if the correction does not help).
                _guard_corrected = False
                if success:
                    from sparql_guard import check_and_correct

                    sparql, results, _guard_corrected, _guard_info = check_and_correct(
                        sparql, results, _prompt_pkg, self.graph, _anchor_prefixes
                    )

                if success and results:
                    count_value = None
                    for row in results:
                        for val in row:
                            try:
                                count_value = int(val)
                                break
                            except (ValueError, TypeError):
                                continue
                        if count_value is not None:
                            break
                    pipeline_trace["sparql_query"] = sparql
                    pipeline_trace["sparql_status"] = "corrected" if _guard_corrected else "success"
                    pipeline_trace["sparql_valid"] = True
                    pipeline_trace["final_answer"] = count_value
                else:
                    pipeline_trace["sparql_query"] = sparql
                    pipeline_trace["sparql_status"] = "failed"
                    pipeline_trace["sparql_valid"] = False
                    pipeline_trace["final_answer"] = None
                    logger.warning(
                        "Class-anchor COUNT SPARQL failed for "
                        "question_id=%s: %s",
                        question_id,
                        error_msg,
                    )
            except Exception as exc:
                logger.warning(
                    "Class-anchor COUNT SPARQL generation failed for "
                    "question_id=%s: %s",
                    question_id,
                    exc,
                )
                pipeline_trace["sparql_query"] = None
                pipeline_trace["sparql_status"] = "failed"
                pipeline_trace["sparql_valid"] = False
                pipeline_trace["final_answer"] = None
            pipeline_trace["retained_chain"] = []
            pipeline_trace["class_anchor_fast_path"] = True
            self._append_pipeline_trace(pipeline_trace)
            return {
                "status": "error" if error else "success",
                "error": error,
                "warnings": warnings,
                "anchors": full_anchors,
                "subquestions": subquestions,
                "global_anchor_candidates": global_anchor_candidates,
                "global_target_property_hints": global_target_property_hints,
                "selected_initial_anchor": selected_initial_anchor,
                "selected_bundles": selected_bundle_names,
                "retrieval_trace": [],
                "retrieval_result": None,
                "entity_linking_payload": linker_payload,
            }
        # ── END CLASS-ANCHOR FAST PATH ───────────────────────────

        # Anchor selection flow (retrieval loop only; terminal COUNT SQ excluded):
        # - SQ index i is 1-based over subquestions_for_retrieval (last SQ = COUNT, not in loop).
        # - Type-constraint SQs: class URI anchor (class_level_question_anchor); skip retrieval.
        # - CLASS→RESET (when previous_sq_was_class): SQ entity or skipped class URI as anchor.
        # - Anaphoric guard: forced_propagated_anchor when entities empty and propagated anchor exists.
        # - Else: _select_anchor_for_subquestion() with is_type_constraint when applicable.

        previous_sq_was_class = False
        last_skipped_class_uri: str | None = None
        for i, sq in enumerate(
            subquestions_for_retrieval if not no_anchor_fallback else [],
            start=1,
        ):
            if i in class_sq_indices:
                detected_class_uri = next(
                    (tc["class_uri"] for tc in type_constraints if tc["sq_index"] == i),
                    None,
                )
                auto_route = None
                if detected_class_uri:
                    auto_route = self._maybe_auto_route_inferred_class(
                        current_anchor=detected_class_uri
                    )
                    if auto_route is not None:
                        self._auto_typed_classes.add(auto_route["class_uri"])
                        retained_chain.append(auto_route["hop"])
                        hop_top3_candidates.append([])
                        verbalizations_per_hop.append(auto_route["verbalization"])
                        current_anchor_node = auto_route["next_anchor"]
                logger.info("[CLASS CONSTRAINT] SQ%d skipped from retrieval: %s", i, sq)
                pipeline_trace["subquestion_traces"].append(
                    {
                        "sq_index": i,
                        "sq_text": sq,
                        "anchor": self._trace_anchor(
                            rdflib.URIRef(detected_class_uri) if detected_class_uri else None,
                            "class_level_question_anchor",
                        ),
                        "auto_typed": auto_route is not None,
                        "top5_properties": None,
                        "chosen_property": (
                            {"prop_uri": str(RDF.type), "direction": "outgoing"}
                            if auto_route is not None
                            else None
                        ),
                        "candidate_paths": None,
                        "chosen_path": (
                            {
                                "head": "?target",
                                "property_uri": str(RDF.type),
                                "tail": auto_route["class_uri"],
                                "direction": "outgoing",
                            }
                            if auto_route is not None
                            else None
                        ),
                        "tail_propagated_to_next": (
                            str(auto_route["next_anchor"]) if auto_route is not None else None
                        ),
                        "skipped": True,
                        "skip_reason": "class_type_constraint",
                    }
                )
                last_skipped_class_uri = str(detected_class_uri) if detected_class_uri else None
                previous_sq_was_class = True
                continue

            just_after_class_reset = previous_sq_was_class
            if previous_sq_was_class:
                if (
                    current_anchor_node is not None
                    and str(current_anchor_node) in self._auto_typed_classes
                ):
                    # Class already auto-typed (e.g. SeniorPerson from SQ1).
                    # No reset needed — inferred_class_propagated_anchor will
                    # handle the next SQ and build filter hops from ?target.
                    just_after_class_reset = False
                    previous_sq_was_class = False
                    last_skipped_class_uri = None
                else:
                    reset_anchor: rdflib.URIRef | None = None

                    if (
                        current_anchor_node is not None
                        and classify_node(current_anchor_node, self.graph) == "instance"
                    ):
                        reset_anchor = current_anchor_node
                        logger.info(
                            "[CLASS→RESET] Keeping propagated instance anchor: %s",
                            reset_anchor,
                        )

                    # PRIORITY 1: use the linked entity from the CURRENT SQ
                    if reset_anchor is None:
                        sq_entities = structured_subquestions_for_retrieval[i - 1].get("entities") or []
                        for candidate in (full_linked_entities or []):
                            if candidate.get("node_type") == "literal":
                                continue
                            surface = (candidate.get("surface_form") or "").lower()
                            uri = candidate.get("uri", "")
                            for sq_entity in sq_entities:
                                if sq_entity.lower() in surface or surface in sq_entity.lower():
                                    reset_anchor = rdflib.URIRef(str(uri))
                                    logger.info(
                                        "[CLASS→RESET] Using SQ entity as anchor: %s (surface: %s)",
                                        reset_anchor,
                                        surface,
                                    )
                                    break
                            if reset_anchor:
                                break

                    # PRIORITY 2: if no SQ entity found, use the skipped class URI as anchor
                    if reset_anchor is None and last_skipped_class_uri is not None:
                        reset_anchor = rdflib.URIRef(last_skipped_class_uri)
                        logger.info(
                            "[CLASS→RESET] Using skipped class URI as anchor: %s",
                            reset_anchor,
                        )

                    if reset_anchor is not None:
                        current_anchor_node = reset_anchor

                    previous_sq_was_class = False
                    last_skipped_class_uri = None
            else:
                just_after_class_reset = False

            t0 = time.perf_counter()
            current_anchor_before = current_anchor_node
            if current_anchor_node is not None:
                early_auto = self._maybe_auto_route_inferred_class(
                    current_anchor=current_anchor_node
                )
                if early_auto is not None:
                    # Skip auto-route if class already typed AND
                    # this SQ is a filter hop (subject_change=False)
                    sq_struct = (
                        structured_subquestions_for_retrieval[i - 1]
                        if i <= len(structured_subquestions_for_retrieval)
                        else {}
                    )
                    already_typed = (
                        str(current_anchor_node) in self._auto_typed_classes
                    )
                    sq_subject_change = bool(
                        sq_struct.get("subject_change", True)
                    )
                    if already_typed and not sq_subject_change:
                        # Filter hop on already-typed class →
                        # fall through to class-anchor short-circuit
                        pass
                    else:
                        current_anchor_node = self._apply_inferred_class_auto_route_sq(
                            sq_index=i,
                            sq_text=sq,
                            anchor_before=current_anchor_before,
                            auto_route=early_auto,
                            retained_chain=retained_chain,
                            hop_top3_candidates=hop_top3_candidates,
                            verbalizations_per_hop=verbalizations_per_hop,
                            warnings=warnings,
                            pipeline_trace=pipeline_trace,
                        )
                        previous_sq_was_class = True
                        continue
            declared_entities = [
                str(x).strip()
                for x in (structured_subquestions_for_retrieval[i - 1].get("entities") or [])
                if str(x).strip()
            ]
            explicit_candidates = [
                candidate
                for entity in declared_entities
                if (candidate := full_entities_by_surface.get(normalize_subquestion(entity)))
                is not None
                and candidate.get("node_type") != "literal"
            ]
            linked_candidates_for_sq = explicit_candidates if explicit_candidates else self._extract_linked_entities(sq)
            propagated_for_sq = (
                current_anchor_node if (retained_chain or current_anchor_node is not None) else None
            )
            if (
                propagated_for_sq is not None
                and str(propagated_for_sq) in self._auto_typed_classes
            ):
                # The propagated anchor is an already-auto-typed inferred class (e.g.
                # covid:SeniorPerson).  _select_anchor_for_subquestion only accepts
                # instance anchors via _propagated_instance_uri(), so it would return
                # None and break the chain.  Instead, pass the class URI directly —
                # the class-anchor short-circuit downstream will build the synthetic hop.
                logger.info(
                    "[anchor] COUNT SQ%d: inferred_class_propagated_anchor → %s",
                    i,
                    propagated_for_sq,
                )
                subq_selection = {
                    "selected_anchor": propagated_for_sq,
                    "selection_reason": "inferred_class_propagated_anchor",
                    "anchor_candidates": linked_candidates_for_sq,
                    "target_property_hints": [
                        e for e in linked_candidates_for_sq if e.get("node_type") == "property"
                    ],
                    "rejected_property_anchors": [
                        e for e in linked_candidates_for_sq if e.get("node_type") == "property"
                    ],
                }
            elif (
                i > 0
                and propagated_for_sq is not None
                and not just_after_class_reset
                and (
                    not declared_entities
                    or (
                        self._is_person_instance_anchor(propagated_for_sq)
                        and self._declared_entities_are_property_hints_only(
                            declared_entities, full_entities_by_surface
                        )
                    )
                )
            ):
                forced_anchor = propagated_for_sq
                logger.info(
                    "[anchor] COUNT SQ%d: forced_propagated_anchor → %s",
                    i,
                    forced_anchor,
                )
                subq_selection = {
                    "selected_anchor": forced_anchor,
                    "selection_reason": "forced_propagated_anchor",
                    "anchor_candidates": linked_candidates_for_sq,
                    "target_property_hints": [
                        e for e in linked_candidates_for_sq if e.get("node_type") == "property"
                    ],
                    "rejected_property_anchors": [
                        e for e in linked_candidates_for_sq if e.get("node_type") == "property"
                    ],
                }
            else:
                sq_type_constraint = next(
                    (tc for tc in type_constraints if tc["sq_index"] == i),
                    None,
                )
                subq_selection = self._select_anchor_for_subquestion(
                    linked_entities=linked_candidates_for_sq,
                    propagated_anchor=propagated_for_sq,
                    global_backup_candidates=global_anchor_candidates,
                    is_first_subquestion=(i == 1 and not retained_chain and 1 not in class_sq_indices),
                    question=question,
                    is_type_constraint=i in class_sq_indices,
                    type_constraint_class_uri=(
                        str(sq_type_constraint["class_uri"]) if sq_type_constraint else None
                    ),
                )
            subq_selection = self._coerce_generic_person_class_anchor(
                subq_selection,
                propagated_for_sq if propagated_for_sq is not None else current_anchor_before,
            )
            if subq_selection["selected_anchor"] is None:
                fallback_auto = (
                    self._maybe_auto_route_inferred_class(current_anchor=current_anchor_before)
                    if current_anchor_before is not None
                    else None
                )
                if fallback_auto is not None:
                    current_anchor_node = self._apply_inferred_class_auto_route_sq(
                        sq_index=i,
                        sq_text=sq,
                        anchor_before=current_anchor_before,
                        auto_route=fallback_auto,
                        retained_chain=retained_chain,
                        hop_top3_candidates=hop_top3_candidates,
                        verbalizations_per_hop=verbalizations_per_hop,
                        warnings=warnings,
                        pipeline_trace=pipeline_trace,
                    )
                    previous_sq_was_class = True
                    continue
                if not retained_chain:
                    no_anchor_fallback = True
                    error = None
                else:
                    error = str(subq_selection["selection_reason"])
                retrieval_trace.append(
                    {
                        "subquestion_index": i,
                        "subquestion_text": sq,
                        "normalized_subquestion": sq,
                        "extracted_anchor_candidates": subq_selection["anchor_candidates"],
                        "target_property_hints": subq_selection["target_property_hints"],
                        "propagated_anchor_from_previous_path": str(current_anchor_before) if current_anchor_before is not None else None,
                        "selected_anchor_for_subquestion": None,
                        "anchor_selection_reason": subq_selection["selection_reason"],
                        "rejected_property_anchors": subq_selection["rejected_property_anchors"],
                        "global_backup_candidates_considered": subq_selection.get("global_backup_candidates_considered", []),
                        "current_anchor": str(current_anchor_before) if current_anchor_before is not None else None,
                        "candidate_properties": {
                            "candidates": [],
                            "total_before_filters": 0,
                            "after_non_relevant_filter": 0,
                            "after_whitelist": 0,
                            "outgoing": [],
                            "incoming": [],
                        },
                        "top5_bi_encoder": [],
                        "candidate_paths": [],
                        "cross_encoder": {"scores": [], "best_index": None, "tie_breaker_used": False},
                        "best_path": None,
                        "next_anchor": None,
                        "reason_no_path_generated": "No valid instance/class anchor found for subquestion.",
                        "intermediate_literal_result": None,
                        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                    }
                )
                pipeline_trace["subquestion_traces"].append(
                    {
                        "sq_index": i,
                        "sq_text": sq,
                        "anchor": self._trace_anchor(None, str(subq_selection["selection_reason"])),
                        "top5_properties": None,
                        "chosen_property": None,
                        "candidate_paths": None,
                        "chosen_path": None,
                        "tail_propagated_to_next": None,
                    }
                )
                break
            current_anchor_node = subq_selection["selected_anchor"]
            current_anchor_before = current_anchor_node
            auto_route = self._maybe_auto_route_inferred_class(current_anchor=current_anchor_node)
            if auto_route is not None:
                sq_struct = (
                    structured_subquestions_for_retrieval[i - 1]
                    if i <= len(structured_subquestions_for_retrieval)
                    else {}
                )
                already_typed = (
                    str(current_anchor_node) in self._auto_typed_classes
                )
                sq_subject_change = bool(
                    sq_struct.get("subject_change", True)
                )
                if already_typed and not sq_subject_change:
                    # Filter hop on already-typed class →
                    # fall through to class-anchor short-circuit
                    pass
                else:
                    current_anchor_node = self._apply_inferred_class_auto_route_sq(
                        sq_index=i,
                        sq_text=sq,
                        anchor_before=current_anchor_before,
                        auto_route=auto_route,
                        retained_chain=retained_chain,
                        hop_top3_candidates=hop_top3_candidates,
                        verbalizations_per_hop=verbalizations_per_hop,
                        warnings=warnings,
                        pipeline_trace=pipeline_trace,
                    )
                    previous_sq_was_class = True
                    continue
            candidate_info = self._retrieve_candidate_properties_with_stats(current_anchor_node)
            if candidate_info.get("inferred_class_auto_route"):
                auto_route = self._maybe_auto_route_inferred_class(
                    current_anchor=current_anchor_node
                )
                if auto_route is not None:
                    current_anchor_node = self._apply_inferred_class_auto_route_sq(
                        sq_index=i,
                        sq_text=sq,
                        anchor_before=current_anchor_before,
                        auto_route=auto_route,
                        retained_chain=retained_chain,
                        hop_top3_candidates=hop_top3_candidates,
                        verbalizations_per_hop=verbalizations_per_hop,
                        warnings=warnings,
                        pipeline_trace=pipeline_trace,
                    )
                    previous_sq_was_class = True
                    continue
            candidates = candidate_info["candidates"]
            bundle_hints: list[dict[str, Any]] = []
            for bundle in (self._selected_bundles or []):
                for prop in bundle.get("properties", []):
                    predicate = str(prop.get("predicate", "")).strip()
                    if not predicate:
                        continue
                    hint_uri = predicate
                    if not hint_uri.startswith("http"):
                        try:
                            hint_uri = str(self.graph.namespace_manager.expand_curie(hint_uri))
                        except Exception:
                            pass
                    bundle_hints.append(
                        {
                            "prop_uri": predicate,
                            "uri": hint_uri,
                            "weight": 0.20,
                            "source": f"bundle:{bundle['name']}",
                        }
                    )
            existing_hints = subq_selection.get("target_property_hints") or []
            merged: dict[str, dict[str, Any]] = {}
            for h in existing_hints + bundle_hints:
                uri = h["prop_uri"] if "prop_uri" in h else str(h.get("uri", "")).strip()
                if not uri:
                    continue
                if uri not in merged or h.get("weight", 0) > merged[uri].get("weight", 0):
                    merged[uri] = h
            merged_hints = list(merged.values())
            raw_context = " | ".join(
                f"{b['name']}: {b['description']}"
                for b in (self._selected_bundles or [])
            )
            bundle_context = raw_context[:800] + "…" if len(raw_context) > 800 else raw_context
            bundle_context = bundle_context or None
            try:
                ranked = self.bi_ranker.rank_properties(
                    sq,
                    candidates,
                    self.graph,
                    top_k=self.config.bi_encoder_pool_k,
                    target_property_hints=merged_hints,
                    bundle_context=bundle_context,
                )
            except TypeError:
                ranked = self.bi_ranker.rank_properties(
                    sq,
                    candidates,
                    self.graph,
                    top_k=self.config.bi_encoder_pool_k,
                )
            bundle_context_preview = (bundle_context or "")[:200]
            ranked_for_trace = ranked[: self.config.top_k_properties]
            top_5_properties = [
                {
                    "prop_uri": row.prop_uri,
                    "bi_encoder_score": row.bi_encoder_score,
                    "rank_dense": row.rank_dense,
                    "rank_lexical": row.rank_lexical,
                    "lexical_score": row.lexical_score,
                    "score_rrf": row.score_rrf,
                    "exact_uri_override": row.exact_uri_override,
                    "final_score": row.final_property_score,
                }
                for row in ranked_for_trace
            ]
            top_props: list[dict[str, Any]] = []
            for row in ranked:
                if hasattr(row, "__dataclass_fields__"):
                    top_props.append(asdict(row))
                else:
                    top_props.append(dict(row))
            trace_top_props = top_props[: self.config.top_k_properties]
            if len(top_props) == 0:
                error = (
                    f"No valid properties after filters for subquestion {i}. "
                    f"current_anchor={str(current_anchor_before)}, "
                    f"total_before_filters={candidate_info['total_before_filters']}, "
                    f"after_non_relevant_filter={candidate_info['after_non_relevant_filter']}, "
                    f"after_whitelist={candidate_info['after_whitelist']}"
                )
                retrieval_trace.append(
                    {
                        "subquestion_index": i,
                        "subquestion_text": sq,
                        "normalized_subquestion": sq,
                        "extracted_anchor_candidates": subq_selection["anchor_candidates"],
                        "target_property_hints": subq_selection["target_property_hints"],
                        "propagated_anchor_from_previous_path": str(current_anchor_before) if current_anchor_before is not None else None,
                        "selected_anchor_for_subquestion": str(current_anchor_before),
                        "anchor_selection_reason": subq_selection["selection_reason"],
                        "rejected_property_anchors": subq_selection["rejected_property_anchors"],
                        "global_backup_candidates_considered": subq_selection.get("global_backup_candidates_considered", []),
                        "current_anchor": str(current_anchor_before),
                        "candidate_properties": candidate_info,
                        "top5_bi_encoder": [],
                        "candidate_paths": [],
                        "cross_encoder": {"scores": [], "best_index": None, "tie_breaker_used": False},
                        "best_path": None,
                        "next_anchor": None,
                        "reason_no_path_generated": "No valid properties available after whitelist and non-relevant filtering.",
                        "intermediate_literal_result": None,
                        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                    }
                )
                pipeline_trace["subquestion_traces"].append(
                    {
                        "sq_index": i,
                        "sq_text": sq,
                        "anchor": self._trace_anchor(current_anchor_before, str(subq_selection["selection_reason"])),
                        "top5_properties": [],
                        "chosen_property": None,
                        "candidate_paths": None,
                        "chosen_path": None,
                        "tail_propagated_to_next": None,
                    }
                )
                break
            if len(top_props) < self.config.top_k_properties:
                warnings.append("Fewer than top_k_properties valid properties available after filtering.")

            # CLASS ANCHOR — path generator walks real instance triples.  For class
            # anchors (e.g. person:Person) there are no outgoing data triples, so
            # generate_paths always returns empty.  Skip it and build one synthetic
            # hop directly from the top-1 bi-encoder property, then propagate a
            # SPARQL-variable placeholder as the next anchor.
            if classify_node(current_anchor_node, self.graph) == "class" and top_props:
                top_prop = top_props[0]
                tail_var = rdflib.URIRef(f"?hop_{i}")
                retained_chain.append((
                    "?target",
                    rdflib.URIRef(top_prop["prop_uri"]),
                    tail_var,
                    top_prop.get("direction", "outgoing"),
                ))
                hop_top3_candidates.append([])
                verbalizations_per_hop.append(
                    f"?target {uri_local_name(top_prop['prop_uri'])} ?hop_{i}"
                )
                warnings.append(
                    f"subquestion_{i}: class anchor — path generator skipped, "
                    f"synthetic hop from {top_prop['prop_uri']}"
                )
                logger.info(
                    "[class-anchor] SQ%d: built synthetic hop ?target %s ?hop_%d",
                    i, top_prop["prop_uri"], i,
                )
                pipeline_trace["subquestion_traces"].append({
                    "sq_index": i,
                    "sq_text": sq,
                    "anchor": self._trace_anchor(
                        current_anchor_before, str(subq_selection["selection_reason"])
                    ),
                    "class_anchor_synthetic_hop": True,
                    "top5_properties": self._trace_top5_properties(
                        trace_top_props, self._selected_bundles or []
                    ),
                    "chosen_property": {
                        "prop_uri": top_prop["prop_uri"],
                        "direction": top_prop.get("direction", "outgoing"),
                    },
                    "candidate_paths": [],
                    "chosen_path": {
                        "head": "?target",
                        "property_uri": top_prop["prop_uri"],
                        "tail": f"?hop_{i}",
                        "direction": top_prop.get("direction", "outgoing"),
                    },
                    "tail_propagated_to_next": f"?hop_{i}",
                })
                # Keep the class URI as anchor so subsequent SQs also benefit
                # from this short-circuit rather than inheriting a fake ?hop_N URI.
                current_anchor_node = current_anchor_before
                continue

            generated = generate_paths(self.graph, current_anchor_node, top_props)
            is_terminal_hop = is_terminal_retrieval_hop(i, retrieval_sq_indices)
            generated = supplement_terminal_event_hop(
                self.graph,
                current_anchor_node,
                generated,
                is_terminal_hop=is_terminal_hop,
            )
            if len(generated) == 0:
                error = (
                    f"No candidate paths generated for subquestion {i}. "
                    f"current_anchor={str(current_anchor_before)}, "
                    f"ranked_properties={len(top_props)}"
                )
                retrieval_trace.append(
                    {
                        "subquestion_index": i,
                        "subquestion_text": sq,
                        "normalized_subquestion": sq,
                        "extracted_anchor_candidates": subq_selection["anchor_candidates"],
                        "target_property_hints": subq_selection["target_property_hints"],
                        "propagated_anchor_from_previous_path": str(current_anchor_before) if current_anchor_before is not None else None,
                        "selected_anchor_for_subquestion": str(current_anchor_before),
                        "anchor_selection_reason": subq_selection["selection_reason"],
                        "rejected_property_anchors": subq_selection["rejected_property_anchors"],
                        "global_backup_candidates_considered": subq_selection.get("global_backup_candidates_considered", []),
                        "current_anchor": str(current_anchor_before),
                        "candidate_properties": candidate_info,
                        "bundle_context_preview": bundle_context_preview,
                        "top_5_properties": top_5_properties,
                        "top5_bi_encoder": trace_top_props,
                        "candidate_paths": [],
                        "cross_encoder": {"scores": [], "best_index": None, "tie_breaker_used": False},
                        "best_path": None,
                        "next_anchor": None,
                        "reason_no_path_generated": "No candidate path could be instantiated from ranked properties.",
                        "intermediate_literal_result": None,
                        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                    }
                )
                pipeline_trace["subquestion_traces"].append(
                    {
                        "sq_index": i,
                        "sq_text": sq,
                        "anchor": self._trace_anchor(current_anchor_before, str(subq_selection["selection_reason"])),
                        "top5_properties": self._trace_top5_properties(trace_top_props, self._selected_bundles or []),
                        "chosen_property": None,
                        "candidate_paths": None,
                        "chosen_path": None,
                        "tail_propagated_to_next": None,
                    }
                )
                break
            if len(generated) < len(top_props):
                warnings.append(
                    f"subquestion_{i}: only {len(generated)} paths generated from {len(top_props)} ranked properties, continuing."
                )

            verbalized = [
                verbalize_chain(retained_chain, (p.head, p.property_uri, p.tail, p.direction), self.graph)
                for p in generated
            ]
            bi_scores = [p.bi_encoder_score for p in generated]
            cross_encoder_query = f"{question} | {sq}"
            best_idx, ce_scores, tie_used = self.cross_ranker.rank_paths(cross_encoder_query, verbalized, bi_scores)
            best_idx, direction_overridden = select_terminal_hop_path_index(
                generated,
                ce_scores,
                bi_scores,
                is_terminal_hop=is_terminal_hop,
                graph=self.graph,
            )
            if direction_overridden:
                warnings.append(
                    f"subquestion_{i}: terminal hop direction overridden from incoming to outgoing"
                )
            if not generated:
                error = (
                    f"No candidate paths available for subquestion {i} "
                    f"(empty generated set after ranking)."
                )
                logger.warning(
                    "[MultiHopCount] %s question_id=%s anchor=%s",
                    error,
                    question_id,
                    current_anchor_before,
                )
                break
            if best_idx < 0 or best_idx >= len(generated):
                logger.warning(
                    "[MultiHopCount] best_idx=%s out of range (n_paths=%s) for "
                    "subquestion %s question_id=%s — using index 0",
                    best_idx,
                    len(generated),
                    i,
                    question_id,
                )
                best_idx = 0
            best_path = generated[best_idx]
            chosen_tail_node_type = classify_node(best_path.tail, self.graph)

            ranked_path_indices = sorted(
                range(len(ce_scores)),
                key=lambda idx: (ce_scores[idx], bi_scores[idx]),
                reverse=True,
            )
            top3_for_hop: list[dict[str, Any]] = []
            for rank, path_idx in enumerate(ranked_path_indices[:3], start=1):
                gen_p = generated[path_idx]
                top3_for_hop.append(
                    {
                        "property_uri": str(gen_p.property_uri),
                        "tail": str(gen_p.tail),
                        "direction": gen_p.direction,
                        "verbalization": verbalized[path_idx] if path_idx < len(verbalized) else "",
                        "cross_encoder_score": float(ce_scores[path_idx]),
                        "rank": rank,
                    }
                )
            # CHANGE B: retain top-3 CE-ranked paths per hop for the LLM (JSON + prompt walkthrough).
            hop_top3_candidates.append(top3_for_hop)

            decision = derive_next_anchor(best_path.tail, i, len(subquestions_for_retrieval))
            retained_chain.append((best_path.head, best_path.property_uri, best_path.tail, best_path.direction))
            sq_subject_change = bool(
                (structured_subquestions_for_retrieval[i - 1]
                 if i <= len(structured_subquestions_for_retrieval)
                 else {}).get("subject_change", True)
            )
            if is_terminal_hop:
                retained_chain, extension_meta = try_extend_chain_last_hop(
                    self.graph,
                    retained_chain,
                    self._retrieve_candidate_properties,
                )
                if extension_meta:
                    warnings.append(
                        f"subquestion_{i}: chain extended past event node via "
                        f"{extension_meta['property_uri']}"
                    )
                    hop_top3_candidates.append([])
            verbalizations_per_hop.append(verbalized[best_idx] if best_idx < len(verbalized) else "")

            if decision.answer_literal is not None:
                final_answer = str(decision.answer_literal)
            elif decision.requires_reextract_next_sq:
                if i < len(subquestions_for_retrieval):
                    next_anchors = self._extract_linked_anchors(subquestions_for_retrieval[i])
                    if not next_anchors:
                        logger.info(
                            "[LITERAL RECOVERY] No entities in next SQ — "
                            "keeping current anchor %s",
                            current_anchor_node,
                        )
                    else:
                        if sq_subject_change:
                            current_anchor_node = rdflib.URIRef(next_anchors[0].uri)
            elif decision.next_anchor is not None:
                next_node = decision.next_anchor
                if isinstance(next_node, rdflib.URIRef) and self._is_property_node(str(next_node)):
                    error = "Propagated anchor is property; properties cannot be anchors"
                    candidate_paths_trace = [
                        {
                            "head_uri": str(p.head),
                            "property_uri": str(p.property_uri),
                            "tail_uri": str(p.tail),
                            "direction": p.direction,
                            "verbalized_path": verbalized[path_idx] if path_idx < len(verbalized) else "",
                        }
                        for path_idx, p in enumerate(generated)
                    ]
                    pipeline_trace["subquestion_traces"].append(
                        {
                            "sq_index": i,
                            "sq_text": sq,
                            "cross_encoder_query": cross_encoder_query,
                            "anchor": self._trace_anchor(current_anchor_before, str(subq_selection["selection_reason"])),
                            "top5_properties": self._trace_top5_properties(trace_top_props, self._selected_bundles or []),
                            "chosen_property": {
                                "prop_uri": str(best_path.property_uri),
                                "direction": best_path.direction,
                            },
                            "candidate_paths": self._trace_candidate_paths(candidate_paths_trace),
                            "chosen_path": self._trace_chosen_path(
                                {
                                    "head_uri": str(best_path.head),
                                    "property_uri": str(best_path.property_uri),
                                    "tail_uri": str(best_path.tail),
                                    "direction": best_path.direction,
                                },
                                best_idx + 1,
                                verbalized[best_idx] if best_idx < len(verbalized) else None,
                                ce_scores[best_idx] if best_idx < len(ce_scores) else None,
                                chosen_tail_node_type,
                            ),
                            "tail_propagated_to_next": None,
                        }
                    )
                    break
                if sq_subject_change:
                    current_anchor_node = self._instance_anchor_or_keep(
                        current_anchor_before, next_node
                    )
                    last_subject_change_hop_var = f"?hop_{len(retained_chain)}"

            payload = {
                "question_id": question_id,
                "subquestion_index": i,
                "subquestion_text": sq,
                "cross_encoder_query": cross_encoder_query,
                "candidate_properties_total": candidate_info["total_before_filters"],
                "candidate_properties_after_whitelist": candidate_info["after_whitelist"],
                "top5_bi_encoder": trace_top_props,
                "paths_verbalized": verbalized,
                "cross_encoder_scores": ce_scores,
                "best_path": {
                    "head_uri": str(best_path.head),
                    "property_uri": str(best_path.property_uri),
                    "tail_uri": str(best_path.tail),
                    "direction": best_path.direction,
                },
                "next_anchor": {
                    "uri": str(current_anchor_node) if current_anchor_node is not None else None,
                    "derivation": decision.derivation,
                },
                "tie_breaker_used": tie_used,
                "intermediate_literal_result": decision.intermediate_literal_result,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
            trace_path = self.trace_logger.log(question_id, payload)
            trace_files.append(str(trace_path))

            all_candidates.append({"subquestion_index": i, "candidates": candidates, "stats": candidate_info})
            all_top5.append({"subquestion_index": i, "top5": trace_top_props})
            all_paths.append(
                {
                    "subquestion_index": i,
                    "candidate_paths": [
                        {
                            "head_uri": str(p.head),
                            "property_uri": str(p.property_uri),
                            "tail_uri": str(p.tail),
                            "direction": p.direction,
                            "verbalized_path": verbalized[path_idx] if path_idx < len(verbalized) else "",
                        }
                        for path_idx, p in enumerate(generated)
                    ],
                }
            )
            best_paths.append({"subquestion_index": i, "best_path": payload["best_path"]})
            anchor_chaining.append({"subquestion_index": i, "next_anchor": payload["next_anchor"]})
            retrieval_trace.append(
                {
                    "subquestion_index": i,
                    "subquestion_text": sq,
                    "normalized_subquestion": sq,
                    "extracted_anchor_candidates": subq_selection["anchor_candidates"],
                    "target_property_hints": subq_selection["target_property_hints"],
                    "propagated_anchor_from_previous_path": str(current_anchor_before) if current_anchor_before is not None else None,
                    "selected_anchor_for_subquestion": str(current_anchor_before),
                    "anchor_selection_reason": subq_selection["selection_reason"],
                    "rejected_property_anchors": subq_selection["rejected_property_anchors"],
                    "global_backup_candidates_considered": subq_selection.get("global_backup_candidates_considered", []),
                    "current_anchor": str(current_anchor_before),
                    "candidate_properties": candidate_info,
                    "bundle_context_preview": bundle_context_preview,
                    "top_5_properties": top_5_properties,
                    "top5_bi_encoder": trace_top_props,
                    "candidate_paths": all_paths[-1]["candidate_paths"],
                    "cross_encoder": {"scores": ce_scores, "best_index": best_idx, "tie_breaker_used": tie_used},
                    "cross_encoder_query": cross_encoder_query,
                    "best_path": payload["best_path"],
                    "next_anchor": payload["next_anchor"],
                    "intermediate_literal_result": decision.intermediate_literal_result,
                    "elapsed_ms": payload["elapsed_ms"],
                }
            )
            pipeline_trace["subquestion_traces"].append(
                {
                    "sq_index": i,
                    "sq_text": sq,
                    "cross_encoder_query": cross_encoder_query,
                    "anchor": self._trace_anchor(current_anchor_before, str(subq_selection["selection_reason"])),
                            "top5_properties": self._trace_top5_properties(trace_top_props, self._selected_bundles or []),
                    "chosen_property": {
                        "prop_uri": str(best_path.property_uri),
                        "direction": best_path.direction,
                    },
                    "candidate_paths": self._trace_candidate_paths(all_paths[-1]["candidate_paths"]),
                    "chosen_path": self._trace_chosen_path(
                        payload["best_path"],
                        best_idx + 1,
                        verbalized[best_idx] if best_idx < len(verbalized) else None,
                        ce_scores[best_idx] if best_idx < len(ce_scores) else None,
                        chosen_tail_node_type,
                    ),
                    "tail_propagated_to_next": (
                        payload["next_anchor"].get("uri") if i < len(subquestions_for_retrieval) else None
                    ),
                }
            )

        count_sq_struct = structured_subquestions[-1] if structured_subquestions else {}
        use_count_target = bool(count_sq_struct.get("count_target", False))
        if use_count_target and last_subject_change_hop_var is not None:
            count_variable = last_subject_change_hop_var
        else:
            count_variable = "?target"
        # Fix 5 (generation fixes v1, KGQA_GENERATION_FIXES=1): the question counts dates / values and the retained
        # chain ends on the matching value step (e.g. time:inXSDDate): count the values reached by that last hop.
        from sparql_guard import counts_literal_values, generation_fixes_enabled, is_value_wrapper

        if generation_fixes_enabled() and retained_chain:
            _wanted = counts_literal_values(question, str(count_sq or ""))
            if _wanted and is_value_wrapper(str(retained_chain[-1][1])) == _wanted:
                count_variable = f"?hop_{len(retained_chain)}"

        resolved_final_answer = final_answer if final_answer is not None else (str(retained_chain[-1][2]) if retained_chain else None)
        retained_chain_payload: list[dict[str, Any]] = []
        for hop_i, (h, p, t, d) in enumerate(retained_chain):
            hop_dict: dict[str, Any] = {
                "head_uri": str(h),
                "property_uri": str(p),
                "tail_uri": str(t),
                "direction": d,
            }
            if hop_i < len(hop_top3_candidates):
                hop_dict["top3_candidates"] = hop_top3_candidates[hop_i]
            retained_chain_payload.append(hop_dict)
        validate_chain_direction(retained_chain_payload)
        retrieval_result = RetrievalResult(
            retained_chain=retained_chain_payload,
            candidate_properties=all_candidates,
            top5_properties=all_top5,
            candidate_paths=all_paths,
            best_path_per_subquestion=best_paths,
            next_anchor_chaining=anchor_chaining,
            trace_files=trace_files,
            final_answer=resolved_final_answer,
        )
        pipeline_trace["retained_chain"] = self._trace_retained_chain(
            retained_chain,
            verbalizations_per_hop,
            hop_top3_candidates,
        )
        if (pipeline_trace["retained_chain"] or type_constraints or no_anchor_fallback) and not error:
            try:
                traced_retained_chain = pipeline_trace["retained_chain"] or []
                entities_for_prompt = [
                    {
                        "uri": entity.get("uri"),
                        "label": (
                            entity.get("label")
                            or entity.get("surface_form")
                        ),
                    }
                    for entity in full_linked_entities
                    if entity.get("node_type") != "literal"
                ]
                sparql_type_constraints = list(type_constraints)
                if (
                    no_anchor_fallback
                    and not traced_retained_chain
                    and not sparql_type_constraints
                ):
                    sparql_type_constraints = [
                        {
                            "sq_index": 1,
                            "class_uri": "http://ontology.eil.utoronto.ca/icity/Person/Person",
                            "class_label": "Person",
                        }
                    ]
                if no_anchor_fallback and not traced_retained_chain:
                    traced_retained_chain = [
                        {
                            "hop": 1,
                            "head": "http://ontology.eil.utoronto.ca/icity/Person/Person",
                            "property_uri": "http://ontology.eil.utoronto.ca/icontact.owl#hasCity",
                            "tail": "",
                            "direction": "outgoing",
                            "verbalization": "No path retrieval — use city literal filter.",
                        }
                    ]
                    if not entities_for_prompt and sparql_type_constraints:
                        entities_for_prompt = [
                            {
                                "uri": sparql_type_constraints[0].get("class_uri"),
                                "label": sparql_type_constraints[0].get("class_label", "Person"),
                            }
                        ]
                selected_for_prompt = list(pipeline_trace.get("selected_bundles") or [])
                router_output = attach_active_reification_patterns(
                    {"selected_bundles": selected_for_prompt}
                )
                active_pattern_ids = router_output.get("active_reification_patterns") or []
                pipeline_trace["active_reification_patterns"] = active_pattern_ids
                prompt_package = build_prompt_multihop_count(
                    question=question,
                    retained_chain=traced_retained_chain,
                    entities=entities_for_prompt,
                    type_constraints=sparql_type_constraints,
                    count_sq=count_sq,
                    count_variable=count_variable,
                    extracted_literals=self._extracted_literals_for_prompt(linker_payload),
                    selected_bundle_names=selected_for_prompt,
                )
                system_prompt = str(prompt_package.get("system", ""))
                pipeline_trace["system_prompt_hash"] = hashlib.sha256(
                    system_prompt.encode("utf-8")
                ).hexdigest()
                pipeline_trace["system_prompt"] = system_prompt
                pipeline_trace["user_prompt"] = str(prompt_package.get("user", ""))
                pipeline_trace["reification_injected"] = bool(active_pattern_ids)
                prefixes = extract_prefixes_from_chain(
                    traced_retained_chain
                )
                sparql = generate_sparql(
                    system_prompt=str(
                        prompt_package.get("system", "")
                    ),
                    user_prompt=str(
                        prompt_package.get("user", "")
                    ),
                )
                success, results, error_msg = execute_sparql(
                    sparql, self.graph, known_prefixes=prefixes
                )
                # Generation fixes v1 (flag KGQA_GENERATION_FIXES=1): grounding check and one correction round
                # for an empty result / COUNT of 0. No-op when the flag is off.
                _guard_corrected2 = False
                if success:
                    from sparql_guard import check_and_correct

                    sparql, results, _guard_corrected2, _guard_info2 = check_and_correct(
                        sparql, results, prompt_package, self.graph, prefixes
                    )
                if success and results:
                    # Extract integer count from results
                    count_value = None
                    for row in results:
                        for val in row:
                            try:
                                count_value = int(val)
                                break
                            except (ValueError, TypeError):
                                continue
                        if count_value is not None:
                            break
                    pipeline_trace["sparql_query"] = sparql
                    pipeline_trace["sparql_status"] = "corrected" if _guard_corrected2 else "success"
                    pipeline_trace["sparql_valid"] = True
                    pipeline_trace["final_answer"] = count_value
                else:
                    # No correction, no fallback — fail loud
                    pipeline_trace["sparql_query"] = sparql
                    pipeline_trace["sparql_status"] = "failed"
                    pipeline_trace["sparql_valid"] = False
                    pipeline_trace["final_answer"] = None
                    logger.warning(
                        "COUNT SPARQL failed for "
                        "question_id=%s: %s",
                        question_id,
                        error_msg,
                    )
            except Exception as exc:
                logger.warning(
                    "COUNT SPARQL generation failed for "
                    "question_id=%s: %s",
                    question_id,
                    exc,
                )
        else:
            pipeline_trace["final_answer"] = (
                resolved_final_answer
            )
        pipeline_trace["error"] = error
        self._append_pipeline_trace(pipeline_trace)
        return {
            "status": "error" if error else "success",
            "error": error,
            "warnings": warnings,
            "anchors": full_anchors,
            "subquestions": subquestions,
            "global_anchor_candidates": global_anchor_candidates,
            "global_target_property_hints": global_target_property_hints,
            "selected_initial_anchor": selected_initial_anchor,
            "selected_bundles": selected_bundle_names,
            "retrieval_trace": retrieval_trace,
            "retrieval_result": retrieval_result,
            "entity_linking_payload": linker_payload,
        }

    def run_count(self, question: str, question_id: str = "q_runtime") -> RetrievalResult:
        """Run retrieval branch and return chain/path artifacts for downstream SPARQL layer."""
        diagnostic = self.run_diagnostic(question=question, question_id=question_id)
        if diagnostic["status"] != "success":
            raise ValueError(str(diagnostic["error"]))
        return diagnostic["retrieval_result"]
