"""Terminal-hop direction preference and incomplete-chain extension."""

from __future__ import annotations

import logging
from typing import Any, Callable

import rdflib
from rdflib.namespace import OWL, RDF, RDFS
from rdflib.term import Literal, URIRef

from dictionnaire.kgqa_whitelist import uri_local_name
from multi_hop.path_generator import GeneratedPath, _node_sort_key, generate_paths

logger = logging.getLogger(__name__)

EVENT_CLASS_URIS = frozenset(
    {
        "http://ontology.eil.utoronto.ca/icity/COVID#CovidTest",
        "http://ontology.eil.utoronto.ca/icity/COVID#Vaccination",
        "http://ontology.eil.utoronto.ca/icity/COVID#ContactPerson",
        "http://ontology.eil.utoronto.ca/icity/COVID#PersonHealthStateCovid",
        "http://ontology.eil.utoronto.ca/icity/COVID#health_state_record",
    }
)

_SKIP_EXTENSION_PREDICATE_LOCALNAMES = frozenset(
    {"type", "label", "comment", "seeAlso", "sameAs"},
)

_INTERMEDIATE_TAIL_URI_MARKERS = (
    "calendar_day_",
    "health_state_record_",
    "contact_event_",
    "covid_test_visit_",
    "vaccination_course_",
    "contact_link_",
)


def retrieval_subquestion_indices(
    total_subquestions: int,
    class_sq_indices: set[int] | frozenset[int],
) -> list[int]:
    """1-based sub-question indices that run property/path retrieval (non-class SQs)."""
    return [idx for idx in range(1, total_subquestions + 1) if idx not in class_sq_indices]


def is_terminal_retrieval_hop(
    sq_index: int,
    retrieval_indices: list[int],
) -> bool:
    return bool(retrieval_indices) and sq_index == retrieval_indices[-1]


def is_terminal_value(tail: Any, graph: rdflib.Graph) -> bool:
    """True when tail is a literal or leaf named individual (no whitelisted outgoing props)."""
    if isinstance(tail, Literal):
        return True
    tail_ref = tail if isinstance(tail, URIRef) else URIRef(str(tail))
    from dictionnaire.kgqa_whitelist import is_allowed_property

    whitelisted_out = [
        (p, o) for p, o in graph.predicate_objects(tail_ref) if is_allowed_property(str(p))
    ]
    if not whitelisted_out:
        return True
    if len(whitelisted_out) == 1 and str(whitelisted_out[0][0]) == str(RDF.type):
        return True
    return False


def is_named_individual_value(node: Any, graph: rdflib.Graph) -> bool:
    if isinstance(node, Literal):
        return False
    node_ref = node if isinstance(node, URIRef) else URIRef(str(node))
    return OWL.NamedIndividual in set(graph.objects(node_ref, RDF.type))


def is_event_activity_node(node: Any, graph: rdflib.Graph) -> bool:
    if isinstance(node, Literal):
        return False
    node_ref = node if isinstance(node, URIRef) else URIRef(str(node))
    types = {str(t) for t in graph.objects(node_ref, RDF.type)}
    if types & EVENT_CLASS_URIS:
        return True
    node_str = str(node)
    return any(event_uri in node_str for event_uri in EVENT_CLASS_URIS)


def is_person_instance(node: Any, graph: rdflib.Graph) -> bool:
    if isinstance(node, Literal):
        return False
    node_ref = node if isinstance(node, URIRef) else URIRef(str(node))
    for type_uri in graph.objects(node_ref, RDF.type):
        type_str = str(type_uri)
        if "ContactPerson" in type_str:
            continue
        if type_str.endswith("Person") or "#Person" in type_str or "/Person" in type_str:
            return True
    return False


def _is_intermediate_instance_uri(tail: Any) -> bool:
    tail_str = str(tail).lower()
    return any(marker in tail_str for marker in _INTERMEDIATE_TAIL_URI_MARKERS)


def _extension_tail_priority(tail: Any, graph: rdflib.Graph) -> int:
    """Higher = better answer target (named individual > person > literal > other terminal)."""
    priority = 0
    if is_named_individual_value(tail, graph):
        priority = 5
    elif is_person_instance(tail, graph):
        priority = 4
    elif isinstance(tail, Literal):
        priority = 3
    elif is_terminal_value(tail, graph):
        priority = 2
    if priority > 0 and _is_intermediate_instance_uri(tail):
        return 1
    return priority


def _should_skip_extension_predicate(predicate: URIRef) -> bool:
    pred_str = str(predicate)
    if pred_str in {str(RDF.type), str(RDFS.label), str(RDFS.comment)}:
        return True
    return uri_local_name(pred_str) in _SKIP_EXTENSION_PREDICATE_LOCALNAMES


def discover_answer_outgoing_paths(graph: rdflib.Graph, anchor: Any) -> list[GeneratedPath]:
    """Outgoing hops from anchor whose tails look like answers (not limited to whitelist)."""
    anchor_ref = anchor if isinstance(anchor, URIRef) else URIRef(str(anchor))
    by_property: dict[str, GeneratedPath] = {}
    for predicate, obj in graph.predicate_objects(anchor_ref):
        if _should_skip_extension_predicate(predicate):
            continue
        if _extension_tail_priority(obj, graph) <= 0:
            continue
        prop_key = str(predicate)
        if prop_key in by_property:
            continue
        by_property[prop_key] = GeneratedPath(
            head=anchor_ref,
            property_uri=predicate,
            tail=obj,
            direction="outgoing",
            bi_encoder_score=0.0,
        )
    return sorted(by_property.values(), key=lambda path: (str(path.property_uri), _node_sort_key(path.tail)))


def supplement_terminal_event_hop(
    graph: rdflib.Graph,
    anchor: Any,
    generated: list[GeneratedPath],
    *,
    is_terminal_hop: bool,
) -> list[GeneratedPath]:
    """Add non-whitelisted answer outgoing paths when the terminal hop anchor is an event node."""
    if not is_terminal_hop or not is_event_activity_node(anchor, graph):
        return generated

    extra = discover_answer_outgoing_paths(graph, anchor)
    if not extra:
        return generated

    seen = {(str(path.property_uri), path.direction) for path in generated}
    merged = list(generated)
    added = 0
    for path in extra:
        key = (str(path.property_uri), path.direction)
        if key in seen:
            continue
        merged.append(path)
        seen.add(key)
        added += 1

    if added:
        logger.warning(
            "[ChainHop] Supplemented terminal event hop with %d answer outgoing path(s) at %s",
            added,
            anchor,
        )
    return merged


def _terminal_outgoing_rank_key(
    idx: int,
    generated: list[GeneratedPath],
    ce_scores: list[float],
    bi_scores: list[float],
    graph: rdflib.Graph | None,
) -> tuple[float, float, int, int]:
    tail_priority = _extension_tail_priority(generated[idx].tail, graph) if graph else 0
    return (ce_scores[idx], bi_scores[idx], tail_priority, 1 if generated[idx].direction == "outgoing" else 0)


def select_terminal_hop_path_index(
    generated: list[GeneratedPath],
    ce_scores: list[float],
    bi_scores: list[float],
    *,
    is_terminal_hop: bool,
    graph: rdflib.Graph | None = None,
) -> tuple[int, bool]:
    """Pick best path index; on terminal hop prefer outgoing toward answer-like tails."""
    if not generated:
        return 0, False

    ranked = sorted(
        range(len(ce_scores)),
        key=lambda idx: (ce_scores[idx], bi_scores[idx]),
        reverse=True,
    )
    best_idx = ranked[0]
    if not is_terminal_hop:
        return best_idx, False

    outgoing_indices = [i for i, path in enumerate(generated) if path.direction == "outgoing"]
    if not outgoing_indices:
        return best_idx, False

    if generated[best_idx].direction == "incoming":
        if graph is not None:
            best_outgoing_idx = max(
                outgoing_indices,
                key=lambda idx: (
                    _extension_tail_priority(generated[idx].tail, graph),
                    ce_scores[idx],
                    bi_scores[idx],
                ),
            )
        else:
            best_outgoing_idx = max(
                outgoing_indices,
                key=lambda idx: (ce_scores[idx], bi_scores[idx]),
            )
        if best_outgoing_idx == best_idx:
            return best_idx, False
        incoming_path = generated[best_idx]
        outgoing_path = generated[best_outgoing_idx]
        logger.warning(
            "[ChainHop] Terminal hop direction override: incoming → outgoing "
            "(property=%s tail=%s → property=%s tail=%s)",
            incoming_path.property_uri,
            incoming_path.tail,
            outgoing_path.property_uri,
            outgoing_path.tail,
        )
        return best_outgoing_idx, True

    best_outgoing_idx = max(
        outgoing_indices,
        key=lambda idx: _terminal_outgoing_rank_key(idx, generated, ce_scores, bi_scores, graph),
    )

    if graph is not None:
        answer_outgoing_idx = max(
            outgoing_indices,
            key=lambda idx: (
                _extension_tail_priority(generated[idx].tail, graph),
                ce_scores[idx],
                bi_scores[idx],
            ),
        )
        if answer_outgoing_idx != best_idx:
            current_priority = _extension_tail_priority(generated[best_idx].tail, graph)
            answer_priority = _extension_tail_priority(generated[answer_outgoing_idx].tail, graph)
            if answer_priority > current_priority:
                logger.warning(
                    "[ChainHop] Terminal hop answer-tail override: property=%s tail=%s "
                    "→ property=%s tail=%s",
                    generated[best_idx].property_uri,
                    generated[best_idx].tail,
                    generated[answer_outgoing_idx].property_uri,
                    generated[answer_outgoing_idx].tail,
                )
                return answer_outgoing_idx, True

    return best_idx, False


def _score_extension_paths(
    graph: rdflib.Graph,
    anchor: Any,
    outgoing_candidates: list[dict[str, Any]],
) -> list[tuple[int, str, str, GeneratedPath]]:
    scored_extensions: list[tuple[int, str, str, GeneratedPath]] = []
    for candidate in outgoing_candidates:
        prop_uri = str(candidate["prop_uri"])
        direction = str(candidate.get("direction", "outgoing"))
        paths = generate_paths(
            graph,
            anchor,
            [{"prop_uri": prop_uri, "direction": direction, "score": 1.0}],
        )
        for path in paths:
            priority = _extension_tail_priority(path.tail, graph)
            if priority > 0:
                scored_extensions.append((priority, prop_uri, str(path.tail), path))
    return scored_extensions


def try_extend_chain_last_hop(
    graph: rdflib.Graph,
    retained_chain: list[tuple[Any, URIRef, Any, str]],
    get_candidate_properties: Callable[[Any], list[dict[str, Any]]],
) -> tuple[list[tuple[Any, URIRef, Any, str]], dict[str, str] | None]:
    """Append one outgoing hop when the chain ends on an event/activity intermediate node."""
    if not retained_chain:
        return retained_chain, None

    _head, _prop, tail, _direction = retained_chain[-1]
    if not is_event_activity_node(tail, graph):
        return retained_chain, None

    anchor = tail
    discovered = discover_answer_outgoing_paths(graph, anchor)
    outgoing_candidates: list[dict[str, Any]] = [
        {"prop_uri": str(path.property_uri), "direction": "outgoing"} for path in discovered
    ]
    if not outgoing_candidates:
        outgoing_candidates = [
            row
            for row in get_candidate_properties(anchor)
            if str(row.get("direction", "outgoing")) == "outgoing"
        ]
    if not outgoing_candidates:
        return retained_chain, None

    scored_extensions = _score_extension_paths(graph, anchor, outgoing_candidates)
    if not scored_extensions:
        return retained_chain, None

    scored_extensions.sort(key=lambda row: (-row[0], row[1], row[2]))
    best_path = scored_extensions[0][3]
    logger.warning(
        "[ChainHop] Extended incomplete chain at event node %s via %s → %s",
        tail,
        best_path.property_uri,
        best_path.tail,
    )
    retained_chain.append(
        (best_path.head, best_path.property_uri, best_path.tail, best_path.direction)
    )
    return retained_chain, {
        "property_uri": str(best_path.property_uri),
        "tail": str(best_path.tail),
    }


def validate_chain_direction(retained_chain: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Log warnings when the retained chain likely ends at the wrong node or direction."""
    if not retained_chain:
        return retained_chain

    last_hop = retained_chain[-1]
    direction = str(last_hop.get("direction", ""))
    tail = str(last_hop.get("tail") or last_hop.get("tail_uri") or "")

    if direction == "incoming":
        logger.warning(
            "[ChainValidator] Last hop is INCOMING — chain may end at wrong node: %s",
            last_hop,
        )

    for event_class in EVENT_CLASS_URIS:
        if event_class in tail:
            logger.warning(
                "[ChainValidator] Last hop tail is an event node — chain likely incomplete: %s",
                tail,
            )
            break

    return retained_chain
