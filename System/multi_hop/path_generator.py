"""Candidate path generation from top-ranked properties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import rdflib
from rdflib.term import URIRef


@dataclass(slots=True)
class GeneratedPath:
    head: Any
    property_uri: URIRef
    tail: Any
    direction: str
    bi_encoder_score: float


def _node_sort_key(node: Any) -> str:
    return str(node)


def generate_paths(graph: rdflib.Graph, current_anchor: Any, top_properties: list[dict[str, Any]]) -> list[GeneratedPath]:
    """Instantiate exactly one deterministic path per ranked property.

    Args:
        graph: RDF graph.
        current_anchor: Current anchor node.
        top_properties: Ranked properties with keys ``prop_uri``, ``direction``, ``score``.

    Returns:
        A list of generated paths with one tail selected per property.
    """
    paths: list[GeneratedPath] = []
    anchor_ref = rdflib.URIRef(str(current_anchor)) if not isinstance(current_anchor, rdflib.Literal) else current_anchor
    for row in top_properties:
        prop_uri = rdflib.URIRef(str(row["prop_uri"]))
        direction = str(row["direction"])
        score = float(row["score"])
        if direction == "outgoing":
            tails = [obj for _, _, obj in graph.triples((anchor_ref, prop_uri, None))]
            if not tails:
                continue
            tail = sorted(tails, key=_node_sort_key)[0]
            paths.append(GeneratedPath(head=anchor_ref, property_uri=prop_uri, tail=tail, direction=direction, bi_encoder_score=score))
            continue
        tails = [subject for subject, _, _ in graph.triples((None, prop_uri, anchor_ref))]
        if not tails:
            continue
        tail = sorted(tails, key=_node_sort_key)[0]
        paths.append(GeneratedPath(head=anchor_ref, property_uri=prop_uri, tail=tail, direction=direction, bi_encoder_score=score))
    return paths
