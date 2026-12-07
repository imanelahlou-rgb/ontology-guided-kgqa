"""Template-based path verbalization for multi-hop retrieval."""

from __future__ import annotations

import re
from typing import Any

import rdflib
from rdflib.namespace import RDF, RDFS
from rdflib.term import URIRef

# Maximum characters kept from rdfs:comment appended to property label.
_COMMENT_MAX_LEN = 80

# rdf:type values that are too generic to use as bracketed display text.
_GENERIC_TYPES = frozenset({"Class", "NamedIndividual", "Thing"})


def _split_local_name(local: str) -> str:
    """Split CamelCase / underscore local name into readable lowercase words."""
    local = local.replace("_", " ")
    return re.sub(r"(?<!^)(?=[A-Z])", " ", local).lower().strip()


def _type_local_name(rdf_type: rdflib.term.Node) -> str:
    return str(rdf_type).split("#")[-1].split("/")[-1]


def _get_label(node: URIRef, graph: rdflib.Graph) -> str | None:
    for label in graph.objects(node, RDFS.label):
        text = str(label).strip()
        if text:
            return text
    return None


def _get_comment(node: URIRef, graph: rdflib.Graph) -> str | None:
    for comment in graph.objects(node, RDFS.comment):
        text = str(comment).strip()
        if text:
            return text
    return None


def verbalize_property(prop_uri: URIRef, graph: rdflib.Graph) -> str:
    """Return property verbalization: label (comment[:80]) or camel-case fallback."""
    label = _get_label(prop_uri, graph)
    local = str(prop_uri).split("#")[-1].split("/")[-1]
    base = label if label else _split_local_name(local)
    comment = _get_comment(prop_uri, graph)
    if comment:
        return f"{base} ({comment[:_COMMENT_MAX_LEN]})"
    return base


def get_node_text(node: Any, graph: rdflib.Graph) -> str:
    """Return node text for URI/literal.

    Resolution order:
    1. Literal → str value directly.
    2. URI with rdfs:label → use label.
    3. URI without label → resolve rdf:type(s): type rdfs:label as [type_label],
       else type local name as [type_local]; if no types, cleaned local name.
    """
    if isinstance(node, rdflib.Literal):
        return str(node)
    if isinstance(node, rdflib.URIRef):
        label = _get_label(node, graph)
        if label:
            return label
        local = str(node).split("#")[-1].split("/")[-1]
        for rdf_type in graph.objects(node, RDF.type):
            type_label = _get_label(rdf_type, graph)
            if type_label:
                return f"[{type_label}]"
            type_local = _type_local_name(rdf_type)
            if type_local not in _GENERIC_TYPES:
                return f"[{_split_local_name(type_local)}]"
        return _split_local_name(local)
    return str(node)


def verbalize_triple(
    head: Any,
    prop_uri: URIRef,
    tail: Any,
    direction: str,
    graph: rdflib.Graph,
) -> str:
    """Verbalize one triple with outgoing/incoming order templates."""
    head_text = get_node_text(head, graph)
    tail_text = get_node_text(tail, graph)
    prop_text = verbalize_property(prop_uri, graph)
    if direction == "outgoing":
        return f"{head_text} — {prop_text} → {tail_text}"
    return f"{tail_text} — {prop_text} → {head_text}"


def verbalize_chain(
    retained_chain: list[tuple[Any, URIRef, Any, str]],
    candidate_triple: tuple[Any, URIRef, Any, str],
    graph: rdflib.Graph,
) -> str:
    """Verbalize retained chain plus current candidate using ' | ' separator."""
    parts = [verbalize_triple(*triple, graph) for triple in retained_chain]
    parts.append(verbalize_triple(*candidate_triple, graph))
    return " | ".join(parts)
