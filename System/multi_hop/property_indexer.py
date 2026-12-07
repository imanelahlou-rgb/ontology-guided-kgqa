"""Property indexing for bi-encoder retrieval."""

from __future__ import annotations

import re

import rdflib
from rdflib.namespace import RDFS, SKOS
from rdflib.term import URIRef


def _camel_to_text(uri: URIRef) -> str:
    local = str(uri).split("#")[-1].split("/")[-1]
    return re.sub(r"(?<!^)(?=[A-Z])", " ", local).lower()


def _label_or_fallback(node: rdflib.term.Node, graph: rdflib.Graph) -> str:
    if isinstance(node, rdflib.URIRef):
        for label in graph.objects(node, RDFS.label):
            text = str(label).strip()
            if text:
                return text
        return _camel_to_text(node)
    return str(node)


def build_property_index_text(prop_uri: URIRef, graph: rdflib.Graph) -> str:
    """Build property indexing text in the exact §7.1 field order.

    Args:
        prop_uri: Property URI to index.
        graph: RDF graph containing labels/comments/domain/range/altLabels.

    Returns:
        Concatenated index text with ``". "`` separators and missing fields skipped.

    Raises:
        None.

    I/O side effects:
        None.
    """
    parts: list[str] = []

    label = _label_or_fallback(prop_uri, graph)
    if label:
        parts.append(label)

    for comment in graph.objects(prop_uri, RDFS.comment):
        text = str(comment).strip()
        if text:
            parts.append(text)
            break

    for domain in graph.objects(prop_uri, RDFS.domain):
        text = _label_or_fallback(domain, graph).strip()
        if text:
            parts.append(f"applies to: {text}")
            break

    for range_value in graph.objects(prop_uri, RDFS.range):
        text = _label_or_fallback(range_value, graph).strip()
        if text:
            parts.append(f"value type: {text}")
            break

    alt_labels = [str(v).strip() for v in graph.objects(prop_uri, SKOS.altLabel) if str(v).strip()]
    if alt_labels:
        parts.append(f"also known as: {', '.join(alt_labels)}")

    return ". ".join(parts)
