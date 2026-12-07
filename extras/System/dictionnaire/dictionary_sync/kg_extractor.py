from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from kg_config import KG_PATH, ensure_kg_file_exists
from dictionnaire.label_cleaning import clean_entity_label
from .fingerprint import compute_entry_fingerprint
from .models import BaseDictionaryEntry
from .validators import dedupe_text_list, normalize_text

logger = logging.getLogger(__name__)


def derive_label_from_uri(uri: str) -> str:
    uri = uri.strip()
    local = uri.rsplit("#", 1)[-1] if "#" in uri else uri.rsplit("/", 1)[-1]
    if not local:
        return uri
    words = re.sub(r"[_\-]+", " ", local)
    words = re.sub(r"(?<!^)(?=[A-Z])", " ", words)
    return normalize_text(words)


def _literal_values(graph: Graph, subject: URIRef, predicate: URIRef) -> List[str]:
    values = [normalize_text(str(o)) for o in graph.objects(subject, predicate)]
    return [v for v in values if v]


def _uri_values(graph: Graph, subject: URIRef, predicate: URIRef) -> List[str]:
    values = [str(o) for o in graph.objects(subject, predicate) if isinstance(o, URIRef)]
    return sorted(set(values))


def _detect_uri_type(graph: Graph, uri: URIRef, rdf_types: List[str], domain: List[str], range_: List[str]) -> str:
    if str(RDF.Property) in rdf_types or domain or range_:
        return "property"
    if str(OWL.Class) in rdf_types or str(RDFS.Class) in rdf_types:
        return "class"
    if (uri, RDFS.subClassOf, None) in graph or (None, RDFS.subClassOf, uri) in graph:
        return "class"
    return "individual"


def _collect_relevant_uris(graph: Graph) -> List[URIRef]:
    uris = set()
    for s in graph.subjects():
        if isinstance(s, URIRef):
            uris.add(s)
    for o in graph.objects():
        if isinstance(o, URIRef):
            uris.add(o)
    return sorted(uris, key=lambda u: str(u))


def extract_base_dictionary(kg_path: str | None = None) -> Dict[str, BaseDictionaryEntry]:
    entries, _ = extract_base_dictionary_with_errors(kg_path)
    return entries


def extract_base_dictionary_with_errors(
    kg_path: str | None = None,
) -> Tuple[Dict[str, BaseDictionaryEntry], List[Dict[str, str]]]:
    enforced_kg_path = str(ensure_kg_file_exists())
    if kg_path and str(Path(kg_path).expanduser().resolve()) != str(KG_PATH):
        logger.warning(
            "Ignoring kg_path=%s; using centralized KG_PATH=%s",
            kg_path,
            enforced_kg_path,
        )
    logger.info("Loading KG from %s", enforced_kg_path)
    graph = Graph()
    graph.parse(enforced_kg_path)
    logger.info("KG loaded: %d triples", len(graph))

    now = datetime.now(timezone.utc).isoformat()
    entries: Dict[str, BaseDictionaryEntry] = {}
    errors: List[Dict[str, str]] = []

    for uri in _collect_relevant_uris(graph):
        uri_str = str(uri)
        if uri_str.startswith("http://www.w3.org/") or uri_str.startswith("https://www.w3.org/"):
            continue
        try:
            labels = _literal_values(graph, uri, RDFS.label)
            comments = _literal_values(graph, uri, RDFS.comment)
            rdf_types = _uri_values(graph, uri, RDF.type)
            domain = _uri_values(graph, uri, RDFS.domain)
            range_ = _uri_values(graph, uri, RDFS.range)
            parent_classes = _uri_values(graph, uri, RDFS.subClassOf)
            child_classes = [
                str(s)
                for s in graph.subjects(RDFS.subClassOf, uri)
                if isinstance(s, URIRef)
            ]
            canonical_labels = [clean_entity_label(v) for v in labels]
            canonical_labels = [v for v in canonical_labels if v]
            aliases_from_kg = canonical_labels[1:] if len(canonical_labels) > 1 else []
            label = canonical_labels[0] if canonical_labels else derive_label_from_uri(uri_str)
            description_from_kg = comments[0] if comments else ""
            uri_type = _detect_uri_type(graph, uri, rdf_types, domain, range_)

            entry = BaseDictionaryEntry(
                uri=uri_str,
                label=label,
                description_from_kg=description_from_kg,
                uri_type=uri_type,
                rdf_types=rdf_types,
                domain=domain,
                range=range_,
                parent_classes=parent_classes,
                child_classes=sorted(set(child_classes)),
                aliases_from_kg=dedupe_text_list(aliases_from_kg),
                last_synced_at=now,
                status="active",
            )
            entry.source_fingerprint = compute_entry_fingerprint(entry.to_dict())
            entries[entry.uri] = entry
        except Exception as exc:  # pragma: no cover
            errors.append({"uri": uri_str, "error": str(exc)})
            logger.exception("Failed to extract URI %s: %s", uri_str, exc)

    logger.info("Extraction complete: %d entries, %d skipped", len(entries), len(errors))
    return entries, errors
