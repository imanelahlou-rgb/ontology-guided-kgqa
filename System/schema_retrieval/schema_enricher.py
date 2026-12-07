from __future__ import annotations

from typing import Any

import rdflib
from rdflib.namespace import OWL, RDF, RDFS
from rdflib.term import URIRef


class SchemaEnricher:
    """Enrich retrieved schema candidates with 1-hop ontology structure."""

    def __init__(self, graph: rdflib.Graph) -> None:
        self.graph = graph

    def _get_label(self, uri: URIRef) -> str:
        """Resolve URI label from rdfs:label with a local-name fallback."""
        try:
            for label in self.graph.objects(uri, RDFS.label):
                label_text = str(label).strip()
                if label_text:
                    return label_text
        except Exception:
            pass
        raw_uri = str(uri)
        if "#" in raw_uri:
            return raw_uri.rsplit("#", maxsplit=1)[-1]
        if "/" in raw_uri:
            return raw_uri.rstrip("/").rsplit("/", maxsplit=1)[-1]
        return raw_uri

    def _collect_uri_label_pairs(self, subject: URIRef, predicate: URIRef) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        seen: set[str] = set()
        try:
            objects = list(self.graph.objects(subject, predicate))
        except Exception:
            return out
        for node in objects:
            if not isinstance(node, URIRef):
                continue
            uri_text = str(node)
            if not uri_text or uri_text in seen:
                continue
            seen.add(uri_text)
            out.append({"uri": uri_text, "label": self._get_label(node)})
        return out

    def _enrich_property(self, uri: URIRef) -> dict[str, list[dict[str, str]]]:
        return {
            "domain": self._collect_uri_label_pairs(uri, RDFS.domain),
            "range": self._collect_uri_label_pairs(uri, RDFS.range),
            "inverse_of": self._collect_uri_label_pairs(uri, OWL.inverseOf),
            "sub_property_of": self._collect_uri_label_pairs(uri, RDFS.subPropertyOf),
        }

    def _enrich_class(self, uri: URIRef) -> dict[str, list[dict[str, str]]]:
        subclass_of = self._collect_uri_label_pairs(uri, RDFS.subClassOf)
        superclass_of: list[dict[str, str]] = []
        seen: set[str] = set()
        try:
            subjects = list(self.graph.subjects(RDFS.subClassOf, uri))
        except Exception:
            subjects = []
        for node in subjects:
            if not isinstance(node, URIRef):
                continue
            if (node, RDF.type, OWL.Class) not in self.graph and (node, RDFS.subClassOf, None) not in self.graph:
                continue
            node_uri = str(node)
            if not node_uri or node_uri in seen:
                continue
            seen.add(node_uri)
            superclass_of.append({"uri": node_uri, "label": self._get_label(node)})
        return {
            "subclass_of": subclass_of,
            "superclass_of": superclass_of,
        }

    def enrich(self, schema_retriever_output: dict[str, Any]) -> dict[str, Any]:
        """Attach structural enrichment to each schema candidate."""
        output = dict(schema_retriever_output or {})
        candidates = output.get("schema_candidates")
        if not isinstance(candidates, list):
            output["schema_candidates"] = []
            return output

        enriched_candidates: list[dict[str, Any]] = []
        for candidate in candidates:
            candidate_copy = dict(candidate) if isinstance(candidate, dict) else {}
            uri_text = str(candidate_copy.get("uri", "")).strip()
            item_type = str(candidate_copy.get("item_type", "")).strip().lower()

            if not uri_text:
                if item_type == "property":
                    enrichment = {
                        "domain": [],
                        "range": [],
                        "inverse_of": [],
                        "sub_property_of": [],
                    }
                else:
                    enrichment = {
                        "subclass_of": [],
                        "superclass_of": [],
                    }
                candidate_copy["enrichment"] = enrichment
                enriched_candidates.append(candidate_copy)
                continue

            uri_ref = URIRef(uri_text)
            if item_type == "property":
                candidate_copy["enrichment"] = self._enrich_property(uri_ref)
            elif item_type == "class":
                candidate_copy["enrichment"] = self._enrich_class(uri_ref)
            else:
                candidate_copy["enrichment"] = {}
            enriched_candidates.append(candidate_copy)

        output["schema_candidates"] = enriched_candidates
        return output
