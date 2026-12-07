"""Canonical bundle writer plus TTL consistency validation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from rdflib import RDF, RDFS, Graph

from kgqa_decomposer.schema_bundles.bundle import CANONICAL_BUNDLES, CORE_BUNDLE
from kgqa_decomposer.schema_bundles.registry import BundleRegistry

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredicateTriple:
    domain: str
    predicate: str
    range: str


class BundleBuilder:
    """Writes canonical bundles and validates TTL consistency."""

    def __init__(self, ttl_path: str | Path, bundles_path: str | Path):
        self.ttl_path = Path(ttl_path)
        self.registry = BundleRegistry(bundles_path)

    def build(self) -> list:
        bundles = self.registry.save_canonical()
        self.validate_against_ttl()
        return bundles

    def validate_against_ttl(self) -> tuple[set[str], set[str]]:
        graph = Graph()
        graph.parse(self.ttl_path, format="ttl")
        canonical_predicates = self._canonical_predicates()
        ttl_predicates = self._extract_ttl_predicates(graph)

        missing_in_ttl = canonical_predicates - ttl_predicates
        uncovered_in_bundles = ttl_predicates - canonical_predicates

        for predicate in sorted(missing_in_ttl):
            LOGGER.warning("Canonical predicate not found in TTL usage/schema: %s", predicate)
        for predicate in sorted(uncovered_in_bundles):
            LOGGER.warning("TTL predicate not covered by canonical bundles: %s", predicate)

        return missing_in_ttl, uncovered_in_bundles

    @staticmethod
    def _canonical_predicates() -> set[str]:
        all_bundles = list(CANONICAL_BUNDLES) + [CORE_BUNDLE]
        return {prop.predicate for bundle in all_bundles for prop in bundle.properties}

    @staticmethod
    def _extract_ttl_predicates(graph: Graph) -> set[str]:
        predicates: set[str] = set()

        for predicate in graph.predicates():
            predicates.add(BundleBuilder._to_prefixed_or_uri(graph, predicate))

        query = """
        SELECT DISTINCT ?d ?p ?r WHERE {
          ?s ?p ?o .
          ?s a ?d .
          OPTIONAL { ?o a ?r }
        }
        """
        for row in graph.query(query):
            predicates.add(BundleBuilder._to_prefixed_or_uri(graph, row.p))
            _ = row.d
            _ = row.r

        for predicate in graph.subjects(RDF.type, RDF.Property):
            predicates.add(BundleBuilder._to_prefixed_or_uri(graph, predicate))
        for predicate in graph.subjects(RDFS.domain, None):
            predicates.add(BundleBuilder._to_prefixed_or_uri(graph, predicate))
        for predicate in graph.subjects(RDFS.range, None):
            predicates.add(BundleBuilder._to_prefixed_or_uri(graph, predicate))

        return predicates

    @staticmethod
    def _to_prefixed_or_uri(graph: Graph, term) -> str:
        try:
            return graph.namespace_manager.normalizeUri(term)
        except Exception:
            return str(term)

