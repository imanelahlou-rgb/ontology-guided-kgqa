from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from typing import Dict, List, Set, Tuple

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import DC, DCTERMS, FOAF, OWL, PROV, RDF, RDFS, SKOS


Triple = Tuple[str, str, str]
logger = logging.getLogger(__name__)


class TripleRetriever:
    """Retrieve and deterministically filter 1-hop triples around anchors."""

    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self._owl_meta_types = {
            str(OWL.NamedIndividual),
            str(OWL.Class),
            str(OWL.ObjectProperty),
            str(OWL.DatatypeProperty),
            str(OWL.AnnotationProperty),
            str(OWL.FunctionalProperty),
            str(OWL.InverseFunctionalProperty),
            str(OWL.TransitiveProperty),
            str(OWL.SymmetricProperty),
            str(OWL.AsymmetricProperty),
            str(OWL.ReflexiveProperty),
            str(OWL.IrreflexiveProperty),
            str(OWL.Ontology),
            "owl:NamedIndividual",
            "owl:Class",
            "owl:ObjectProperty",
            "owl:DatatypeProperty",
            "owl:AnnotationProperty",
            "owl:FunctionalProperty",
            "owl:InverseFunctionalProperty",
            "owl:TransitiveProperty",
            "owl:SymmetricProperty",
            "owl:AsymmetricProperty",
            "owl:ReflexiveProperty",
            "owl:IrreflexiveProperty",
            "owl:Ontology",
        }
        self._annotation_predicates = {
            str(RDFS.comment),
            str(RDFS.seeAlso),
            str(SKOS.note),
            str(SKOS.definition),
            str(SKOS.scopeNote),
            str(OWL.versionInfo),
            str(OWL.priorVersion),
            str(OWL.backwardCompatibleWith),
            str(OWL.incompatibleWith),
            str(DCTERMS.description),
            str(DC.description),
            str(DCTERMS.created),
            str(DCTERMS.modified),
            str(DCTERMS.creator),
            str(PROV.wasGeneratedBy),
            str(PROV.wasDerivedFrom),
            str(FOAF.name),
            "rdf:comment",
            "rdfs:comment",
            "rdfs:seeAlso",
            "skos:note",
            "skos:definition",
            "skos:scopeNote",
            "owl:versionInfo",
            "owl:priorVersion",
            "owl:backwardCompatibleWith",
            "owl:incompatibleWith",
            "dcterms:description",
            "dc:description",
            "dcterms:created",
            "dcterms:modified",
            "dcterms:creator",
            "prov:wasGeneratedBy",
            "prov:wasDerivedFrom",
            "schema:description",
            "foaf:name",
        }
        self._keep_predicates = {
            str(RDFS.label),
            str(RDFS.domain),
            str(RDFS.range),
            str(RDFS.subClassOf),
            str(RDFS.subPropertyOf),
            "rdfs:label",
            "rdfs:domain",
            "rdfs:range",
            "rdfs:subClassOf",
            "rdfs:subPropertyOf",
        }

    def retrieve(
        self,
        question: str,
        anchor_entities: List[str],
        schema_candidates: Dict,
    ) -> Dict:
        """
        Full pipeline: 1-hop BFS retrieval, deterministic filtering, stats payload.
        """
        t0 = time.perf_counter()
        logger.info(
            "[triples_retrieval] enter | input_summary=anchors=%d first3=%s schema_keys=%s",
            len(anchor_entities),
            anchor_entities[:3],
            sorted((schema_candidates or {}).keys()),
        )
        candidates = self._one_hop_bfs(anchor_entities)
        filtered = self._filter(candidates, anchor_entities, schema_candidates)
        stats = {
            "triples_before_filter": len(candidates),
            "triples_after_filter": len(filtered),
            "triples_removed": len(candidates) - len(filtered),
        }
        result = {
            "question": question,
            "anchor_entities": anchor_entities,
            "filtered_triples": filtered,
            "retrieval_stats": stats,
        }

        self._log_retrieval_record(
            question=question,
            anchor_entities=anchor_entities,
            triples_before_filter=candidates,
            triples_after_filter=filtered,
            stats=stats,
        )

        logger.info(
            "[triples_retrieval] exit  | output_summary=before=%d after=%d elapsed=%dms",
            len(candidates),
            len(filtered),
            int((time.perf_counter() - t0) * 1000),
        )
        return result

    def _one_hop_bfs(self, anchor_entities: List[str]) -> List[Triple]:
        candidate_triples: Set[Triple] = set()

        for anchor in anchor_entities:
            anchor_node = URIRef(anchor)

            for s, p, o in self.graph.triples((anchor_node, None, None)):
                candidate_triples.add((str(s), str(p), str(o)))

            for s, p, o in self.graph.triples((None, None, anchor_node)):
                candidate_triples.add((str(s), str(p), str(o)))

        return list(candidate_triples)

    def _filter(
        self,
        triples: List[Triple],
        anchor_entities: List[str],
        schema_candidates: Dict,
    ) -> List[Triple]:
        schema_props = set(schema_candidates.get("properties", []))
        schema_classes = set(schema_candidates.get("classes", []))
        anchors = set(anchor_entities)
        question_context = anchors | schema_props | schema_classes

        seen: Set[Triple] = set()
        filtered: List[Triple] = []

        for s, p, o in triples:
            triple_key = (s, p, o)
            if triple_key in seen:
                continue
            seen.add(triple_key)

            if p in self._keep_predicates:
                filtered.append(triple_key)
                continue

            if p in schema_props:
                filtered.append(triple_key)
                continue

            if p in (str(RDF.type), "rdf:type"):
                if o not in self._owl_meta_types:
                    filtered.append(triple_key)
                continue

            if p in self._annotation_predicates:
                if not (p in {str(FOAF.name), "foaf:name"} and o.strip()):
                    continue
                # foaf:name is only removed when redundant with rdfs:label.
                if self._is_foaf_name_redundant(s, o):
                    continue

            if self._is_literal_text(o) and len(o) > 300:
                continue

            if p.startswith("owl:") or p.startswith("http://www.w3.org/2002/07/owl#"):
                continue

            if s.startswith("_:") or o.startswith("_:"):
                continue

            if not ({s, p, o} & question_context):
                continue

            if self._is_vague_literal(o):
                continue

            filtered.append(triple_key)

        return filtered

    def _is_foaf_name_redundant(self, subject: str, foaf_name: str) -> bool:
        subject_ref = URIRef(subject)
        for _, _, label_obj in self.graph.triples((subject_ref, RDFS.label, None)):
            if isinstance(label_obj, Literal) and str(label_obj).strip() == foaf_name.strip():
                return True
        return False

    def _log_retrieval_record(
        self,
        question: str,
        anchor_entities: List[str],
        triples_before_filter: List[Triple],
        triples_after_filter: List[Triple],
        stats: Dict[str, int],
    ) -> None:
        logs_dir = Path("logs")
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / "triple_retriever_logs.jsonl"

        record = {
            "question": question,
            "anchor_entities": anchor_entities,
            "triples_before_filter": [list(triple) for triple in triples_before_filter],
            "triples_after_filter": [list(triple) for triple in triples_after_filter],
            "retrieval_stats": {
                "before": stats["triples_before_filter"],
                "after": stats["triples_after_filter"],
                "removed": stats["triples_removed"],
            },
        }

        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _is_literal_text(obj: str) -> bool:
        return not obj.startswith("http://") and not obj.startswith("https://")

    @staticmethod
    def _is_vague_literal(obj: str) -> bool:
        if not TripleRetriever._is_literal_text(obj):
            return False

        normalized = obj.strip().lower()
        return normalized in {"", "value", "unknown", "n/a", "none"}

