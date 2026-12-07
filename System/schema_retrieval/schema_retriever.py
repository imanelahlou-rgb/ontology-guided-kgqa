from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import rdflib
from rdflib.namespace import OWL, RDF, RDFS
from rdflib.term import URIRef
from sentence_transformers import CrossEncoder

# Import whitelist helpers
_WHITELIST_DIR = Path(__file__).resolve().parents[2] / "NL and SPARQL template"
if str(_WHITELIST_DIR) not in sys.path:
    sys.path.insert(0, str(_WHITELIST_DIR))
from kgqa_whitelist import is_allowed_class, is_allowed_property

logger = logging.getLogger(__name__)

_SYSTEM_ROOT = Path(__file__).resolve().parent.parent
_LEGACY_CHROMA_DIR_STR = str(_SYSTEM_ROOT / "chroma_kgqa_persistent_fresh")

try:
    from dictionnaire.chroma_config import resolve_collection_name as _resolve_collection_name
    from dictionnaire.chroma_config import resolve_persist_directory as _resolve_persist_directory
    from dictionnaire.embedding_config import (
        EMBEDDING_MODEL_NAME,
        load_embedding_model,
        verify_collection_model,
    )

    _CHROMA_CONFIG_AVAILABLE = True
except ImportError as exc:
    _resolve_persist_directory = None  # type: ignore[assignment,misc]
    _resolve_collection_name = None  # type: ignore[assignment,misc]
    EMBEDDING_MODEL_NAME = ""  # type: ignore[misc,assignment]
    load_embedding_model = None  # type: ignore[assignment,misc]
    verify_collection_model = None  # type: ignore[assignment,misc]
    _CHROMA_CONFIG_AVAILABLE = False
    logger.warning(
        "dictionnaire.chroma_config could not be imported (%s); SchemaRetriever falls back to "
        "legacy persist path %s and env/default collection name.",
        exc,
        _LEGACY_CHROMA_DIR_STR,
    )


@dataclass
class SchemaCandidate:
    uri: str
    label: str
    item_type: str
    enrichment: dict[str, Any]
    comment: str = ""


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_distance_to_score(distance: float | None) -> float:
    """
    Convert a Chroma distance value to a bounded similarity score in [0, 1].
    Lower distances are better.
    """
    if distance is None:
        return 0.0
    d = max(0.0, float(distance))
    score = 1.0 / (1.0 + d)
    return max(0.0, min(1.0, score))


def _is_whitelisted(uri: str, item_type: str) -> bool:
    """Return True only if the URI is in the whitelist for its declared type."""
    if item_type == "class":
        return is_allowed_class(uri)
    if item_type == "property":
        return is_allowed_property(uri)
    return False


class SchemaRetriever:
    """Hybrid schema retriever combining anchor-structural and semantic search."""

    def __init__(
        self,
        graph: rdflib.Graph,
        chroma_dir: str | Path | None = None,
        collection_name: str | None = None,
        bi_encoder_model: str | None = None,
        cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.graph = graph
        if _CHROMA_CONFIG_AVAILABLE and _resolve_persist_directory is not None and _resolve_collection_name is not None:
            self.chroma_dir = _resolve_persist_directory(chroma_dir)
            self.collection_name = _resolve_collection_name(collection_name)
        else:
            if chroma_dir is not None and str(chroma_dir).strip():
                p = Path(chroma_dir).expanduser()
                self.chroma_dir = p.resolve() if p.is_absolute() else (_SYSTEM_ROOT / p).resolve()
            else:
                self.chroma_dir = Path(_LEGACY_CHROMA_DIR_STR).resolve()
            raw_coll = (collection_name or "").strip()
            self.collection_name = raw_coll or (os.environ.get("CHROMA_COLLECTION_NAME") or "kgqa_entities").strip()

        if bi_encoder_model is not None and bi_encoder_model != EMBEDDING_MODEL_NAME:
            raise RuntimeError(
                f"bi_encoder_model must be {EMBEDDING_MODEL_NAME!r}, got {bi_encoder_model!r}"
            )
        if load_embedding_model is None:
            raise RuntimeError(
                "dictionnaire.embedding_config is unavailable; cannot load the canonical embedding model."
            )
        self.bi_encoder = load_embedding_model()
        self.cross_encoder = CrossEncoder(cross_encoder_model)
        self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.chroma_client.get_collection(name=self.collection_name)
        verify_collection_model(self.collection)

        # Detect which metadata field name Chroma uses for item type (once at init)
        self._chroma_type_field = self._detect_chroma_type_field()

    def _rdfs_comment_for_uri(self, uri_text: str) -> str:
        """Return the first rdfs:comment literal for the URI, or empty string."""
        if not uri_text:
            return ""
        try:
            node = URIRef(uri_text)
            for obj in self.graph.objects(node, RDFS.comment):
                text = _safe_text(obj)
                if text:
                    return text
        except Exception:
            pass
        return ""

    def _detect_chroma_type_field(self) -> str:
        """
        Probe the collection to find whether the type field is called
        'type' or 'item_type'. Falls back to 'type' if undetectable.
        """
        try:
            sample = self.collection.get(limit=5, include=["metadatas"])
            for meta in (sample.get("metadatas") or []):
                if meta:
                    if "item_type" in meta:
                        return "item_type"
                    if "type" in meta:
                        return "type"
        except Exception:
            pass
        return "type"

    def _uri_label(self, uri: URIRef) -> str:
        try:
            for label in self.graph.objects(uri, RDFS.label):
                label_text = _safe_text(label)
                if label_text:
                    return label_text
        except Exception:
            pass
        raw = str(uri)
        if "#" in raw:
            return raw.rsplit("#", maxsplit=1)[-1]
        if "/" in raw:
            return raw.rstrip("/").rsplit("/", maxsplit=1)[-1]
        return raw

    def _item_type_from_graph(self, uri: URIRef) -> str:
        try:
            if (uri, RDF.type, RDF.Property) in self.graph:
                return "property"
            if (uri, RDF.type, OWL.ObjectProperty) in self.graph:
                return "property"
            if (uri, RDF.type, OWL.DatatypeProperty) in self.graph:
                return "property"
            if (uri, RDFS.domain, None) in self.graph or (uri, RDFS.range, None) in self.graph:
                return "property"
            if (uri, RDFS.subClassOf, None) in self.graph or (None, RDFS.subClassOf, uri) in self.graph:
                return "class"
            if (uri, RDF.type, RDFS.Class) in self.graph:
                return "class"
            if (uri, RDF.type, OWL.Class) in self.graph:
                return "class"
        except Exception:
            pass
        return "class"

    def _build_graph_retrieval_text(self, uri: URIRef, item_type: str) -> str:
        label = self._uri_label(uri)
        return f"label: {label} | item_type: {item_type}"

    def _anchor_structural_retrieval(
        self, anchor_entity: dict[str, Any] | None
    ) -> dict[str, dict[str, Any]]:
        """
        Retrieve 1-hop schema items from RDF around the anchor entity.

        For CLASS anchors:
          - properties whose domain or range == anchor URI
          - classes linked by subClassOf (in/out)
          - rdf:type declarations of the anchor URI

        For INSTANCE anchors (operational_type == INSTANCE):
          - all predicates used on the instance in the graph (outgoing properties)
          - rdf:type classes of the instance

        All results are filtered through the whitelist.
        """
        out: dict[str, dict[str, Any]] = {}
        if not anchor_entity:
            return out

        anchor_uri_text = _safe_text(anchor_entity.get("uri"))
        if not anchor_uri_text:
            return out

        anchor_uri = URIRef(anchor_uri_text)
        is_instance = (
            _safe_text(anchor_entity.get("operational_type")).upper() == "INSTANCE"
            or _safe_text(anchor_entity.get("functional_type")).lower() == "instance"
        )

        def _upsert(uri_ref: URIRef, item_type: str) -> None:
            uri_text = str(uri_ref)
            if not uri_text:
                return
            # --- WHITELIST CONSTRAINT ---
            if not _is_whitelisted(uri_text, item_type):
                return
            if uri_text not in out:
                out[uri_text] = {
                    "uri": uri_text,
                    "label": self._uri_label(uri_ref),
                    "item_type": item_type,
                    "retrieval_text": self._build_graph_retrieval_text(uri_ref, item_type),
                    "source": "anchor",
                    "anchor_score": 1.0,
                    "bi_encoder_score": None,
                    "fusion_score": 1.0,
                }

        try:
            if is_instance:
                # For instances: collect outgoing predicates + rdf:type classes
                for pred, obj in self.graph.predicate_objects(anchor_uri):
                    if isinstance(pred, URIRef):
                        pred_type = self._item_type_from_graph(pred)
                        _upsert(pred, pred_type)
                    if pred == RDF.type and isinstance(obj, URIRef):
                        _upsert(obj, "class")
            else:
                # For classes: domain/range, subClassOf hierarchy, rdf:type
                for prop in self.graph.subjects(RDFS.domain, anchor_uri):
                    if isinstance(prop, URIRef):
                        _upsert(prop, "property")
                for prop in self.graph.subjects(RDFS.range, anchor_uri):
                    if isinstance(prop, URIRef):
                        _upsert(prop, "property")
                for cls in self.graph.objects(anchor_uri, RDFS.subClassOf):
                    if isinstance(cls, URIRef):
                        _upsert(cls, "class")
                for cls in self.graph.subjects(RDFS.subClassOf, anchor_uri):
                    if isinstance(cls, URIRef):
                        _upsert(cls, "class")
                for cls in self.graph.objects(anchor_uri, RDF.type):
                    if isinstance(cls, URIRef):
                        _upsert(cls, "class")
        except Exception:
            return out

        return out

    def _semantic_retrieval(
        self, question: str, top_k_dense: int
    ) -> dict[str, dict[str, Any]]:
        """
        Retrieve class/property candidates from the persisted Chroma collection.

        FIX: uses the detected field name (type vs item_type) for the where filter.
        All results are filtered through the whitelist.
        """
        query_embedding = (
            self.bi_encoder.encode([question], convert_to_numpy=True).tolist()[0]
        )

        # Build the where filter using the correct field name
        where_filter = {self._chroma_type_field: {"$in": ["class", "property"]}}

        query_result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k_dense,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
        metadatas = (query_result.get("metadatas") or [[]])[0]
        documents = (query_result.get("documents") or [[]])[0]
        distances = (query_result.get("distances") or [[]])[0]

        out: dict[str, dict[str, Any]] = {}
        for idx, metadata in enumerate(metadatas):
            row = metadata or {}
            uri = _safe_text(row.get("uri"))

            # Resolve item_type from either field name
            item_type = _safe_text(
                row.get("item_type") or row.get("type")
            ).lower()

            if not uri or item_type not in {"class", "property"}:
                continue

            # --- WHITELIST CONSTRAINT ---
            if not _is_whitelisted(uri, item_type):
                continue

            label = _safe_text(row.get("label"))
            if not label:
                label = self._uri_label(URIRef(uri))
            retrieval_text = _safe_text(
                documents[idx] if idx < len(documents) else ""
            )
            if not retrieval_text:
                retrieval_text = self._build_graph_retrieval_text(URIRef(uri), item_type)
            distance = _safe_float(
                distances[idx] if idx < len(distances) else None
            )
            bi_score = _normalize_distance_to_score(distance)

            out[uri] = {
                "uri": uri,
                "label": label,
                "item_type": item_type,
                "retrieval_text": retrieval_text,
                "source": "semantic",
                "anchor_score": None,
                "bi_encoder_score": bi_score,
                "fusion_score": bi_score,
            }
        return out

    def _inject_resolved_entities(
        self,
        resolved_entities: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """
        Inject entities already resolved by EL directly as schema candidates.

        Only classes and properties that pass the whitelist are included.
        These get a high anchor_score (2.0) to ensure they rank at the top.
        """
        out: dict[str, dict[str, Any]] = {}
        for entity in resolved_entities:
            uri = _safe_text(entity.get("uri"))
            if not uri:
                continue
            op_type = _safe_text(entity.get("operational_type")).upper()
            if op_type == "CLASS":
                item_type = "class"
            elif op_type == "PROPERTY":
                item_type = "property"
            else:
                # Try to infer from type_functional
                tf = _safe_text(entity.get("type_functional")).lower()
                if tf == "property":
                    item_type = "property"
                elif tf == "class":
                    item_type = "class"
                else:
                    continue

            # --- WHITELIST CONSTRAINT ---
            if not _is_whitelisted(uri, item_type):
                continue

            uri_ref = URIRef(uri)
            label = self._uri_label(uri_ref)
            out[uri] = {
                "uri": uri,
                "label": label,
                "item_type": item_type,
                "retrieval_text": self._build_graph_retrieval_text(uri_ref, item_type),
                "source": "resolved_entity",
                "anchor_score": 2.0,   # high priority — already validated by EL
                "bi_encoder_score": None,
                "fusion_score": 2.0,
            }
        return out

    @staticmethod
    def _fuse_candidates(
        anchor_candidates: dict[str, dict[str, Any]],
        semantic_candidates: dict[str, dict[str, Any]],
        entity_candidates: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Union by URI with score merging.

        Priority:
          resolved_entity > anchor > semantic
        When a URI appears in multiple sources the fusion_score accumulates.
        """
        merged: dict[str, dict[str, Any]] = {}

        # 1. Start with resolved entities (highest priority)
        for uri, candidate in entity_candidates.items():
            merged[uri] = dict(candidate)

        # 2. Anchor candidates
        for uri, candidate in anchor_candidates.items():
            if uri not in merged:
                merged[uri] = dict(candidate)
            else:
                # Already present from resolved_entities — accumulate score
                merged[uri]["anchor_score"] = (
                    _safe_float(merged[uri].get("anchor_score")) or 0.0
                ) + (_safe_float(candidate.get("anchor_score")) or 0.0)
                merged[uri]["fusion_score"] = (
                    _safe_float(merged[uri].get("fusion_score")) or 0.0
                ) + (_safe_float(candidate.get("anchor_score")) or 0.0)
                merged[uri]["source"] = "both"

        # 3. Semantic candidates
        for uri, candidate in semantic_candidates.items():
            if uri not in merged:
                merged[uri] = dict(candidate)
            else:
                bi_score = _safe_float(candidate.get("bi_encoder_score")) or 0.0
                merged[uri]["bi_encoder_score"] = bi_score
                merged[uri]["fusion_score"] = (
                    _safe_float(merged[uri].get("fusion_score")) or 0.0
                ) + bi_score
                if merged[uri].get("source") not in {"resolved_entity"}:
                    merged[uri]["source"] = "both"
                semantic_text = _safe_text(candidate.get("retrieval_text"))
                if semantic_text:
                    merged[uri]["retrieval_text"] = semantic_text

        return list(merged.values())

    def retrieve_schema(
        self,
        question: str,
        anchor_entity: dict[str, Any] | None = None,
        resolved_entities: list[dict[str, Any]] | None = None,
        top_k_dense: int = 50,
        top_k_final: int = 10,
    ) -> dict[str, Any]:
        """Retrieve and rerank schema candidates for downstream enrichment."""
        t0 = time.perf_counter()
        logger.info(
            "[schema_retrieval] enter | input_summary=question=%r anchor_uri=%r resolved_entities=%d",
            (question or "")[:80],
            (anchor_entity or {}).get("uri") if isinstance(anchor_entity, dict) else None,
            len(resolved_entities) if isinstance(resolved_entities, list) else 0,
        )
        safe_question = _safe_text(question)
        entities = resolved_entities if isinstance(resolved_entities, list) else []
        try:
            dense_k = max(1, int(top_k_dense))
        except (TypeError, ValueError):
            dense_k = 50
        try:
            final_k = max(1, int(top_k_final))
        except (TypeError, ValueError):
            final_k = 10

        if not safe_question:
            out = {
                "question": safe_question,
                "anchor_entity": anchor_entity if isinstance(anchor_entity, dict) else None,
                "resolved_entities": entities,
                "top_k_dense": dense_k,
                "top_k_final": final_k,
                "schema_candidates": [],
            }
            logger.info(
                "[schema_retrieval] exit  | output_summary=candidates=%d elapsed=%dms",
                0,
                int((time.perf_counter() - t0) * 1000),
            )
            return out

        # --- Method 1: anchor structural (whitelist filtered) ---
        anchor_candidates = self._anchor_structural_retrieval(
            anchor_entity if isinstance(anchor_entity, dict) else None
        )

        # --- Method 2: semantic Chroma (whitelist filtered) ---
        try:
            semantic_candidates = self._semantic_retrieval(safe_question, dense_k)
        except Exception:
            semantic_candidates = {}

        # --- Method 3: inject resolved EL entities (whitelist filtered) ---
        entity_candidates = self._inject_resolved_entities(entities)

        # --- Fusion ---
        merged_pool = self._fuse_candidates(
            anchor_candidates, semantic_candidates, entity_candidates
        )

        if not merged_pool:
            out = {
                "question": safe_question,
                "anchor_entity": anchor_entity if isinstance(anchor_entity, dict) else None,
                "resolved_entities": entities,
                "top_k_dense": dense_k,
                "top_k_final": final_k,
                "schema_candidates": [],
            }
            logger.info(
                "[schema_retrieval] exit  | output_summary=candidates=%d elapsed=%dms",
                0,
                int((time.perf_counter() - t0) * 1000),
            )
            return out

        # --- Cross-encoder reranking ---
        # CE score is used as a BONUS on top of fusion_score, not as replacement.
        pairs = [
            (safe_question, _safe_text(candidate.get("retrieval_text")))
            for candidate in merged_pool
        ]
        try:
            ce_scores = self.cross_encoder.predict(pairs, show_progress_bar=False)
            score_values = [float(s) for s in ce_scores]
        except Exception:
            score_values = [0.0] * len(merged_pool)

        ce_min = min(score_values) if score_values else 0.0
        ce_max = max(score_values) if score_values else 1.0
        ce_range = ce_max - ce_min if ce_max != ce_min else 1.0

        for candidate, ce_score in zip(merged_pool, score_values):
            fusion = _safe_float(candidate.get("fusion_score")) or 0.0
            # Normalize CE to [0, 1] and add as bonus (weight 0.3)
            ce_normalized = (ce_score - ce_min) / ce_range
            candidate["cross_encoder_score"] = ce_score
            # FIX Bug 4: final_score = fusion_score + CE bonus, NOT CE alone
            candidate["final_score"] = fusion + 0.3 * ce_normalized

        merged_pool.sort(
            key=lambda row: _safe_float(row.get("final_score")) or 0.0,
            reverse=True,
        )
        final_pool = merged_pool[:final_k]

        schema_candidates: list[dict[str, Any]] = []
        for idx, candidate in enumerate(final_pool, start=1):
            uri_out = _safe_text(candidate.get("uri"))
            schema_candidates.append(
                {
                    "rank": idx,
                    "uri": uri_out,
                    "label": _safe_text(candidate.get("label")),
                    "item_type": _safe_text(candidate.get("item_type")).lower(),
                    "retrieval_text": _safe_text(candidate.get("retrieval_text")),
                    "source": _safe_text(candidate.get("source")),
                    "anchor_score": _safe_float(candidate.get("anchor_score")),
                    "bi_encoder_score": _safe_float(candidate.get("bi_encoder_score")),
                    "fusion_score": _safe_float(candidate.get("fusion_score")) or 0.0,
                    "cross_encoder_score": _safe_float(candidate.get("cross_encoder_score")) or 0.0,
                    "final_score": _safe_float(candidate.get("final_score")) or 0.0,
                    "comment": self._rdfs_comment_for_uri(uri_out),
                }
            )

        out = {
            "question": safe_question,
            "anchor_entity": anchor_entity if isinstance(anchor_entity, dict) else None,
            "resolved_entities": entities,
            "top_k_dense": dense_k,
            "top_k_final": final_k,
            "schema_candidates": schema_candidates,
        }
        logger.info(
            "[schema_retrieval] exit  | output_summary=candidates=%d first3=%s elapsed=%dms",
            len(schema_candidates),
            [row.get("uri") for row in schema_candidates[:3]],
            int((time.perf_counter() - t0) * 1000),
        )
        return out
