"""
Span-level candidate retrieval for KGQA.

Pipeline: span -> shared normalize -> embed -> Chroma (dense + optional lexical ID channel)
-> merged top-k candidates.

Does not perform reranking, ambiguity resolution, KG validation, or final linking.
"""

from __future__ import annotations

import sys
from pathlib import Path

_expected_venv = "venv_kgqa"
_python_path = Path(sys.executable)
if _expected_venv not in _python_path.parts:
    raise RuntimeError(
        f"This script must be run from the {_expected_venv} virtual "
        f"environment. Current Python is: {sys.executable}\n"
        f"Activate the venv first:\n"
        f"  .\\System\\venv_kgqa\\Scripts\\Activate.ps1   (PowerShell)\n"
        f"  .\\System\\venv_kgqa\\Scripts\\activate.bat   (cmd)"
    )

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from dictionnaire.chroma_config import (
    get_collection_for_query,
    resolve_collection_name,
    resolve_persist_directory,
)
from dictionnaire.embedding_config import (
    EMBEDDING_MODEL_NAME,
    load_embedding_model,
    verify_collection_model,
)
from dictionnaire.dictionary_id_aliases import id_display_variants
from dictionnaire.lemmatization_shared import normalize_and_lemmatize_text
from dictionnaire.question_span_prep import CandidateSpan
from dictionnaire.shared_normalize import normalize_text
from dictionnaire.chroma_config import PROJECT_ROOT
from entity_linking.span_functional_typer import get_owl_type, verify_chroma_candidate_type

logger = logging.getLogger(__name__)

# Lightweight lexical channel: small additive bonus so ID-overlap candidates surface in top-k.
_LEXICAL_MERGE_BONUS = 0.06
# When all merged scores fall below this (similarity = 1 - distance), dense retrieval is likely uninformative.
_SCORE_ALL_POOR_THRESHOLD = 0.08


def _env_float(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


HOMONYM_SUFFIX_BOOST = _env_float("HOMONYM_SUFFIX_BOOST", 0.15)
HOMONYM_SUFFIX_PENALTY = _env_float("HOMONYM_SUFFIX_PENALTY", 0.10)
SPARQL_INTENT_OPERATORS: dict[str, str] = {
    "earliest": "MIN",
    "latest": "MAX",
    "smallest": "MIN",
    "largest": "MAX",
    "maximum": "MAX",
    "count": "COUNT",
    "how many": "COUNT",
}
_ADDRESS_QUERY_HINTS = ("boulevard", "avenue", "rue", "street", "postal", "building", "zip")
_CITY_TOKENS = {"casablanca", "rabat", "tangier", "tanger"}


class ChromaCollectionProtocol(Protocol):
    """Minimal protocol for the Chroma collection object used here."""

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str],
        where: dict[str, Any] | None = None,
        where_document: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ...


@dataclass(slots=True)
class RetrievedCandidate:
    uri: str
    label: str
    description: Optional[str]
    type: Optional[str]
    score: float
    rank: int
    indexed_text: Optional[str] = None


@dataclass(slots=True)
class SpanCandidates:
    span_text: str
    normalized_span: str
    lemmatized_span: str
    char_start: int
    char_end: int
    candidates: list[RetrievedCandidate]
    functional_type: str = "instance"
    diagnostics: list[str] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalResult:
    query: str
    spans: list[SpanCandidates]


def rerank_source_for_span(span: SpanCandidates) -> str:
    """
    Provenance for cross-encoder confidence routing (replaces per-candidate Chroma
    ``metadata['source']`` / ``RetrievedCandidate.source``).
    """
    t = span.trace or {}
    if t.get("routing") == "direct_alias_lookup":
        return f"direct_alias_{span.functional_type}"
    if t.get("matching_strategy") == "owl_class_exact_override":
        return "owl_class_exact_override"
    return ""


class TextEmbedder:
    """Thin deterministic wrapper around the shared embedding model."""

    def __init__(self) -> None:
        self._model = load_embedding_model()
        self.model_name = EMBEDDING_MODEL_NAME

    def embed_text(self, text: str) -> list[float]:
        prepared = normalize_and_lemmatize_text(text) or normalize_text(text)
        vector = self._model.encode(
            prepared,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vector.astype("float32").tolist()


def embed_text(text: str, embedder: Optional[TextEmbedder] = None) -> list[float]:
    """Convenience wrapper required by the retrieval stage contract."""
    local_embedder = embedder or TextEmbedder()
    return local_embedder.embed_text(text)


def extract_numeric_tokens(normalized: str) -> list[str]:
    """Digit runs in normalized query span (order preserved, unique)."""
    return list(dict.fromkeys(re.findall(r"\d+", normalized)))


def _id_variants_for_query(normalized: str, max_variants: int = 12) -> list[str]:
    out: list[str] = []
    for t in extract_numeric_tokens(normalized):
        for v in id_display_variants(t):
            if v not in out:
                out.append(v)
            if len(out) >= max_variants:
                return out
    return out


def _where_document_for_id_variants(variants: list[str]) -> dict[str, Any] | None:
    if not variants:
        return None
    if len(variants) == 1:
        return {"$contains": variants[0]}
    return {"$or": [{"$contains": v} for v in variants[:10]]}


def _span_has_digit_id(normalized: str) -> bool:
    return bool(re.search(r"\d", normalized))


def _span_has_numeric_pattern(normalized: str) -> bool:
    """
    True when span contains numeric cues that justify ID-driven candidates.
    """
    ns = normalize_text(normalized)
    if not ns:
        return False
    if _span_has_digit_id(ns):
        return True
    # Keep explicit ID mention pattern support for robustness.
    return bool(re.search(r"\b(?:id|visit|patient|case|household)\b\s*\d*", ns))


def is_weak_lexical_span(normalized_span: str) -> bool:
    """Single-token spans that are often ambiguous under dense retrieval alone."""
    tokens = normalized_span.split()
    if len(tokens) != 1:
        return False
    return tokens[0] in {"last", "had", "was", "were", "did", "does", "is", "are"}


def lexical_id_seen_in_candidates(
    query_normalized: str, candidates: list[RetrievedCandidate]
) -> bool:
    """True if some candidate text/metadata contains a query digit variant."""
    toks = extract_numeric_tokens(query_normalized)
    if not toks:
        return True
    variants: set[str] = set()
    for t  in toks:
        variants.update(id_display_variants(t))
    for c in candidates:
        blob_parts = [c.label or "", c.indexed_text or "", c.description or ""]
        blob = normalize_text(" ".join(blob_parts))
        for v in variants:
            if v and v in blob:
                return True
    return False


class ChromaRetriever:
    """
    Chroma query wrapper.

    Score contract:
    - Chroma returns distances (for cosine space, typically in [0, 2] depending on backend).
    - This wrapper converts distance -> similarity using `1.0 - distance`.
    - Higher score is better (but may still be negative if distance > 1).
    """

    def __init__(
        self,
        *,
        collection: Optional[ChromaCollectionProtocol] = None,
        collection_name: Optional[str] = None,
        persist_directory: Optional[str] = None,
        top_k: int = 5,
    ) -> None:
        self.top_k = top_k
        self.persist_directory = resolve_persist_directory(persist_directory)
        self._address_literals_collection: Any | None = None
        if collection is not None:
            self.collection = collection
            self.collection_name = resolve_collection_name(collection_name) or ""
            return

        # Persist path and collection name: always via dictionnaire.chroma_config resolvers
        # (canonical live dir: .\\chroma_kgqa_persistent_fresh; builds use .\\chroma_build_tmp then atomic swap).
        persist_path = self.persist_directory
        name = resolve_collection_name(collection_name)
        self.collection = get_collection_for_query(
            persist_path,
            name,
            phase="retrieval",
        )
        verify_collection_model(self.collection)
        self.collection_name = name

        # Address literals branch deactivated during architecture validation.
        # Address-related questions may suffer reduced recall. Re-enable by indexing a separate collection later.
        try:
            self._address_literals_collection = get_collection_for_query(
                persist_path,
                f"{name}__address_literals",
                phase="retrieval",
            )
        except Exception as exc:
            logger.warning(
                "Secondary Chroma collection %r is unavailable (%s: %s). "
                "Address literal retrieval is disabled.",
                f"{name}__address_literals",
                type(exc).__name__,
                exc,
            )
            self._address_literals_collection = None

    @staticmethod
    def _distance_to_score(distance: float) -> float:
        return 1.0 - float(distance)

    def _raw_to_candidates(self, raw: dict[str, Any]) -> list[RetrievedCandidate]:
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        candidates: list[RetrievedCandidate] = []
        for idx, (meta, dist, doc) in enumerate(
            zip(metadatas, distances, documents or [None] * len(metadatas)),
            start=1,
        ):
            metadata = meta or {}
            uri = str(metadata.get("uri", ""))
            label = str(metadata.get("label", ""))
            doc_str = doc.strip() if isinstance(doc, str) else ""
            if doc_str:
                indexed_text = doc_str
            else:
                surfaces_raw = metadata.get("surfaces")
                indexed_text = (
                    str(surfaces_raw).split("|")[0] if surfaces_raw else ""
                )
            description_raw = metadata.get("description")
            type_raw = metadata.get("type")
            description = str(description_raw) if description_raw is not None else None
            verified = verify_chroma_candidate_type(
                {
                    "uri": uri,
                    "label": label,
                    "metadata": metadata,
                    "type": type_raw,
                }
            )
            type_value = str(verified.get("type", "")).strip() or None
            candidates.append(
                RetrievedCandidate(
                    uri=uri,
                    label=label,
                    description=description,
                    type=type_value,
                    score=self._distance_to_score(float(dist)),
                    rank=idx,
                    indexed_text=indexed_text or None,
                )
            )
        return candidates

    @staticmethod
    def _merge_dense_and_lexical(
        dense: list[RetrievedCandidate],
        lexical: list[RetrievedCandidate],
        top_k: int,
    ) -> list[RetrievedCandidate]:
        by_uri: dict[str, RetrievedCandidate] = {}
        for c in dense:
            by_uri[c.uri] = RetrievedCandidate(
                uri=c.uri,
                label=c.label,
                description=c.description,
                type=c.type,
                score=c.score,
                rank=c.rank,
                indexed_text=c.indexed_text,
            )
        for c in lexical:
            boosted = c.score + _LEXICAL_MERGE_BONUS
            if c.uri not in by_uri or boosted > by_uri[c.uri].score:
                by_uri[c.uri] = RetrievedCandidate(
                    uri=c.uri,
                    label=c.label,
                    description=c.description,
                    type=c.type,
                    score=boosted,
                    rank=0,
                    indexed_text=c.indexed_text,
                )
        merged = sorted(by_uri.values(), key=lambda x: x.score, reverse=True)[:top_k]
        for i, c in enumerate(merged, start=1):
            c.rank = i
        return merged

    def retrieve(
        self,
        embedding: list[float],
        query_text: str,
        top_k: Optional[int] = None,
        *,
        use_lexical_id_channel: bool = True,
        metadata_where: dict[str, Any] | None = None,
        trace: Optional[dict[str, Any]] = None,
    ) -> list[RetrievedCandidate]:
        """
        Dense retrieval plus optional lexical channel for ID-like queries (digit present).

        Lexical channel: second Chroma query with where_document contains ID variants, merged with small bonus.
        If where_document is unsupported, falls back to dense only.

        If ``trace`` is a dict, it is filled with debug keys (eligibility, query attempted, merge used, variants).
        """
        n_results = top_k if top_k is not None else self.top_k
        fetch_n = min(max(n_results * 3, n_results + 8), 150)
        norm_q = normalize_text(query_text)

        if trace is not None:
            trace["lexical_id_channel_eligible"] = bool(
                use_lexical_id_channel and _span_has_digit_id(norm_q)
            )
            trace["lexical_id_channel_queried"] = False
            trace["lexical_id_channel_merged"] = False
            trace["id_variants_for_where_document"] = []
            trace["span_has_numeric"] = bool(_span_has_digit_id(norm_q))

        raw_dense = self.collection.query(
            query_embeddings=[embedding],
            n_results=fetch_n,
            include=["metadatas", "documents", "distances"],
            where=metadata_where,
        )
        dense = self._raw_to_candidates(raw_dense)

        lexical: list[RetrievedCandidate] = []
        if use_lexical_id_channel and _span_has_digit_id(norm_q):
            variants = _id_variants_for_query(norm_q)
            if trace is not None:
                trace["id_variants_for_where_document"] = list(variants)
            wd = _where_document_for_id_variants(variants)
            if wd:
                if trace is not None:
                    trace["lexical_id_channel_queried"] = True
                try:
                    raw_lex = self.collection.query(
                        query_embeddings=[embedding],
                        n_results=fetch_n,
                        include=["metadatas", "documents", "distances"],
                        where=metadata_where,
                        where_document=wd,
                    )
                    lexical = self._raw_to_candidates(raw_lex)
                except (TypeError, ValueError):
                    # Older clients / backends without where_document
                    lexical = []
                except Exception:
                    lexical = []

        if lexical:
            if trace is not None:
                trace["lexical_id_channel_merged"] = True
            return self._merge_dense_and_lexical(dense, lexical, n_results)
        return dense[:n_results]

    def retrieve_from_address_literals(
        self,
        *,
        embedding: list[float],
        query_text: str,
        top_k: int,
    ) -> list[RetrievedCandidate]:
        if self._address_literals_collection is None:
            logger.debug(
                "Address literals collection unavailable; skipping address literal retrieval "
                "for query_text=%r",
                query_text[:120] if query_text else "",
            )
            return []
        raw = self._address_literals_collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["metadatas", "documents", "distances"],
        )
        return self._raw_to_candidates(raw)


class OwlClassResolver:
    def __init__(self) -> None:
        self._by_key: dict[str, tuple[str, str]] = {}
        dictionary_path = PROJECT_ROOT / "dictionnaire" / "kg_dictionary.jsonl"
        if not dictionary_path.is_file():
            return
        with dictionary_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(rec.get("type", "")).strip().lower() != "class":
                    continue
                uri = str(rec.get("uri", "")).strip()
                if not uri:
                    continue
                local_name = uri.rsplit("#", 1)[-1] if "#" in uri else uri.rsplit("/", 1)[-1]
                if not local_name:
                    continue
                label = str(rec.get("label", local_name))
                keys: set[str] = set()
                label_norm = str(rec.get("label_normalized", "")).strip()
                if label_norm:
                    keys.add(label_norm)
                keys.add(normalize_text(local_name))
                for alias in rec.get("aliases") or []:
                    if not isinstance(alias, dict):
                        continue
                    surface_norm = str(alias.get("surface_normalized", "")).strip()
                    if surface_norm:
                        keys.add(surface_norm)
                for key in keys:
                    self._by_key[key] = (uri, label)

    def resolve(self, span: str) -> tuple[str, str] | None:
        s = span.strip()
        if not s:
            return None
        for key in (s, normalize_text(s)):
            if key in self._by_key:
                return self._by_key[key]
        return None


_OWL_CLASS_RESOLVER: OwlClassResolver | None = None


def get_owl_class_resolver() -> OwlClassResolver:
    """Process-wide singleton; loads ``kg_dictionary.jsonl`` class rows once."""
    global _OWL_CLASS_RESOLVER
    if _OWL_CLASS_RESOLVER is None:
        _OWL_CLASS_RESOLVER = OwlClassResolver()
    return _OWL_CLASS_RESOLVER


def _detect_sparql_operator(normalized_span: str) -> str | None:
    ns = normalized_span.strip()
    if not ns:
        return None
    if ns in SPARQL_INTENT_OPERATORS:
        return SPARQL_INTENT_OPERATORS[ns]
    for phrase, op in SPARQL_INTENT_OPERATORS.items():
        if phrase in ns:
            return op
    return None


def _question_city_context(question: str) -> str | None:
    nq = normalize_text(question)
    for city in _CITY_TOKENS:
        if re.search(rf"\b{re.escape(city)}\b", nq):
            return city
    return None


def _is_household_span(normalized_span: str) -> bool:
    return "household" in normalized_span and bool(re.search(r"\b\d{1,4}\b", normalized_span))


def _looks_like_address_component(normalized_span: str) -> bool:
    return any(tok in normalized_span for tok in _ADDRESS_QUERY_HINTS)


def _apply_covid_person_boost(normalized_span: str, candidates: list[RetrievedCandidate]) -> tuple[list[RetrievedCandidate], bool]:
    if not candidates:
        return candidates, False
    norm = normalize_text(normalized_span)
    boosted = False
    for c in candidates:
        blob = normalize_text(" ".join([c.label or "", c.indexed_text or ""]))
        is_covid_person = "#person_" in (c.uri or "").lower()
        if is_covid_person and (blob == norm or norm in blob):
            c.score += 0.25
            boosted = True
    if boosted:
        candidates.sort(key=lambda x: x.score, reverse=True)
        for i, c in enumerate(candidates, start=1):
            c.rank = i
    return candidates, boosted


def _extract_homonym_suffix_value(span: CandidateSpan) -> str | None:
    metadata = getattr(span, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    raw = metadata.get("homonym_suffix")
    if raw is None:
        return None
    suffix = str(raw).strip()
    return suffix if suffix.isdigit() else None


def _uri_local_name(uri: str) -> str:
    if "#" in uri:
        return uri.rsplit("#", 1)[-1]
    if "/" in uri:
        return uri.rsplit("/", 1)[-1]
    if ":" in uri:
        return uri.rsplit(":", 1)[-1]
    return uri


def _trailing_numeric_suffix(text: str) -> str | None:
    m = re.search(r"(?:^|[_\s])(\d+)$", text.strip())
    if m is None:
        return None
    return m.group(1)


def _has_trailing_label_or_alias_suffix(c: RetrievedCandidate, suffix: str) -> bool:
    for raw in (c.label or "", c.indexed_text or ""):
        norm = normalize_text(raw)
        if not norm:
            continue
        if re.search(rf"(?:^|\s){re.escape(suffix)}$", norm):
            return True
    return False


def _apply_homonym_suffix_rescore(
    *,
    suffix: str,
    candidates: list[RetrievedCandidate],
) -> bool:
    if not candidates:
        return False
    adjusted = False
    for c in candidates:
        local = _uri_local_name(c.uri or "")
        uri_suffix = _trailing_numeric_suffix(local)
        uri_matches = uri_suffix == suffix
        alias_matches = _has_trailing_label_or_alias_suffix(c, suffix)
        if uri_matches or alias_matches:
            c.score += HOMONYM_SUFFIX_BOOST
            adjusted = True
        elif uri_suffix is not None and uri_suffix != suffix:
            c.score -= HOMONYM_SUFFIX_PENALTY
            adjusted = True
    if adjusted:
        candidates.sort(key=lambda x: x.score, reverse=True)
        for i, c in enumerate(candidates, start=1):
            c.rank = i
    return adjusted


def _is_span_queryable(span: CandidateSpan) -> bool:
    normalized = normalize_text(span.normalized_text)
    if not normalized:
        return False
    if len(normalized) < 2:
        return False
    if normalized.replace(".", "", 1).isdigit():
        digit_run = "".join(ch for ch in normalized if ch.isdigit())
        return len(digit_run) >= 3
    return True


def retrieve_candidates_for_spans(
    question: str,
    spans: list[CandidateSpan],
    retriever: ChromaRetriever,
    *,
    top_k: int = 5,
    embedder: Optional[TextEmbedder] = None,
    use_lexical_id_channel: bool = True,
    span_functional_types: dict[tuple[int, int, str], str] | None = None,
    metadata_type_filter: str | None = None,
) -> RetrievalResult:
    """
    Retrieve top-k Chroma candidates independently for each queryable span.
    """
    local_embedder = embedder or TextEmbedder()
    per_span: list[SpanCandidates] = []
    owl_resolver = get_owl_class_resolver()
    city_ctx = _question_city_context(question)

    for span in spans:
        normalized_span = normalize_text(span.normalized_text)
        lemmatized_span = normalize_and_lemmatize_text(span.text)
        if not _is_span_queryable(span):
            continue
        trace: dict[str, Any] = {
            "embedding_model": EMBEDDING_MODEL_NAME,
            "original_span": span.text,
            "normalized_span": normalized_span,
            "lemmatized_span": lemmatized_span,
            "span_has_numeric": _span_has_numeric_pattern(normalized_span),
            "filtered_as": None,
            "filtered_as_sparql_intent": False,
            "sparql_operator": None,
            "used_address_index": False,
            "used_owl_override": False,
            "used_covid_boost": False,
            "city_context_injected": False,
            "injected_context": None,
            "matching_strategy": "dense_chroma",
            "chroma_query_text": None,
            "span_functional_type": (
                (span_functional_types or {}).get(
                    (span.char_start, span.char_end, normalize_text(span.normalized_text or span.text)),
                    "instance",
                )
            ),
            "homonym_suffix_applied": False,
            "final_top_k_candidates": [],
            "final_score": None,
        }

        sparql_op = _detect_sparql_operator(normalized_span)
        if sparql_op is not None:
            trace["filtered_as_sparql_intent"] = True
            trace["filtered_as"] = "sparql_intent"
            trace["sparql_operator"] = sparql_op
            trace["matching_strategy"] = "sparql_intent"
            per_span.append(
                SpanCandidates(
                    span_text=span.text,
                    normalized_span=normalized_span,
                    lemmatized_span=lemmatized_span,
                    char_start=span.char_start,
                    char_end=span.char_end,
                    candidates=[],
                    functional_type=str(trace.get("span_functional_type", "instance")),
                    diagnostics=["filtered_as=sparql_intent"],
                    trace=trace,
                )
            )
            continue

        owl_exact = owl_resolver.resolve(span.text) or owl_resolver.resolve(normalized_span)
        if owl_exact is not None:
            uri, label = owl_exact
            cand = RetrievedCandidate(
                uri=uri,
                label=label,
                description=None,
                type="class",
                score=1.0,
                rank=1,
                indexed_text=normalized_span,
            )
            trace["used_owl_override"] = True
            trace["matching_strategy"] = "owl_class_exact_override"
            trace["final_top_k_candidates"] = [{"uri": cand.uri, "label": cand.label, "score": cand.score}]
            trace["final_score"] = cand.score
            per_span.append(
                SpanCandidates(
                    span_text=span.text,
                    normalized_span=normalized_span,
                    lemmatized_span=lemmatized_span,
                    char_start=span.char_start,
                    char_end=span.char_end,
                    candidates=[cand],
                    functional_type=str(trace.get("span_functional_type", "instance")),
                    diagnostics=[],
                    trace=trace,
                )
            )
            continue

        query_for_retrieval = lemmatized_span or normalized_span
        if city_ctx and _is_household_span(normalized_span):
            query_for_retrieval = f"{query_for_retrieval} {city_ctx}"
            trace["city_context_injected"] = True
            trace["injected_context"] = city_ctx
        trace["chroma_query_text"] = query_for_retrieval

        embedding = embed_text(query_for_retrieval, embedder=local_embedder)
        candidates: list[RetrievedCandidate]
        if _looks_like_address_component(normalized_span):
            address_candidates = retriever.retrieve_from_address_literals(
                embedding=embedding,
                query_text=query_for_retrieval,
                top_k=top_k,
            )
            if address_candidates:
                candidates = address_candidates
                trace["used_address_index"] = True
                trace["matching_strategy"] = "address_literal_index"
            else:
                candidates = retriever.retrieve(
                    embedding,
                    query_text=query_for_retrieval,
                    top_k=top_k,
                    use_lexical_id_channel=use_lexical_id_channel,
                    metadata_where={"type": metadata_type_filter} if metadata_type_filter else None,
                    trace=trace,
                )
        else:
            candidates = retriever.retrieve(
                embedding,
                query_text=query_for_retrieval,
                top_k=top_k,
                use_lexical_id_channel=use_lexical_id_channel,
                metadata_where={"type": metadata_type_filter} if metadata_type_filter else None,
                trace=trace,
            )

        homonym_suffix = _extract_homonym_suffix_value(span)
        if homonym_suffix is not None:
            trace["homonym_suffix"] = homonym_suffix
            if _apply_homonym_suffix_rescore(suffix=homonym_suffix, candidates=candidates):
                trace["homonym_suffix_applied"] = True
        candidates, covid_boosted = _apply_covid_person_boost(normalized_span, candidates)
        if covid_boosted:
            trace["used_covid_boost"] = True
            trace["matching_strategy"] = "covid_person_exact_or_boosted"
        diagnostics: list[str] = []
        if is_weak_lexical_span(normalized_span):
            diagnostics.append(
                "weak_single_token_span: dense retrieval may be noisy; consider longer spans or lexical channel."
            )
        if candidates:
            if all(c.score < 0 for c in candidates):
                diagnostics.append(
                    "all_top_k_scores_non_positive: embeddings may be a poor match for this span "
                    "(similarity = 1 - distance can go negative if distance > 1)."
                )
            if all(c.score < _SCORE_ALL_POOR_THRESHOLD for c in candidates):
                diagnostics.append(
                    f"all_top_k_scores_below_{_SCORE_ALL_POOR_THRESHOLD}: very weak retrieval signal."
                )
            if _span_has_digit_id(query_for_retrieval) and not lexical_id_seen_in_candidates(
                query_for_retrieval, candidates
            ):
                diagnostics.append(
                    "id_like_query_but_no_id_overlap_in_top_k: check dictionary aliases, normalization, "
                    "or whether the KG uses different ID strings than the question."
                )
        else:
            diagnostics.append("no_candidates_returned")
        trace["final_top_k_candidates"] = [
            {"uri": c.uri, "label": c.label, "score": c.score}
            for c in candidates
        ]
        trace["final_score"] = candidates[0].score if candidates else None

        per_span.append(
            SpanCandidates(
                span_text=span.text,
                normalized_span=normalized_span,
                lemmatized_span=lemmatized_span,
                char_start=span.char_start,
                char_end=span.char_end,
                candidates=candidates,
                functional_type=str(trace.get("span_functional_type", "instance")),
                diagnostics=diagnostics,
                trace=trace,
            )
        )

    return RetrievalResult(query=question, spans=per_span)


def pretty_print_retrieval(result: RetrievalResult) -> None:
    """Readable debug output for retrieval results."""
    print("=" * 72)
    print(f"Query: {result.query}")
    if not result.spans:
        print("No queryable spans.")
        return
    for span in result.spans:
        print("-" * 72)
        print(
            f"Span [{span.char_start}:{span.char_end}] "
            f"{span.span_text!r} -> normalized={span.normalized_span!r} "
            f"-> lemmatized={span.lemmatized_span!r}"
        )
        for d in span.diagnostics:
            print(f"  DIAG: {d}")
        if span.trace:
            print(f"  TRACE: {span.trace}")
        if not span.candidates:
            print("  No candidates")
            continue
        for cand in span.candidates:
            sign = "positive" if cand.score > 0 else ("zero" if cand.score == 0 else "negative")
            idx_txt = cand.indexed_text or ""
            print(
                f"  #{cand.rank} label={cand.label!r} | idx={idx_txt!r} | uri={cand.uri} | "
                f"score~={cand.score:.6f} ({sign})"
            )
