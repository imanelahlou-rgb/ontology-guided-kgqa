"""
KG-backed person name surfaces for span extraction (shared single-hop + multi-hop).

Whitelist is built once per rdflib.Graph identity and reused. Does not load or
mutate the Chroma index.
"""

from __future__ import annotations

import logging
import re

import rdflib

from dictionnaire.shared_normalize import normalize_text
from dictionnaire.span_candidate_retrieval import RetrievedCandidate, SpanCandidates

logger = logging.getLogger(__name__)

_PERSON_NAME_RE = re.compile(
    r"\b[A-Z][a-z]{1,15}(?:\s+[A-Z][a-z]{1,15})+\b",
)

# Re-export for callers that need a quick "looks like a multi-word person name" check.
HAS_MULTIWORD_CAPITALIZED_NAME = re.compile(
    r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b",
)

_whitelist_by_graph_id: dict[int, dict[str, tuple[str, str]]] = {}


def _local_name(uri: str) -> str:
    if "#" in uri:
        return uri.rsplit("#", 1)[-1]
    return uri.rsplit("/", 1)[-1]


def _uri_pref_score(uri: str) -> tuple[int, int]:
    """Higher is better: prefer fragment ending with _2 (homonym convention)."""
    loc = _local_name(uri)
    bonus = 1 if loc.endswith("_2") else 0
    return (bonus, len(uri))


def build_person_label_whitelist(graph: rdflib.Graph) -> dict[str, tuple[str, str]]:
    """
    Map lowercase label -> (original_label, preferred_uri) for person:Person
    instances with rdfs:label in the KG. When several URIs share a label,
    prefer URIs whose local name ends with ``_2``.
    """
    whitelist: dict[str, tuple[str, str]] = {}
    q = """
      PREFIX person: <http://ontology.eil.utoronto.ca/icity/Person/>
      PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
      SELECT DISTINCT ?uri ?label WHERE {
        ?uri a person:Person ;
             rdfs:label ?label .
      }
    """
    for row in graph.query(q):
        uri = str(row.uri)
        label = str(row.label).strip()
        if not label:
            continue
        key = label.lower()
        if key not in whitelist:
            whitelist[key] = (label, uri)
            continue
        prev_label, prev_uri = whitelist[key]
        if _uri_pref_score(uri) > _uri_pref_score(prev_uri):
            whitelist[key] = (label, uri)
        elif _uri_pref_score(uri) == _uri_pref_score(prev_uri) and "_2" in uri and "_2" not in prev_uri:
            whitelist[key] = (label, uri)
    logger.info("[PERSON WHITELIST] Built whitelist with %s entries", len(whitelist))
    return whitelist


def get_person_whitelist(graph: rdflib.Graph) -> dict[str, tuple[str, str]]:
    """Return cached whitelist for this graph (must not be called with ``None``)."""
    gid = id(graph)
    if gid not in _whitelist_by_graph_id:
        _whitelist_by_graph_id[gid] = build_person_label_whitelist(graph)
    return _whitelist_by_graph_id[gid]


def scan_whitelist_person_surfaces(
    question: str,
    whitelist: dict[str, tuple[str, str]],
    existing_texts_lower: set[str],
) -> list[tuple[str, int, int]]:
    """
    Return (surface_text, char_start, char_end) for each whitelist person found
    in ``question`` and not already covered by ``existing_texts_lower`` (lower
    surface form).
    """
    found: list[tuple[str, int, int]] = []
    seen_lower: set[str] = set()
    # Longer labels first so "Hana Idrissi" wins over a hypothetical shorter key.
    items = sorted(whitelist.items(), key=lambda kv: len(kv[0]), reverse=True)
    for _label_lower, (label_original, _uri) in items:
        lo = label_original.strip().lower()
        if not lo or lo in existing_texts_lower or lo in seen_lower:
            continue
        try:
            pat = r"(?<!\w)" + re.escape(label_original.strip()) + r"(?!\w)"
        except re.error:
            continue
        m = re.search(pat, question, flags=re.IGNORECASE)
        if not m:
            continue
        surface = question[m.start() : m.end()].strip()
        if not surface:
            continue
        slo = surface.lower()
        if slo in existing_texts_lower or slo in seen_lower:
            continue
        seen_lower.add(slo)
        found.append((surface, m.start(), m.end()))
        logger.info(
            "[PERSON WHITELIST] Detected person span: '%s' at [%s:%s]",
            surface,
            m.start(),
            m.end(),
        )
    return found


def scan_regex_person_surfaces(
    question: str,
    existing_texts_lower: set[str],
) -> list[tuple[str, int, int]]:
    """Regex fallback for capitalized multi-word sequences not already covered."""
    found: list[tuple[str, int, int]] = []
    seen_lower: set[str] = set()
    for m in _PERSON_NAME_RE.finditer(question):
        name = m.group(0).strip()
        lo = name.lower()
        if not name or lo in existing_texts_lower or lo in seen_lower:
            continue
        seen_lower.add(lo)
        found.append((name, m.start(), m.end()))
        logger.info("[PERSON REGEX FALLBACK] Added candidate span: '%s'", name)
    return found


def apply_person_whitelist_singleton_candidates(
    spans: list[SpanCandidates],
    whitelist: dict[str, tuple[str, str]],
) -> None:
    """
    For instance-typed spans whose surface matches a KG person label, replace
    Chroma's (often tied) candidate list with the single preferred URI from the
    whitelist so downstream cross-encoder / KG validation are not blocked by
    near-duplicate homonyms.
    """
    if not whitelist:
        return
    for sc in spans:
        if str(sc.functional_type).strip().lower() != "instance":
            continue
        key = normalize_text(sc.span_text).strip().lower()
        if not key or key not in whitelist:
            continue
        label_orig, uri = whitelist[key]
        sc.candidates = [
            RetrievedCandidate(
                uri=uri,
                label=label_orig,
                description=None,
                type="instance",
                score=1.0,
                rank=1,
                indexed_text=key,
            )
        ]
        trace = dict(sc.trace or {})
        trace["routing"] = "person_whitelist_singleton"
        trace["matching_strategy"] = "whitelist_exact_person"
        trace["whitelist_uri"] = uri
        sc.trace = trace
