"""Multi-hop SPARQL prompt construction with dynamic few-shots, correction, and fallback."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import rdflib
from sentence_transformers import SentenceTransformer, util

from config import EMBEDDING_MODEL_NAME
from multi_hop.config import ENABLE_FEWSHOT, MultiHopConfig
from multi_hop.node_classifier import classify_node
from prompt_builder import (
    _GENERATION_RULES_SHARED,
    _ONTOLOGY_OVERVIEW,
    append_city_filter_prompt_parts,
    extract_prefixes,
    uris_to_prefix_block,
)
from reification_patterns import build_reification_patterns
from sparql_generator import _default_chat_model, _get_openai_client, execute_sparql, generate_sparql

log = logging.getLogger(__name__)

PROPERTY_PATTERNS: dict[str, list[str]] = {
    "address": [
        "isMemberOfHousehold",
        "hasAddress",
    ],
    "city": [
        "isMemberOfHousehold",
        "hasAddress",
        "hasCity",
    ],
    "covid_test_date": [
        "hasCovidTest",
        "beginOf",
        "inXSDDate",
    ],
    "vaccination_date": [
        "hasBeenVaccinated",
        "beginOf",
        "inXSDDate",
    ],
    "infection_date": [
        "hasState",
        "hasTime",
        "hasBeginningInfection",
    ],
}

_FEW_SHOT_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "few_shot_multihop_dataset.json"

try:
    FEW_SHOT_DB: list[dict[str, Any]] = json.loads(_FEW_SHOT_PATH.read_text(encoding="utf-8"))
except FileNotFoundError:
    log.warning("Few-shot dataset not found at %s; FEW_SHOT_DB will be empty.", _FEW_SHOT_PATH)
    FEW_SHOT_DB = []
except Exception as exc:
    log.warning("Failed to load few-shot dataset from %s: %s", _FEW_SHOT_PATH, exc)
    FEW_SHOT_DB = []

_BI_ENCODER_MODEL: SentenceTransformer | None = None

_REPO_ROOT_PROMPT = Path(__file__).resolve().parents[2]
_DEFAULT_ONTO_PATH = _REPO_ROOT_PROMPT / "Application" / "ontology" / "covid_inferred.ttl"
_PROMPT_ONTOLOGY_GRAPH: rdflib.Graph | None = None

_SUPERLATIVE_RE = re.compile(
    r"\bearliest\b|\blatest\b|\bminimum\b|\bmaximum\b",
    re.IGNORECASE,
)


def _prompt_ontology_graph() -> rdflib.Graph:
    """Parse ontology once for anchor typing (prompt_builder only)."""
    global _PROMPT_ONTOLOGY_GRAPH
    if _PROMPT_ONTOLOGY_GRAPH is None:
        _PROMPT_ONTOLOGY_GRAPH = rdflib.Graph()
        _PROMPT_ONTOLOGY_GRAPH.parse(str(_DEFAULT_ONTO_PATH), format="turtle")
    return _PROMPT_ONTOLOGY_GRAPH


def _class_uri_for_superlative_aggregation(
    question: str,
    entities: list[dict[str, Any]],
    graph: rdflib.Graph,
) -> tuple[str, str] | None:
    """If question is superlative and names an OWL class in ``entities``, return (class_uri, label)."""
    if not _SUPERLATIVE_RE.search(question):
        return None
    ql = question.lower()
    hits: list[tuple[str, str]] = []
    for ent in entities or []:
        uri = str(ent.get("uri", "")).strip()
        if not uri.startswith(("http://", "https://")):
            continue
        ref = rdflib.URIRef(uri)
        if classify_node(ref, graph) != "class":
            continue
        frag = uri.rsplit("#", 1)[-1].rsplit("/", 1)[-1].lower()
        if frag and frag in ql.replace("-", " "):
            hits.append((uri, str(ent.get("label", "") or "")))
    if not hits:
        return None
    hits.sort(key=lambda x: x[0])
    return hits[0]


_OUTCOME_TEST_FILTER_RULE = """OUTCOME TEST FILTER RULE
To filter COVID test results, always use the literal string form:
  ?test covid:hasOutcomeTest "Positive"^^xsd:string .
  ?test covid:hasOutcomeTest "Negative"^^xsd:string .

NEVER use URI form:
  ?test covid:hasOutcomeTest covid:Positive .   ← INVALID
  ?test covid:hasResult covid:Positive .        ← avoid
"""

_MULTI_HOP_SPECIFIC_RULES = """MULTI-HOP GENERATION RULES
- The retained_chain shows the full traversal path with exact property URIs.
  Use the property URIs as predicates exclusively.
- Each hop may include top3_candidates: the top-3 paths ranked by the
  cross-encoder for that hop (property_uri, tail, direction,
  cross_encoder_score, rank). The main hop line is rank-1 by default;
  top3_candidates is the exhaustive menu of allowed predicate choices for
  that hop position (same hop index).
- If rank-1 is clearly incompatible with the full user question, pick another
  entry from that hop's top3_candidates whose property_uri fits the question
  while keeping a valid variable chain (?hop1_tail, …).
  Example: if the question asks who initiated a contact event or similar,
  use a contact predicate (e.g. URI containing hasContact) when it appears in
  top3_candidates for that hop — do not use hasCovidTest for that hop unless
  the question is explicitly about COVID tests.
- Default to rank-1 when it is coherent with the full question.
- Generate ONE single SPARQL SELECT query that chains ALL hops.
- Use unique variable names per sub-question to avoid collisions.
  Instance anchors may appear as fixed subject URIs in the first triple
  of their sub-question. Never hardcode any other URI in the query body.
- When context.anchor_entity.node_type is "class", do NOT hardcode
  context.anchor_entity.uri as the subject of the first triple pattern.
  Instead begin the WHERE clause with:
    ?subject a <context.anchor_entity.uri> .
  then connect the first hop predicate from ?subject to the first hop variable, e.g.:
    ?subject <first_hop_property_uri> ?hop1_tail .
  Use the exact class URI from context.anchor_entity.uri. The retained_chain
  may show a representative instance as hop head; for class aggregation you must
  still bind the first hop from ?subject, not from that instance URI.
- When context.anchor_entity.node_type is not "class", you may use
  context.anchor_entity.uri as the fixed subject URI of the first triple pattern.
- For each hop i, every predicate you use at that hop must be the property_uri
  of hop i in retained_chain OR a property_uri listed in hop i's top3_candidates
  for the same hop index. Do not use predicates not in that union. Never invent URIs.
- The tail_node_type field tells you how to project the final answer:
    "literal"  → project the literal value directly as ?answer
    "instance" → project the URI and fetch its rdfs:label as ?answer
    "class"    → project the URI only as ?answer
- When the question asks for earliest, latest, minimum, or maximum of a value
  (superlative), order the projected answer and return one row, e.g.:
    ORDER BY ASC(?answer) LIMIT 1   for earliest / minimum
    ORDER BY DESC(?answer) LIMIT 1  for latest / maximum
  Use the same variable as in SELECT (?answer).
- Use SELECT DISTINCT ?answer WHERE { ... } when no superlative ordering applies.
  When using ORDER BY for superlatives, use SELECT ?answer WHERE { ... }
  followed by ORDER BY ... LIMIT 1 (add PREFIX rdf: if you use ``a`` for rdf:type).
- Use LIMIT 1 when the question expects a single value (including superlative cases).
- Emit PREFIX declarations for every namespace used in the query.
- Return ONLY the SPARQL query. No explanation, no markdown fences.
"""


def _get_bi_encoder_model() -> SentenceTransformer:
    """Return the shared MiniLM bi-encoder, loading it lazily on first use."""
    global _BI_ENCODER_MODEL
    if _BI_ENCODER_MODEL is None:
        _BI_ENCODER_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _BI_ENCODER_MODEL


# Fields forwarded to the LLM prompt for each hop (verbalization/scores excluded).
_PROMPT_HOP_FIELDS: frozenset[str] = frozenset(
    {"hop", "head", "property_uri", "tail", "direction", "auto_typed", "top3_candidates"}
)
# Fields forwarded to the LLM prompt for each top3_candidates entry.
_PROMPT_TOP3_FIELDS: frozenset[str] = frozenset(
    {"rank", "property_uri", "tail", "direction", "cross_encoder_score"}
)


def _is_synthetic_class_anchor_hop(hop: dict[str, Any]) -> bool:
    """Return True for hops produced by the class-anchor short-circuit.

    These hops are created when the anchor is a class node: they always carry
    ``head == "?target"`` (the class-level variable), are never marked
    ``auto_typed``, and always have an empty ``top3_candidates`` list because
    the cross-encoder was never run.  They should be replaced in the LLM
    prompt by the TYPE CONSTRAINTS section + reification pattern hints.
    """
    if hop.get("auto_typed"):
        return False
    head = str(hop.get("head", "")).strip()
    if head != "?target":
        return False
    return not bool(hop.get("top3_candidates"))


def _clean_chain_for_prompt(
    retained_chain: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Prepare the retained chain for the LLM prompt.

    Removes pipeline-internal artefacts that must NOT reach GPT-4o:
    - ``auto_typed`` rdf:type hops (already expressed by TYPE CONSTRAINTS).
    - Class-anchor synthetic hops (``head == "?target"``, empty
      ``top3_candidates``, no real path retrieval).  The TYPE CONSTRAINTS
      section + reification pattern hints cover these instead.
    - ``verbalization``, ``bi_encoder_score``, ``ce_score`` fields on every
      hop and on every top3_candidates entry (natural-language labels can
      leak entity names and bias SPARQL generation).

    Remaining hops are re-numbered consecutively starting from 1.
    """
    result: list[dict[str, Any]] = []
    for hop in retained_chain:
        if hop.get("auto_typed"):
            continue
        if _is_synthetic_class_anchor_hop(hop):
            continue
        clean: dict[str, Any] = {
            k: v for k, v in hop.items() if k in _PROMPT_HOP_FIELDS
        }
        raw_top3 = hop.get("top3_candidates") or []
        if raw_top3:
            clean["top3_candidates"] = [
                {k: v for k, v in alt.items() if k in _PROMPT_TOP3_FIELDS}
                for alt in raw_top3
            ]
        else:
            clean.pop("top3_candidates", None)
        result.append(clean)
    for idx, hop in enumerate(result, start=1):
        hop["hop"] = idx
    return result


def _chain_property_uris(retained_chain: list[dict[str, Any]]) -> list[str]:
    property_uris: list[str] = []
    for hop in retained_chain:
        property_uri = hop.get("property_uri") or hop.get("property") or ""
        value = str(property_uri).strip()
        if value:
            property_uris.append(value)
    return property_uris


def _fragment_matched(fragment: str, property_uris: list[str]) -> bool:
    fragment_lower = fragment.lower()
    return any(fragment_lower in property_uri.lower() for property_uri in property_uris)


def _type_match_count(fragments: list[str], property_uris: list[str]) -> int:
    return sum(1 for fragment in fragments if _fragment_matched(fragment, property_uris))


def _detect_type_from_chain(retained_chain: list[dict[str, Any]]) -> str | None:
    """
    Inspect property URIs in the retained_chain and return the matching
    few_shot_type using PROPERTY_PATTERNS. Returns None if no pattern matches.
    """
    property_uris = _chain_property_uris(retained_chain)
    if not property_uris:
        return None

    if any("hascity" in property_uri.lower() for property_uri in property_uris):
        return "city"

    best_type: str | None = None
    best_count = 0
    best_pattern_length = 0
    for few_shot_type, fragments in PROPERTY_PATTERNS.items():
        match_count = _type_match_count(fragments, property_uris)
        if match_count == 0:
            continue
        pattern_length = len(fragments)
        if match_count > best_count or (
            match_count == best_count and pattern_length > best_pattern_length
        ):
            best_type = few_shot_type
            best_count = match_count
            best_pattern_length = pattern_length

    return best_type if best_count >= 1 else None


def _normalize_few_shot_entry(entry: dict[str, Any]) -> dict[str, str]:
    return {
        "id": str(entry.get("id", "")),
        "few_shot_type": str(entry.get("few_shot_type", "")),
        "question": str(entry.get("question", "")),
        "sparql": str(entry.get("sparql", "")),
        "answer": str(entry.get("answer", "")),
    }


def _fallback_similarity(
    question: str,
    few_shot_db: list[dict[str, Any]],
    top_k: int = 2,
) -> list[dict[str, str]]:
    """
    Use MiniLM bi-encoder to rank few_shot_db entries by semantic similarity
    to the question. Returns top_k entries.
    """
    if not few_shot_db or not str(question).strip():
        return []

    try:
        model = _get_bi_encoder_model()
        questions = [str(entry.get("question", "")) for entry in few_shot_db]
        if not any(questions):
            return []

        query_embedding = model.encode(str(question), convert_to_tensor=True)
        passage_embeddings = model.encode(questions, convert_to_tensor=True)
        scores = util.cos_sim(query_embedding, passage_embeddings)[0].tolist()
        ranked = sorted(
            zip(few_shot_db, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [_normalize_few_shot_entry(entry) for entry, _score in ranked[:top_k]]
    except Exception as exc:
        log.warning("Few-shot similarity fallback failed: %s", exc)
        return []


def select_few_shots(
    retained_chain: list[dict[str, Any]],
    question: str,
) -> list[dict[str, str]]:
    """
    Select up to 2 few-shot examples adapted to the current question.

    Returns a list of dicts with keys: id, few_shot_type, question, sparql, answer.
    Never raises.
    """
    try:
        detected_type = _detect_type_from_chain(retained_chain)
        selected: list[dict[str, str]] = []

        if detected_type:
            typed_entries = [
                _normalize_few_shot_entry(entry)
                for entry in FEW_SHOT_DB
                if str(entry.get("few_shot_type", "")) == detected_type
            ]
            if len(typed_entries) >= 2:
                log.info("few_shot_strategy=pattern_match type=%s", detected_type)
                return typed_entries[:2]
            if len(typed_entries) == 1:
                selected = typed_entries[:1]
                excluded_ids = {selected[0]["id"]}
                remaining_db = [
                    entry for entry in FEW_SHOT_DB if str(entry.get("id", "")) not in excluded_ids
                ]
                selected.extend(
                    _fallback_similarity(
                        question=question,
                        few_shot_db=remaining_db,
                        top_k=1,
                    )
                )
                log.info("few_shot_strategy=pattern_match type=%s", detected_type)
                return selected[:2]

        selected = _fallback_similarity(question=question, few_shot_db=FEW_SHOT_DB, top_k=2)
        log.info("few_shot_strategy=similarity")
        return selected[:2]
    except Exception as exc:
        log.warning("Few-shot selection failed: %s", exc)
        return []


def format_few_shots_for_prompt(few_shots: list[dict[str, str]]) -> str:
    """
    Format the selected few-shot examples into a string block for injection
    into the SYSTEM prompt.
    """
    if not few_shots:
        return ""

    blocks: list[str] = ["FEW-SHOT EXAMPLES", "-----------------"]
    for index, example in enumerate(few_shots[:2], start=1):
        blocks.extend(
            [
                f"[Example {index}]",
                f"Question: {example.get('question', '')}",
                "SPARQL:",
                f"{example.get('sparql', '')}",
                f"Expected answer: {example.get('answer', '')}",
                "",
            ]
        )
    blocks.append("END OF EXAMPLES")
    return "\n".join(blocks)


def build_system_prompt_multihop() -> str:
    """Build the static multi-hop SPARQL system prompt (no dynamic sections)."""
    role_line = (
        "You are a SPARQL query generator for a COVID-19 ontology.\n"
        "Generate exactly one valid SPARQL SELECT query that answers a "
        "multi-hop question by chaining all traversal steps.\n\n"
    )
    return (
        role_line
        + _ONTOLOGY_OVERVIEW
        + "\n\n"
        + _OUTCOME_TEST_FILTER_RULE
        + "\n\n"
        + _GENERATION_RULES_SHARED
        + "\n\n"
        + _MULTI_HOP_SPECIFIC_RULES
    )


def _build_schema_descriptions(retained_chain: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for hop in retained_chain:
        property_label = hop.get("property_label")
        property_uri = hop.get("property_uri") or hop.get("property")
        property_comment = hop.get("property_comment")
        domain = hop.get("domain")
        range_ = hop.get("range")
        if not any([property_label, property_comment, domain, range_]):
            continue
        label_text = str(property_label or "").strip()
        uri_text = str(property_uri or "").strip()
        blocks.append(f"Property: {label_text} <{uri_text}>")
        if property_comment:
            blocks.append(f"  Comment: {property_comment}")
        if domain:
            blocks.append(f"  Domain:  {domain}")
        if range_:
            blocks.append(f"  Range:   {range_}")
        blocks.append("")

    if not blocks:
        return ""
    return "SCHEMA DESCRIPTIONS\n-------------------\n" + "\n".join(blocks).rstrip()


def _build_context_json_multihop(
    prefixes: dict[str, str],
    anchor_entity: dict[str, Any],
    n_hops: int,
    tail_node_type: str,
    retained_chain: list[dict[str, Any]],
    type_constraints: list[dict[str, Any]] | None = None,
) -> str:
    """Serialize multi-hop SPARQL user-prompt context (includes top3_candidates per hop when present)."""
    anchor_uri = str(anchor_entity.get("uri", "")).strip()
    anchor_payload: dict[str, Any] = {
        "uri": anchor_uri,
        "label": str(anchor_entity.get("label", "")),
    }
    if anchor_uri == "?target":
        anchor_payload["node_type"] = "variable"
    else:
        nt = anchor_entity.get("node_type")
        if nt is not None and str(nt).strip():
            anchor_payload["node_type"] = str(nt).strip()
    context_payload: dict[str, Any] = {
        "prefixes": prefixes,
        "anchor_entity": anchor_payload,
        "n_hops": n_hops,
        "tail_node_type": tail_node_type,
        "retained_chain": retained_chain,
    }
    if type_constraints:
        context_payload["type_constraints"] = type_constraints
    return json.dumps(context_payload, ensure_ascii=False, indent=2)


def _build_chain_for_prompt(retained_chain: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append(
        "Per hop: the lines below list rank-1 (default) using URIs only. "
        "If top3_candidates is present, you may substitute that hop's predicate with any "
        "property_uri from that list when it better matches the full question (see MULTI-HOP rules)."
    )
    lines.append("")
    for hop in retained_chain:
        hop_number = hop.get("hop", "")
        head = hop.get("head", "")
        property_uri = hop.get("property_uri", "")
        tail = hop.get("tail", "")
        direction = hop.get("direction", "")
        lines.append(f"Hop {hop_number} (rank-1 path):")
        lines.append(f"  head URI      : {head}")
        lines.append(f"  property URI  : {property_uri}")
        lines.append(f"  tail          : {tail}")
        lines.append(f"  direction     : {direction}")
        if str(direction).strip().lower() == "incoming":
            lines.append(
                '  NOTE: triple was incoming in the KG — inverted here for clarity; '
                "use subject → predicate → object as shown"
            )
        top3 = hop.get("top3_candidates") or []
        if top3:
            lines.append(f"  top3_candidates (hop {hop_number}, same hop index — allowed predicate swaps):")
            for alt in top3:
                lines.append(
                    f"    rank={alt.get('rank')} | CE_score={alt.get('cross_encoder_score')} | "
                    f"property_uri={alt.get('property_uri')} | tail={alt.get('tail')} | direction={alt.get('direction')}"
                )
        lines.append("")
    return "\n".join(lines).rstrip()


def build_user_prompt_multihop(
    question: str,
    retained_chain: list[dict[str, Any]],
    anchor_entity: dict[str, Any],
    tail_node_type: str,
    n_hops: int,
    prefixes: dict[str, str],
    extracted_literals: list[dict] | None = None,
    type_constraints: list[dict[str, Any]] | None = None,
    selected_bundle_names: list[str] | None = None,
) -> str:
    """Build the multi-hop SPARQL user prompt with JSON context and chain walkthrough."""
    type_constraints = type_constraints or []
    prompt_chain = _clean_chain_for_prompt(retained_chain)
    context_json = _build_context_json_multihop(
        prefixes=prefixes,
        anchor_entity=anchor_entity,
        n_hops=len(prompt_chain),
        tail_node_type=tail_node_type,
        retained_chain=prompt_chain,
        type_constraints=type_constraints,
    )
    chain_walkthrough = _build_chain_for_prompt(prompt_chain) if prompt_chain else ""
    schema_descriptions = _build_schema_descriptions(prompt_chain)

    prompt_parts = [
        "Generate a SPARQL SELECT query for the multi-hop question below "
        "using ONLY the context provided.\n",
        "CONTEXT (JSON):",
        "```json",
        context_json,
        "```\n",
    ]
    if type_constraints:
        prompt_parts.append("TYPE CONSTRAINTS:")
        for tc in type_constraints:
            class_uri = tc.get("class_uri", "")
            class_label = tc.get("class_label", "")
            constraint_kind = str(tc.get("constraint_kind", "inferred_class")).strip()
            if constraint_kind == "health_state":
                prompt_parts.append(
                    f"  - HEALTH STATE constraint (DIRECT path): use\n"
                    f"      ?target covid:hasState ?stateVar .\n"
                    f"      ?stateVar a <{class_uri}> .\n"
                    f"    Optional outcome: ?stateVar covid:hasOutcomeTest ?outcome .\n"
                    f"    For date-constrained questions use REIFIED path instead:\n"
                    f"      ?manif change:manifestationOf ?target .\n"
                    f"      ?manif covid:hasState ?stateVar .\n"
                    f"      ?manif change:existsAt ?instant .\n"
                    f"    ({class_label})"
                )
            else:
                prompt_parts.append(
                    f"  - CLASS constraint: use\n"
                    f"      ?target a <{class_uri}> .\n"
                    f"    ({class_label})"
                )
        prompt_parts.append("")
    if prompt_chain:
        prompt_parts.extend(
            [
                "CHAIN WALKTHROUGH:",
                chain_walkthrough,
            ]
        )
    elif type_constraints:
        prompt_parts.append(
            "CHAIN WALKTHROUGH: (no path hops — use TYPE CONSTRAINTS above only)"
        )
    if schema_descriptions:
        prompt_parts.extend(["", schema_descriptions])
    prompt_parts.extend(
        [
            "",
            "QUESTION:",
            question,
            "",
        ]
    )
    reification_section = build_reification_patterns(selected_bundle_names or [])
    if reification_section:
        prompt_parts.extend([reification_section, ""])
    prompt_parts.extend(
        [
            "INSTRUCTION:",
            "Generate a SPARQL SELECT query to answer the question above.",
            "CRITICAL RULES — follow exactly:",
            "1. If context.anchor_entity.node_type is \"class\", begin with",
            "   ``?subject a <context.anchor_entity.uri> .`` and use ?subject as the subject of",
            "   the first hop; otherwise use the EXACT URI in context.anchor_entity.uri as the",
            "   subject of the first triple pattern — never reconstruct it from the question text.",
            "2. For each hop i, predicates must be property URIs from hop i's property_uri",
            "   OR from hop i's top3_candidates[].property_uri (same hop index in JSON).",
            "   Never use a predicate not in that union; never invent URIs.",
            (
                f"3. Chain ALL {len(prompt_chain)} hops into a single SPARQL query."
                if prompt_chain else
                "3. If no CHAIN WALKTHROUGH hops are provided, build the traversal "
                "using the TYPE CONSTRAINTS and any Active Reification Patterns above. "
                "Follow the SPARQL traversal snippet from the matching pattern exactly."
            ),
            "4. Use unique variable names per sub-question to avoid collisions.",
            "   Instance anchors may appear as fixed subject URIs in the first triple",
            "   of their sub-question. Never hardcode any other URI in the query body.",
            "5. Project the final answer according to context.tail_node_type:",
            '     "literal"  → project directly as ?answer',
            '     "instance" → add rdfs:label triple, project label as ?answer',
            '     "class"    → project URI as ?answer',
            "6. Emit PREFIX declarations for every namespace used in the query.",
            "7. Return ONLY the SPARQL query — no explanation, no markdown fences.",
        ]
    )
    if ENABLE_FEWSHOT:
        few_shots_block = format_few_shots_for_prompt(select_few_shots(retained_chain, question))
        if few_shots_block:
            prompt_parts.extend(["", few_shots_block])
    append_city_filter_prompt_parts(prompt_parts, extracted_literals)
    # Fix 4 (generation fixes v1, KGQA_GENERATION_FIXES=1): ASK for a yes/no question. No-op when the flag is off.
    from sparql_guard import append_boolean_prompt_parts

    append_boolean_prompt_parts(prompt_parts, question)
    return "\n".join(prompt_parts)


def _is_uri(value: str) -> bool:
    cleaned = str(value or "").strip()
    return cleaned.startswith("http://") or cleaned.startswith("https://")


def _collect_chain_uris(retained_chain: list[dict[str, Any]], entities: list[dict[str, Any]]) -> list[str]:
    uris: list[str] = []
    for hop in retained_chain:
        for key in ("head", "property_uri", "tail"):
            value = str(hop.get(key, "")).strip()
            if value and _is_uri(value):
                uris.append(value)
        for alt in hop.get("top3_candidates") or []:
            ap = str(alt.get("property_uri", "")).strip()
            if ap and _is_uri(ap):
                uris.append(ap)
            tv = str(alt.get("tail", "")).strip()
            if tv and _is_uri(tv):
                uris.append(tv)
    for entity in entities:
        value = str(entity.get("uri", "")).strip()
        if value and _is_uri(value):
            uris.append(value)
    return uris


def extract_prefixes_from_chain(retained_chain: list[dict[str, Any]]) -> dict[str, str]:
    """Extract SPARQL prefixes from retained-chain head, property URIs, and top3 candidates."""
    uris: list[str] = []
    for hop in retained_chain:
        pu = str(hop.get("property_uri", "")).strip()
        if pu:
            uris.append(pu)
        hu = str(hop.get("head", "")).strip()
        if hu:
            uris.append(hu)
        for alt in hop.get("top3_candidates") or []:
            ap = str(alt.get("property_uri", "")).strip()
            if ap:
                uris.append(ap)
    return extract_prefixes([u for u in uris if u])


def build_prompt_multihop(
    question: str,
    question_type: str,
    retained_chain: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    tail_node_type: str,
    extracted_literals: list[dict] | None = None,
    type_constraints: list[dict[str, Any]] | None = None,
    selected_bundle_names: list[str] | None = None,
    last_traversal_var: str | None = None,
) -> dict[str, str]:
    """Build system and user prompts for multi-hop SPARQL generation."""
    if question_type == "multi_hop_count":
        raise NotImplementedError("COUNT multi-hop handled by separate pipeline")
    type_constraints = type_constraints or []
    if not retained_chain and not type_constraints:
        raise ValueError("retained_chain and type_constraints are both empty")

    n_hops = len(retained_chain)
    chain_uris = _collect_chain_uris(retained_chain, entities)
    for tc in type_constraints:
        class_uri = str(tc.get("class_uri", "")).strip()
        if class_uri and _is_uri(class_uri):
            chain_uris.append(class_uri)
    prefixes = extract_prefixes(chain_uris)
    graph = _prompt_ontology_graph()
    head = str(retained_chain[0].get("head", "") or "").strip() if retained_chain else ""
    label0 = str(entities[0].get("label", "")) if entities else ""

    agg = _class_uri_for_superlative_aggregation(question, entities, graph)
    if agg is not None:
        anchor_entity = {
            "uri": agg[0],
            "label": agg[1],
            "node_type": "class",
        }
    elif type_constraints and not head:
        first_tc = type_constraints[0]
        anchor_entity = {
            "uri": str(first_tc.get("class_uri", "")),
            "label": str(first_tc.get("class_label", "")),
            "node_type": "class",
        }
    elif head:
        head_ref = rdflib.URIRef(head)
        anchor_entity = {
            "uri": head,
            "label": label0,
            "node_type": classify_node(head_ref, graph),
        }
    else:
        anchor_entity = {"uri": "", "label": label0, "node_type": "instance"}
    system_prompt = build_system_prompt_multihop()
    user_prompt = build_user_prompt_multihop(
        question=question,
        retained_chain=retained_chain,
        anchor_entity=anchor_entity,
        tail_node_type=tail_node_type,
        n_hops=n_hops,
        prefixes=prefixes,
        extracted_literals=extracted_literals,
        type_constraints=type_constraints,
        selected_bundle_names=selected_bundle_names,
    )
    return {"system": system_prompt, "user": user_prompt}


def correct_sparql_multihop(
    question: str,
    failed_sparql: str,
    error_message: str,
    retained_chain: list[dict[str, Any]],
    prefixes: dict[str, str],
) -> str:
    """Request a corrected multi-hop SPARQL query after execution failure."""
    allowed_set: list[str] = []
    seen: set[str] = set()
    for hop in retained_chain:
        for p in [str(hop.get("property_uri", "")).strip()]:
            if p and p not in seen:
                seen.add(p)
                allowed_set.append(p)
        for alt in hop.get("top3_candidates") or []:
            ap = str(alt.get("property_uri", "")).strip()
            if ap and ap not in seen:
                seen.add(ap)
                allowed_set.append(ap)
    allowed_properties = "\n".join(allowed_set)
    anchor_uri = str(retained_chain[0].get("head", "")).strip() if retained_chain else ""
    system_prompt = (
        "You are a SPARQL correction expert for a COVID-19 ontology.\n"
        "Fix the query below so it executes correctly.\n"
        "Use ONLY the property URIs listed in ALLOWED PROPERTIES.\n"
        "Common errors to check: wrong direction (subject/object swapped),\n"
        "missing PREFIX, wrong variable name, hardcoded intermediate URI."
    )
    user_prompt = (
        f"ORIGINAL QUESTION: {question}\n\n"
        f"FAILED SPARQL:\n{failed_sparql}\n\n"
        f"ERROR:\n{error_message}\n\n"
        "ALLOWED PROPERTIES (from retained chain):\n"
        f"{allowed_properties}\n\n"
        f"ANCHOR URI: {anchor_uri}\n\n"
        "PREFIXES:\n"
        f"{uris_to_prefix_block(prefixes)}\n\n"
        "Return ONLY the corrected SPARQL query."
    )
    return generate_sparql(system_prompt=system_prompt, user_prompt=user_prompt)


def fallback_from_chain(
    question: str,
    retained_chain: list[dict[str, Any]],
) -> str:
    """Produce a natural-language answer using only retained-chain verbalizations."""
    path_lines = "\n".join(
        f"  Step {hop.get('hop', '')}: {hop.get('verbalization', '')}"
        for hop in retained_chain
    )
    system_prompt = (
        "You are answering a question about COVID-19 data.\n"
        "You have access ONLY to the traversal path extracted from the\n"
        "knowledge graph. Do not use any external knowledge.\n"
        "Answer concisely in one sentence based solely on the path provided."
    )
    user_prompt = (
        f"QUESTION: {question}\n\n"
        "KNOWLEDGE GRAPH PATH:\n"
        f"{path_lines}\n\n"
        "Based on this path, what is the answer to the question?\n"
        "Answer in one sentence. If the path does not contain enough\n"
        "information to answer, say so explicitly."
    )
    client = _get_openai_client()
    try:
        response = client.chat.completions.create(
            model=_default_chat_model(),
            temperature=0.3,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except Exception as exc:
        log.warning("Multi-hop fallback_from_chain failed: %s", exc)
        return ""

    return (response.choices[0].message.content if response.choices else "") or ""


def run_sparql_pipeline_multihop(
    question: str,
    prompt_package: dict[str, str],
    retained_chain: list[dict[str, Any]],
    prefixes: dict[str, str],
    graph: rdflib.Graph,
) -> dict[str, Any]:
    """Run multi-hop SPARQL generation, execution, correction, and fallback."""
    sparql = generate_sparql(
        system_prompt=str(prompt_package.get("system", "")),
        user_prompt=str(prompt_package.get("user", "")),
    )
    success, results, error = execute_sparql(sparql, graph, known_prefixes=prefixes)
    if success:
        # Generation fixes v1 (flag KGQA_GENERATION_FIXES=1): grounding check and one correction round for an
        # empty result; an empty result stays empty (no fallback). No-op when the flag is off.
        from sparql_guard import check_and_correct

        sparql, results, was_corrected, _guard = check_and_correct(sparql, results, prompt_package, graph, prefixes)
        return {
            "status": "corrected" if was_corrected else "success",
            "sparql": sparql,
            "answer": results,
            "fallback_text": None,
        }

    corrected = correct_sparql_multihop(
        question=question,
        failed_sparql=sparql,
        error_message=error,
        retained_chain=retained_chain,
        prefixes=prefixes,
    )
    success2, results2, error2 = execute_sparql(corrected, graph, known_prefixes=prefixes)
    if success2:
        return {
            "status": "corrected",
            "sparql": corrected,
            "answer": results2,
            "fallback_text": None,
        }

    _ = error2
    fallback_text = fallback_from_chain(question=question, retained_chain=retained_chain)
    return {
        "status": "fallback",
        "sparql": None,
        "answer": None,
        "fallback_text": fallback_text,
    }


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root_dir = Path(__file__).resolve().parent.parent
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))

    vaccination_chain = [
        {
            "hop": 1,
            "head": "http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2",
            "property_uri": "http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated",
            "tail": "http://ontology.eil.utoronto.ca/icity/COVID#vaccination_1",
            "direction": "outgoing",
            "verbalization": "person imane idrissi 2 has been vaccinated",
        },
        {
            "hop": 2,
            "head": "http://ontology.eil.utoronto.ca/icity/COVID#vaccination_1",
            "property_uri": "http://ontology.eil.utoronto.ca/icity/Activity/beginOf",
            "tail": "http://ontology.eil.utoronto.ca/icity/Activity/time_1",
            "direction": "outgoing",
            "verbalization": "vaccination begins at time_1",
        },
        {
            "hop": 3,
            "head": "http://ontology.eil.utoronto.ca/icity/Activity/time_1",
            "property_uri": "http://www.w3.org/2006/time#inXSDDate",
            "tail": "2020-12-30",
            "direction": "outgoing",
            "verbalization": "time_1 has XSD date",
        },
    ]
    vaccination_question = "What is the date on which Imane Idrissi received her COVID-19 vaccination?"
    vaccination_examples = select_few_shots(vaccination_chain, vaccination_question)
    print("Pattern-match few-shots:")
    print(vaccination_examples)
    print()
    print(format_few_shots_for_prompt(vaccination_examples))
    vaccination_prompts = build_prompt_multihop(
        question=vaccination_question,
        question_type="multi_hop",
        retained_chain=vaccination_chain,
        entities=[{"label": "imane idrissi 2", "uri": vaccination_chain[0]["head"]}],
        tail_node_type="literal",
    )
    print()
    print("SYSTEM PROMPT:")
    print(vaccination_prompts["system"])
    print()
    print("USER PROMPT:")
    print(vaccination_prompts["user"])

    unknown_chain = [
        {
            "hop": 1,
            "head": "http://example.org/person_1",
            "property_uri": "http://example.org/unknownPropertyAlpha",
            "tail": "http://example.org/node_1",
            "direction": "outgoing",
            "verbalization": "person_1 unknownPropertyAlpha node_1",
        },
        {
            "hop": 2,
            "head": "http://example.org/node_1",
            "property_uri": "http://example.org/unknownPropertyBeta",
            "tail": "http://example.org/node_2",
            "direction": "incoming",
            "verbalization": "node_2 unknownPropertyBeta node_1",
        },
    ]
    unknown_question = "What is the postal code of the household linked to person Nora Idrissi?"
    unknown_examples = select_few_shots(unknown_chain, unknown_question)
    print()
    print("Similarity-fallback few-shots:")
    print(unknown_examples)
    print()
    print(format_few_shots_for_prompt(unknown_examples))
