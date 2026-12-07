"""
prompt_builder.py

Builds LLM prompts for all KGQA pipeline types.

Routing note (updated):
  Temporal reification patterns (beginOf → inXSDDate chains) have been
  removed from build_prompt_single_hop() as of this update.
  Temporal questions are now routed to the multi-hop pipeline by
  question_type_detector.py before reaching this module.
  The single-hop prompt handles only non-temporal lookup and boolean
  questions.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

import city_fixes as _city_fixes

try:
    from entity_extractor_linker import EntityLinkingResult
except ImportError:
    @dataclass
    class EntityLinkingResult:
        """Fallback dataclass used when project import is unavailable."""

        status: str
        anchor_entity: dict[str, Any]
        other_entities: list[dict[str, Any]]
        filter_values: list[dict[str, Any]] | None = None


try:
    from schema_retrieval.schema_retriever import SchemaCandidate
except ImportError:
    try:
        from schema_retriever import SchemaCandidate
    except ImportError:
        @dataclass
        class SchemaCandidate:
            """Fallback dataclass used when project import is unavailable."""

            uri: str
            label: str
            item_type: str
            enrichment: dict[str, Any]
            comment: str = ""


class PipelineStopException(Exception):
    """Raised when the KGQA pipeline must be stopped early."""


_CITY_LITERAL_URIS = frozenset({
    "http://ontology.eil.utoronto.ca/icity/COVID#Casablanca",
    "http://ontology.eil.utoronto.ca/icity/COVID#Rabat",
    "http://ontology.eil.utoronto.ca/icity/COVID#Tangier",
    "http://ontology.eil.utoronto.ca/icity/COVID#Morocco",
})

CITY_FILTER_PATTERN = (
    "CITY FILTER — when the question filters by city, "
    "you MUST use this exact 3-hop chain:\n"
    "  ?target <ihouse:isMemberOfHousehold> ?h1 .\n"
    "  ?h1 <icontact:hasAddress> ?h2 .\n"
    "  ?h2 <icontact:hasCity> <city_uri> .\n"
    "Replace <city_uri> with the exact URI of the city literal.\n"
    "NEVER use a direct predicate between ?target and the city.\n"
    "NEVER use hasCity or hasAddress directly on ?target."
)


def _has_city_literal(extracted_literals: list[dict]) -> tuple[bool, str]:
    """Returns (True, city_uri) if a city literal is present."""
    for lit in extracted_literals or []:
        uri = str(lit.get("uri", "")).strip()
        if uri in _CITY_LITERAL_URIS:
            return True, uri
    return False, ""


def append_city_filter_prompt_parts(
    prompt_parts: list[str],
    extracted_literals: list[dict] | None,
) -> None:
    """Append city filter instructions when a geographic city literal is linked."""
    city_fixes = _city_fixes

    if city_fixes.city_fixes_enabled():
        # City fixes C5 + C6 (KGQA_CITY_FIXES=1): full IRIs; a country gets hasCountry, never hasCity.
        place_uri = city_fixes.place_uri_of(extracted_literals or [])
        if place_uri:
            prompt_parts.extend(["", city_fixes.place_filter_pattern(place_uri)])
        return
    has_city, city_uri = _has_city_literal(extracted_literals or [])
    if not has_city:
        return
    prompt_parts.extend(
        [
            "",
            CITY_FILTER_PATTERN.replace("<city_uri>", f"<{city_uri}>"),
        ]
    )


_COUNT_TEMPLATE_A = """SELECT (COUNT(DISTINCT ?x) AS ?count)
WHERE {
    <ANCHOR_URI> <PROPERTY_URI> ?x .
}"""

_COUNT_TEMPLATE_B = """SELECT (COUNT(DISTINCT ?x) AS ?count)
WHERE {
    ?x rdf:type <CLASS_URI> .
    ?x <PROPERTY_URI> <ANCHOR_URI> .
}"""


# =====================================================================
# SHARED PROMPT BLOCKS (used by single_hop and single_hop_count)
# =====================================================================

_ONTOLOGY_OVERVIEW = """ONTOLOGY OVERVIEW

This ontology tracks individuals' health status with respect to COVID-19. It is built on top of CODO (COVID-19 Ontology) and the Household Ontology. It models:
- People (identity vs. temporal manifestations of their state)
- COVID tests, their results and dates
- Vaccinations (doses, vaccines, dates)
- Health states (Infected, NonInfected, Recovered, with subclasses)
- Contacts between people (used to derive SuperSpreaders, ResistantPersons, PersonAtRisk)
- Households and addresses
- Demographic information (age, sex, birth date)

TOP-LEVEL CLASSES (role only)
- person:Person — a temporal instance of a person
- person:PersonPD — the stable identity of a person (used for persistence across states)
- covid:PersonHealthStateCovid — a temporal manifestation of a person with their COVID state
- covid:HealthStateCovid — COVID health state (parent of InfectedState, NonInfectedState, RecoveredState and their subclasses)
- covid:CovidTest — a screening test
- covid:Vaccination — a vaccination event
- covid:ContactPerson — a contact event between two people
- gci-shelters-owl:Household — a household
- icontact-owl:Address — a postal address
- covid:SeniorPerson, covid:PersonAtRisk, covid:SuperSpreader, covid:ResistantPersonCovid, covid:BreakthroughInfectionPerson — derived subclasses of Person"""


_REIFICATION_PATTERNS = """REIFICATION PATTERNS (CRUCIAL)

The KG uses intermediate nodes for many concepts. Even questions that look single-hop in natural language often require multi-hop traversal in SPARQL. Always prefer SPARQL property paths (p1/p2) over chained triple patterns when applicable.

1. Date of an event (test, vaccination, contact):
   ?event activity:beginOf/time:inXSDDate ?date

2. Numerical age of a person:
   ?person person:hasAge ?dur . ?dur icity-household:hasValue/iso21972:hasNumericalValue ?age

3. Birth date of a person:
   ?person schema1:birthDate/time:inXSDDate ?bdate

4. Address of a person (always via household):
   ?person icity-household:isMemberOfHousehold/icontact-owl:hasAddress ?addr
   then: ?addr icontact-owl:hasStreet|icontact-owl:hasPostalCode|icontact-owl:hasBuilding|icontact-owl:hasCity ?value

5. Stable identity vs. temporal manifestation:
   ?phs change:manifestationOf ?personPD
   Use this when the question concerns identity-level information (PersonID, birth date) starting from a state instance, or vice versa.

6. Health state of a person — TWO parallel access patterns:
   (A) DIRECT (simple state/outcome, no date):
       ?person covid:hasState ?state .
       Optional outcome: ?state covid:hasOutcomeTest ?outcome .
       Use rdfs:subClassOf* if the question implies all subclasses of a state.
   (B) REIFIED (temporal, with date):
       ?manif change:manifestationOf ?person .
       ?manif covid:hasState ?state .
       ?manif change:existsAt/time:inXSDDate ?date .

7. State existence at a date (REIFIED path only):
   ?phs change:manifestationOf ?person . ?phs change:existsAt/time:inXSDDate ?date"""


_GENERATION_RULES_SHARED = """GENERATION RULES
- A natural-language question that looks single-hop may require a SPARQL property path of length 2 or 3 because of intermediate nodes (see Active Reification Patterns in the user prompt when present). This is normal and expected.
- Prefer SPARQL property paths (p1/p2) over chained triple patterns when traversing reification chains.
- Use ONLY the URIs and prefixes provided in the JSON context — never invent or reconstruct URIs.
- Output the SPARQL query ONLY: no explanation, no markdown fences, no comments.

== FILTER VALUE RULE ==
The "filter_values" field contains named individuals that must be used
as URI objects of their associated property.
For each item in filter_values:
  - Use item["uri"] as the object of item["property"] in the WHERE clause
  - NEVER quote the URI as a string
  - NEVER invent a different property name
Example: {"surface":"female","uri":"person:female","property":"person:hasSex"}
→ generates: ?x person:hasSex person:female ."""


def _strip_uri_wrappers(uri: str) -> str:
    """Remove surrounding angle brackets from a URI if present."""
    value = (uri or "").strip()
    if value.startswith("<") and value.endswith(">"):
        return value[1:-1].strip()
    return value


def _namespace_of(uri: str) -> str:
    """Return URI namespace ending with '#' or '/'."""
    clean = _strip_uri_wrappers(uri)
    if not clean:
        return ""
    hash_idx = clean.rfind("#")
    slash_idx = clean.rfind("/")
    cut = max(hash_idx, slash_idx)
    if cut == -1:
        return clean
    return clean[: cut + 1]


def _alias_from_namespace(namespace: str) -> str:
    """Build a short alias from namespace path segment preceding final separator."""
    ns = namespace.rstrip("#/")
    if not ns:
        return ""
    segment = ns.rsplit("/", maxsplit=1)[-1].rsplit("#", maxsplit=1)[-1].strip().lower()
    segment = re.sub(r"[^a-z0-9_]", "", segment)
    segment = re.sub(r"^[^a-z]+", "", segment)
    return segment[:10]


_W3C_RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_W3C_RDFS_NS = "http://www.w3.org/2000/01/rdf-schema#"


def ensure_w3c_prefixes(prefixes: dict[str, str]) -> dict[str, str]:
    """Ensure fundamental W3C rdf: and rdfs: prefixes are always present."""
    merged = dict(prefixes)
    if "rdf" not in merged:
        merged["rdf"] = _W3C_RDF_NS
    if "rdfs" not in merged:
        merged["rdfs"] = _W3C_RDFS_NS
    return merged


def extract_prefixes(uris: list[str]) -> dict[str, str]:
    """Extract SPARQL prefixes from a URI list by namespace grouping."""
    from sparql_postprocess import is_valid_prefix_uri

    namespaces: list[str] = []
    seen = set()
    for uri in uris:
        ns = _namespace_of(uri)
        if ns and ns not in seen:
            seen.add(ns)
            namespaces.append(ns)

    prefixes: dict[str, str] = {}
    next_fallback = 0
    for namespace in namespaces:
        ns_str = str(namespace).strip()
        if not is_valid_prefix_uri(ns_str):
            continue
        alias = _alias_from_namespace(namespace)
        if not alias or alias in prefixes:
            while f"p{next_fallback}" in prefixes:
                next_fallback += 1
            alias = f"p{next_fallback}"
            next_fallback += 1
        prefixes[alias] = ns_str
    return ensure_w3c_prefixes(prefixes)


def uris_to_prefix_block(prefixes: dict[str, str]) -> str:
    """Format a prefix mapping as SPARQL PREFIX declarations."""
    return "\n".join(f"PREFIX {alias}: <{namespace}>" for alias, namespace in prefixes.items())


def select_count_template(anchor_uri: str, schema_candidates: list[SchemaCandidate]) -> str:
    """Return the single lightweight COUNT skeleton (domain/range detection unused)."""
    return (
        "SELECT (COUNT(DISTINCT ?x) AS ?count)\n"
        "WHERE {\n"
        "    -- write minimum triple patterns here --\n"
        "}"
    )


def _format_other_entities(other_entities: list[dict[str, Any]]) -> str:
    """Format the optional 'Other entities' section."""
    if not other_entities:
        return ""
    lines = ["## Other entities"]
    for entity in other_entities:
        lines.append(f"URI: {entity.get('uri', '')}  Label: {entity.get('label', '')}")
    return "\n".join(lines)


def _format_schema_candidates(schema_candidates: list[SchemaCandidate]) -> str:
    """Format top schema candidates with optional domain/range rows."""
    lines = ["## Schema candidates"]
    for candidate in schema_candidates[:5]:
        lines.append(
            f"URI: {candidate.uri} | Type: {candidate.item_type} | Label: {candidate.label}"
        )
        comment = getattr(candidate, "comment", "") or ""
        if str(comment).strip():
            lines.append(f"  comment: {comment}")
        enrichment = candidate.enrichment if isinstance(candidate.enrichment, dict) else {}
        if candidate.item_type == "property":
            domain = enrichment.get("domain") or []
            range_ = enrichment.get("range") or []
            if domain and isinstance(domain[0], dict):
                lines.append(f"  domain: {domain[0].get('uri', '')}")
            if range_ and isinstance(range_[0], dict):
                lines.append(f"  range: {range_[0].get('uri', '')}")
    return "\n".join(lines)


def _build_context_json(
    entity_result: EntityLinkingResult,
    schema_candidates: list[SchemaCandidate],
    triples: list[str],
    prefixes: dict[str, str],
    count_template: str | None = None,
) -> str:
    """Serialize the dynamic context as a JSON object for the user prompt.

    Mirrors the information previously rendered as markdown sections
    (## Prefixes, ## Anchor entity, ## Other entities, ## Schema candidates,
    ## Retrieved triples, ## COUNT template), but as structured JSON.
    """
    schema_payload: list[dict[str, Any]] = []
    for candidate in schema_candidates[:5]:
        item: dict[str, Any] = {
            "uri": candidate.uri,
            "label": candidate.label,
            "type": candidate.item_type,
        }
        comment = getattr(candidate, "comment", "") or ""
        if str(comment).strip():
            item["comment"] = str(comment).strip()
        enrichment = candidate.enrichment if isinstance(candidate.enrichment, dict) else {}
        if candidate.item_type == "property":
            domain = enrichment.get("domain") or []
            range_ = enrichment.get("range") or []
            if domain and isinstance(domain[0], dict) and domain[0].get("uri"):
                item["domain"] = domain[0].get("uri", "")
            if range_ and isinstance(range_[0], dict) and range_[0].get("uri"):
                item["range"] = range_[0].get("uri", "")
        schema_payload.append(item)

    triples_payload: list[list[str]] = []
    for triple in triples:
        uris = _extract_uris_from_triple(triple)
        if len(uris) >= 3:
            triples_payload.append([uris[0], uris[1], uris[2]])
        else:
            # Fallback: keep original string as a single-element list to preserve information
            triples_payload.append([triple])

    other_entities_payload = [
        {"uri": e.get("uri", ""), "label": e.get("label", "")}
        for e in entity_result.other_entities
    ]

    filter_values_payload = [
        {
            "surface": fv.get("surface", ""),
            "uri": fv.get("uri", ""),
            # city fix C4 (KGQA_CITY_FIXES=1): graph property of a place; unchanged when the flag is off
            "property": _city_fixes.fix_filter_value_property(fv.get("uri", ""), fv.get("property", ""),
                                                               fv.get("filter_role", "")),
            **({"filter_role": fv["filter_role"]} if fv.get("filter_role") else {}),
        }
        for fv in (entity_result.filter_values or [])
        if isinstance(fv, dict)
    ]

    context: dict[str, Any] = {
        "prefixes": prefixes,
        "anchor_entity": {
            "uri": entity_result.anchor_entity.get("uri", ""),
            "label": entity_result.anchor_entity.get("label", ""),
        },
        "other_entities": other_entities_payload,
        "filter_values": filter_values_payload,
        "schema_candidates": schema_payload,
        "triples": triples_payload,
    }
    if count_template is not None:
        context["count_template"] = count_template

    return json.dumps(context, ensure_ascii=False, indent=2)


def build_prompt_single_hop(
    question: str,
    entity_result: EntityLinkingResult,
    schema_candidates: list[SchemaCandidate],
    triples: list[str],
    prefixes: dict[str, str],
    extracted_literals: list[dict] | None = None,
) -> dict[str, str]:
    """Build system and user prompts for single-hop SELECT query generation."""
    # REIFICATION PATTERNS REMOVED — routed to multi-hop pipeline
    # Temporal questions (when, what date, on what date...) are now
    # detected and rerouted by question_type_detector.py before reaching
    # this prompt. These patterns are no longer needed here.
    # Kept as reference for ablation testing:
    #   Event dates:  ?entity → activity:beginOf → time:inXSDDate
    #   Birth date:   ?entity → schema:birthDate → time:inXSDDate
    #   Vaccination:  ?entity → covid:hasBeenVaccinated → activity:beginOf → time:inXSDDate
    #   COVID test:   ?entity → covid:hasCovidTest → activity:beginOf → time:inXSDDate
    system_prompt = (
        "You are a SPARQL query generator for a COVID-19 ontology.\n"
        "Generate exactly one valid SPARQL SELECT query that retrieves a value "
        "(date, label, address field, postal code, building number, sex, etc.) for a single-hop question.\n\n"
        f"{_ONTOLOGY_OVERVIEW}\n\n"
        f"{_GENERATION_RULES_SHARED}\n\n"
        "ADDITIONAL RULES (SELECT)\n"
        "- Use a `SELECT DISTINCT ?var WHERE { ... }` shape, where ?var is the variable bound to the requested value.\n"
        "- Always include and use the PREFIX declarations provided in the `prefixes` field of the JSON context."
    )

    context_json = _build_context_json(
        entity_result=entity_result,
        schema_candidates=schema_candidates,
        triples=triples,
        prefixes=prefixes,
    )

    prompt_parts = [
        "Generate a SPARQL SELECT query for the question below using ONLY the context provided.\n",
        "CONTEXT (JSON):",
        "```json",
        context_json,
        "```",
        "",
        f"QUESTION:\n{question}",
        "",
        "INSTRUCTION:",
        "Generate a SPARQL SELECT query to answer the question above.",
        "CRITICAL RULES — you MUST follow these exactly:",
        "1. Use the EXACT anchor entity URI provided in `context.anchor_entity.uri` "
        "— do NOT reconstruct or guess the URI from the question text.",
        "2. Use ONLY URIs that appear explicitly in `context.anchor_entity`, "
        "`context.other_entities`, `context.filter_values`, `context.schema_candidates`, or `context.triples`.",
        "3. Never hallucinate URIs, properties, or class names.",
        "4. Always include and use the PREFIX declarations from `context.prefixes`.",
        "5. Return ONLY the SPARQL query, no explanation, no markdown.",
    ]
    append_city_filter_prompt_parts(prompt_parts, extracted_literals)
    # Fix 4 (generation fixes v1, KGQA_GENERATION_FIXES=1): ASK for a yes/no question. No-op when the flag is off.
    from sparql_guard import append_boolean_prompt_parts

    append_boolean_prompt_parts(prompt_parts, question)
    user_prompt = "\n".join(prompt_parts)

    return {"system": system_prompt, "user": user_prompt}


def build_prompt_single_hop_count(
    question: str,
    entity_result: EntityLinkingResult,
    schema_candidates: list[SchemaCandidate],
    prefixes: dict[str, str],
    count_template: str,
    extracted_literals: list[dict] | None = None,
) -> dict[str, str]:
    """Build system and user prompts for single-hop COUNT query generation."""
    # REIFICATION PATTERNS REMOVED — routed to multi-hop pipeline
    # COUNT temporal questions (e.g. "How many persons vaccinated in 2021?")
    # are now detected and rerouted by question_type_detector.py.
    # build_prompt_single_hop_count() handles only non-temporal COUNT questions.
    system_prompt = (
        "You are a SPARQL query generator for a COVID-19 ontology.\n"
        "Generate a SPARQL COUNT query for a single-hop counting question.\n\n"
        f"{_ONTOLOGY_OVERVIEW}\n\n"
        f"{_GENERATION_RULES_SHARED}\n\n"
        "ADDITIONAL RULES (COUNT)\n"
        "- Always include these PREFIX declarations (also in `context.prefixes`):\n"
        "  PREFIX rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n"
        "  PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "- Strictly follow the provided template structure (see `count_template` in the JSON context).\n"
        "- Use `SELECT (COUNT(DISTINCT ?x) AS ?count)` exactly, with no variation.\n"
        "- Replace all placeholders <ANCHOR_URI>, <PROPERTY_URI>, and <CLASS_URI> using URIs from the JSON context.\n"
        "- Anchor handling depends on the question:\n"
        "  * If the anchor is an INSTANCE (e.g., a specific person), the COUNT is scoped to that instance "
        "— start the WHERE clause with the anchor as the subject of the first triple pattern.\n"
        "  * If the anchor is a CLASS, the COUNT is global over instances of that class "
        "— start with `?x rdf:type <CLASS_URI> .`\n"
        "- Always include and use the PREFIX declarations provided in the `prefixes` field of the JSON context.\n"
        "\n"
        "SEX FILTER RULE:\n"
        "To filter persons by sex, ALWAYS use:\n"
        "  ?x person:hasSex person:female .   (for female)\n"
        "  ?x person:hasSex person:male .     (for male)\n"
        "NEVER use person:hasGender, hasGender, or any string literal for sex.\n"
        "The values person:female and person:male are URIs not strings."
    )

    context_json = _build_context_json(
        entity_result=entity_result,
        schema_candidates=schema_candidates,
        triples=[],
        prefixes=prefixes,
        count_template=count_template,
    )

    prompt_parts = [
        "Generate a SPARQL COUNT query for the question below using ONLY the context provided.\n",
        "CONTEXT (JSON):",
        "```json",
        context_json,
        "```",
        "",
        f"QUESTION:\n{question}",
        "",
        "INSTRUCTION:",
        "Generate a SPARQL COUNT query following the template in `context.count_template`.",
        "CRITICAL RULES — you MUST follow these exactly:",
        "1. Use the EXACT anchor entity URI provided in `context.anchor_entity.uri` "
        "— do NOT reconstruct or guess the URI from the question text.",
        "2. Use ONLY URIs that appear explicitly in `context.anchor_entity`, "
        "`context.other_entities`, or `context.schema_candidates`.",
        "3. Never hallucinate URIs, properties, or class names.",
        "4. Use SELECT (COUNT(DISTINCT ?x) AS ?count) exactly as shown "
        "in `context.count_template` — no variation allowed.",
        "5. Always include and use the PREFIX declarations from `context.prefixes`.",
        "6. Use the MINIMUM number of triple patterns necessary to answer "
        "the question. If the target class alone answers the question, "
        "use only rdf:type. Do NOT add extra triples unless explicitly "
        "required by the question.",
        "7. Return ONLY the SPARQL query, no explanation, no markdown.",
    ]
    append_city_filter_prompt_parts(prompt_parts, extracted_literals)
    # Generation fixes v1, dev tuning (no-op unless KGQA_GENERATION_FIXES=1): counted object rule, ASK for yes/no.
    from sparql_guard import append_boolean_prompt_parts, append_counted_object_prompt_parts

    append_counted_object_prompt_parts(prompt_parts, question)
    append_boolean_prompt_parts(prompt_parts, question, count_prompt=True)
    user_prompt = "\n".join(prompt_parts)

    return {"system": system_prompt, "user": user_prompt}


def _extract_uris_from_triple(triple: str) -> list[str]:
    """Extract all URI tokens enclosed in angle brackets from one triple line."""
    return re.findall(r"<([^>]+)>", triple or "")


def _collect_all_uris(
    entity_result: EntityLinkingResult,
    schema_candidates: list[SchemaCandidate],
    triples: list[str],
) -> list[str]:
    """Collect URIs from entities, schema candidates/enrichment, and retrieved triples."""
    uris: list[str] = []

    anchor_uri = entity_result.anchor_entity.get("uri", "")
    if anchor_uri:
        uris.append(str(anchor_uri))

    for entity in entity_result.other_entities:
        uri = entity.get("uri", "")
        if uri:
            uris.append(str(uri))

    for candidate in schema_candidates:
        if candidate.uri:
            uris.append(candidate.uri)
        enrichment = candidate.enrichment if isinstance(candidate.enrichment, dict) else {}
        for key in ("domain", "range", "subclass_of", "superclass_of"):
            values = enrichment.get(key) or []
            for value in values:
                if isinstance(value, dict) and value.get("uri"):
                    uris.append(str(value["uri"]))

    for triple in triples:
        uris.extend(_extract_uris_from_triple(triple))

    return uris


def build_prompt(
    question: str,
    question_type: str,
    entity_result: EntityLinkingResult,
    schema_candidates: list[SchemaCandidate],
    triples: list[str],
) -> dict[str, str]:
    """Main prompt dispatcher for single-hop and single-hop-count question types."""
    if entity_result.status == "failure":
        raise PipelineStopException("Entity linking failed — pipeline stopped.")

    all_uris = _collect_all_uris(entity_result, schema_candidates, triples)
    prefixes = extract_prefixes(all_uris)
    # City fix C2 (KGQA_CITY_FIXES=1): the linked place (filter_values, else named in the question) reaches the
    # single-hop prompts, so that the CITY FILTER block is used there too. None (previous behaviour) when off.
    place_literals = None
    if _city_fixes.city_fixes_enabled():
        place_literals = _city_fixes.literals_from_filter_values(
            getattr(entity_result, "filter_values", None), question) or None

    if question_type == "single_hop":
        return build_prompt_single_hop(
            question=question,
            entity_result=entity_result,
            schema_candidates=schema_candidates,
            triples=triples,
            prefixes=prefixes,
            extracted_literals=place_literals,
        )
    if question_type == "single_hop_count":
        count_template = select_count_template(entity_result.anchor_entity.get("uri", ""), schema_candidates)
        return build_prompt_single_hop_count(
            question=question,
            entity_result=entity_result,
            schema_candidates=schema_candidates,
            prefixes=prefixes,
            count_template=count_template,
            extracted_literals=place_literals,
        )
    raise ValueError(f"Unknown question type: {question_type}")


if __name__ == "__main__":
    entity_result = EntityLinkingResult(
        status="success",
        anchor_entity={
            "mention": "amina chraibi 2",
            "uri": "http://ontology.eil.utoronto.ca/icity/COVID#person_amina_chraibi_2",
            "label": "amina chraibi 2",
        },
        other_entities=[],
    )

    schema_candidates = [
        SchemaCandidate(
            uri="http://ontology.eil.utoronto.ca/icity/COVID#hasHealthState",
            label="hasHealthState",
            item_type="property",
            enrichment={
                "domain": [
                    {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Person", "label": "Person"}
                ],
                "range": [
                    {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#HealthState", "label": "HealthState"}
                ],
            },
        ),
        SchemaCandidate(
            uri="http://ontology.eil.utoronto.ca/icity/COVID#hasContact",
            label="hasContact",
            item_type="property",
            enrichment={
                "domain": [
                    {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Person", "label": "Person"}
                ],
                "range": [
                    {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Person", "label": "Person"}
                ],
            },
        ),
        SchemaCandidate(
            uri="http://ontology.eil.utoronto.ca/icity/COVID#Person",
            label="Person",
            item_type="class",
            enrichment={
                "subclass_of": [],
                "superclass_of": [{"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Patient", "label": "Patient"}],
            },
        ),
        SchemaCandidate(
            uri="http://ontology.eil.utoronto.ca/icity/COVID#HealthState",
            label="HealthState",
            item_type="class",
            enrichment={
                "subclass_of": [],
                "superclass_of": [],
            },
        ),
    ]

    triples = [
        "<http://ontology.eil.utoronto.ca/icity/COVID#person_amina_chraibi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasHealthState> <http://ontology.eil.utoronto.ca/icity/COVID#InfectedState>",
        "<http://ontology.eil.utoronto.ca/icity/COVID#person_amina_chraibi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasContact> <http://ontology.eil.utoronto.ca/icity/COVID#person_hicham_elahmadi>",
        "<http://ontology.eil.utoronto.ca/icity/COVID#person_amina_chraibi_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#Person>",
    ]

    # Test 1 - single_hop
    question_1 = "What is the health state of person amina chraibi 2?"
    question_type_1 = "single_hop"
    prompt_1 = build_prompt(
        question=question_1,
        question_type=question_type_1,
        entity_result=entity_result,
        schema_candidates=schema_candidates,
        triples=triples,
    )
    print("===== Test 1: single_hop =====")
    print("SYSTEM PROMPT:")
    print(prompt_1["system"])
    print("\nUSER PROMPT:")
    print(prompt_1["user"])

    # Test 2 - single_hop_count
    question_2 = "How many individuals are linked to person amina chraibi 2 through hasContact?"
    question_type_2 = "single_hop_count"
    prompt_2 = build_prompt(
        question=question_2,
        question_type=question_type_2,
        entity_result=entity_result,
        schema_candidates=schema_candidates,
        triples=triples,
    )
    print("\n===== Test 2: single_hop_count =====")
    print("SYSTEM PROMPT:")
    print(prompt_2["system"])
    print("\nUSER PROMPT:")
    print(prompt_2["user"])
