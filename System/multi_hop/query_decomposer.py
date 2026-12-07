"""
Query decomposition for the multi-hop KGQA pipeline (natural-language subqueries only).

OpenAI access uses the same client as the single-hop stack (``sparql_generator._get_openai_client``),
which reads ``OPENAI_API_KEY`` from the process environment (set by the project ``set_env.bat`` in the
same way as for ``sparql_generator`` / the single-hop pipeline). No additional or alternate key loading.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from multi_hop.decomposition_validator import validate_decomposition
from multi_hop.routing.bundle_router import route_question
from sparql_generator import _get_openai_client

log = logging.getLogger(__name__)

MODEL_NAME = "gpt-4o"

SYSTEM_PROMPT = """You are a question decomposition module for a Knowledge Graph Question 
Answering system. Your task is to decompose a complex multi-hop question 
into a sequence of simpler sub-questions, executable in order against a 
knowledge graph.

Each sub-question, ideally, can be answered by a single triple lookup in 
the knowledge graph (one hop). For each sub-question, you must explicitly 
declare which named entities from the original question it uses.

NAMED ENTITIES are: specific persons, places, organizations, identifiers, 
or proper nouns (e.g., "mehdi mouline", "Casablanca", "household family 
0023", "5 rue Agdal Rabat"). 

Property names like "birth date", "street name", "address", "age", "name" 
are NOT named entities and must NEVER appear in entity lists.

REQUIREMENTS:

1. The first sub-question MUST contain at least one named entity from the 
   original question, and that entity MUST appear in its entities list.

2. A sub-question that depends on the result of the previous sub-question 
   (e.g., uses pronouns like "he", "she", "it", "they", or references like 
   "that household", "this address", "the previous person") MUST have an 
   empty entities list: "entities": [].

3. A sub-question that introduces a new named entity from the original 
   question (one not used in the previous sub-question) MUST list that 
   entity in its entities field.

4. Use natural language phrasing. Do NOT produce meta sub-questions such 
   as "identify the entity corresponding to X" or "retrieve the value 
   associated with X".

5. The number of sub-questions must match the actual reasoning depth. 
   Do not pad. A single-hop question MUST produce exactly ONE sub-question.

6. Do NOT introduce named entities that were not in the original question. 
   Only entities present in the original question may appear in entity lists.

7. CRITICAL RULE: If a person name appears in the question, it MUST appear in 
   the entities list of the FIRST sub-question that involves that person. Never 
   leave entities empty when a person name is present.

8. subject_change — For each sub-question, set subject_change = true when
   this hop navigates FROM the current node TO a related entity (the result
   of this hop becomes the subject of the next hop). Set subject_change =
   false when this hop adds a filter or constraint on the current subject
   without changing it.

   subject_change = true examples:
     "What is the COVID test of this person?"
     "Who are the contacts of this person?"
     "What vaccination did this person receive?"
     "Which household does this person belong to?"

   subject_change = false examples:
     "Is this person a SeniorPerson?"
     "Which of these persons have been vaccinated?"
     "Which of these had a positive result?"

OUTPUT FORMAT:
Return a JSON object with a single field "subquestions" containing an 
ordered list of objects. Each object has THREE fields:
  - "text": the natural-language sub-question (string)
  - "entities": list of named entity surface forms used in this sub-question 
                (list of strings, possibly empty)
  - "subject_change": boolean — true if this hop moves to a new node (see
                      rule 8), false otherwise

If the input question contains no named entity at all, return:
{"error": "no_entity_in_question"}

No preamble, no explanation outside the JSON.

EXAMPLES:

Input: "What birth date is recorded for person mehdi mouline?"
Output:
{"subquestions": [
  {"text": "What is the birth date of mehdi mouline?", 
   "entities": ["mehdi mouline"]}
]}

Input: "Could you provide the street name for the address 34 Boulevard 
Zerktouni Casablanca 3, which is linked to an individual belonging to 
household family 0018 at that location?"
Output:
{"subquestions": [
  {"text": "Which individual belongs to household family 0018?", 
   "entities": ["household family 0018"]},
  {"text": "What is the address of that individual?", 
   "entities": []},
  {"text": "What is the street name of that address?", 
   "entities": []}
]}

Input: "Does the address at 5 rue Agdal Rabat, which is linked to a member 
of household family 0035, have a building number of 51?"
Output:
{"subquestions": [
  {"text": "Which member belongs to household family 0035?", 
   "entities": ["household family 0035"]},
  {"text": "What is the address of that member?", 
   "entities": []},
  {"text": "What is the building number of 5 rue Agdal Rabat?", 
   "entities": ["5 rue Agdal Rabat"]}
]}

Input: "What is the household associated with family 0023, what is its 
address, and what is the street name of that address?"
Output:
{"subquestions": [
  {"text": "What is the household associated with family 0023?", 
   "entities": ["family 0023"]},
  {"text": "What is the address of that household?", 
   "entities": []},
  {"text": "What is the street name of that address?", 
   "entities": []}
]}

Input: "On what date did Hana Idrissi undergo her COVID-19 test?"
Output:
{"subquestions": [
  {"text": "What is the COVID test of Hana Idrissi?",
   "entities": ["Hana Idrissi"]},
  {"text": "When did this COVID test begin?",
   "entities": []},
  {"text": "What is the date of this calendar day?",
   "entities": []}
]}

Input: "On what date did Imane Idrissi receive her vaccination?"
Output:
{"subquestions": [
  {"text": "What is the vaccination of Imane Idrissi?",
   "entities": ["Imane Idrissi"]},
  {"text": "When did this vaccination begin?",
   "entities": []},
  {"text": "What is the date of this calendar day?",
   "entities": []}
]}

Input: "In which city does Adam Alaoui reside?"
Output:
{"subquestions": [
  {"text": "Which household does Adam Alaoui belong to?",
   "entities": ["Adam Alaoui"]},
  {"text": "What is the address of this household?",
   "entities": []},
  {"text": "Which city is this address located in?",
   "entities": []}
]}

Input: "What vaccination did each breakthrough infection person receive?"
Output:
{"subquestions": [
  {
    "text": "Which persons are breakthrough infection persons?",
    "entities": [],
    "subject_change": false
  },
  {
    "text": "What vaccination did each of these persons receive?",
    "entities": [],
    "subject_change": true
  }
]}

Input: "Which senior persons were vaccinated and also had a positive COVID test?"
Output:
{"subquestions": [
  {
    "text": "Which persons are senior persons?",
    "entities": [],
    "subject_change": false
  },
  {
    "text": "Which of these persons have been vaccinated?",
    "entities": [],
    "subject_change": false
  },
  {
    "text": "Which of these persons had a positive COVID test?",
    "entities": [],
    "subject_change": false
  }
]}

Now decompose the following question:
{QUESTION}
"""

_QUESTION_TYPES = frozenset({"factoid", "count", "boolean", "superlative", "comparative"})

# ---------------------------------------------------------------------------
# Dynamic schema-aware prompt (mirrors prompt_builder_count.py structure)
# ---------------------------------------------------------------------------

_SCHEMA_PROMPT_TEMPLATE = """You are a question decomposition module for a Knowledge Graph
Question Answering system over the COVID-19 Health State Tracking ontology.
Your task is to decompose a complex multi-hop question into an ordered sequence
of simpler sub-questions, each corresponding to exactly one RDF triple hop.

============================================================
ANCHORS DETECTED IN THE QUESTION
============================================================
{anchors_block}

============================================================
RELEVANT SCHEMA SUBSET
============================================================
{schema_block}

============================================================
HARD RULES
============================================================
1. Each sub-question = exactly one RDF triple.
2. The first sub-question MUST contain at least one named entity from the
   original question in its entities list.
3. Sub-questions that depend on a previous result (pronouns, "that household",
   "this address", etc.) MUST have "entities": [].
4. Use ONLY predicates listed in the schema subset above.
5. Use ONLY domain/range combinations consistent with the schema.
6. For value-node patterns (birthDate, hasAge), produce 2 sub-questions:
   one to reach the value-node, one to extract the literal.
7. For health state queries, two patterns exist:
   (A) DIRECT — simple state/outcome (no date):
       ?person covid:hasState ?state .
   (B) REIFIED — temporal (with date):
       ?manif change:manifestationOf ?person .
       ?manif covid:hasState ?state . ?manif change:existsAt ?instant .
   Use (A) for "what is the state of X"; use (B) when a date is mentioned.
8. For inferred-class questions ("is X a SuperSpreader?"), produce ONE
   sub-question with predicate rdf:type.
9. subject_change — set true when this hop navigates FROM the current node
   TO a related entity (tail becomes subject of next hop).
   Set false when this hop adds a filter or constraint on the current subject.

   subject_change = true  examples:
     "What is the COVID test of this person?"
     "Who are the contacts of this person?"
     "What vaccination did this person receive?"
     "Which household does this person belong to?"

   subject_change = false examples:
     "Is this person a SeniorPerson?"
     "Which of these persons have been vaccinated?"
     "Which of these had a positive result?"

   CRITICAL: covid:hasCovidTest and covid:hasOutcomeTest are ALWAYS
   subject_change=false when used as filters on the current subject.
   Only set subject_change=true when navigating to a genuinely new entity
   type that becomes the subject of the next hop.

10. Do NOT introduce named entities that were not in the original question.
11. CRITICAL: If a person name appears in the question, it MUST appear in
    the entities list of the FIRST sub-question that involves that person.

============================================================
QUESTION
============================================================
{question}

============================================================
OUTPUT FORMAT — return ONLY this JSON, no prose
============================================================
{{
  "subquestions": [
    {{
      "text": "...",
      "entities": ["..."],
      "expected_anchor_type": "...",
      "expected_property_or_relation": "...",
      "expected_tail_type": "...",
      "subject_change": true
    }}
  ]
}}

If the question contains no named entity at all, return:
{{"error": "no_entity_in_question"}}
"""


def _render_anchors_noncount(entities: list[dict]) -> str:
    if not entities:
        return "- (none)"
    lines = []
    for e in entities:
        surface = str(e.get("mention") or e.get("surface_form") or "")
        iri = str(e.get("uri", ""))
        lines.append(f"- {surface} (IRI: {iri})")
    return "\n".join(lines)


def _render_schema_noncount(bundles: list[dict]) -> str:
    chunks: list[str] = []
    for bundle in bundles:
        name = bundle.get("name", "")
        desc = bundle.get("description", "")
        lines = [f"[Bundle: {name}] {desc}"]
        for prop in bundle.get("properties") or []:
            if not isinstance(prop, dict):
                continue
            domain = prop.get("domain", "")
            predicate = prop.get("predicate", "")
            rng = prop.get("range", "")
            lines.append(f"  {domain} --{predicate}--> {rng}")
        chunks.append("\n".join(lines))
    return "\n\n".join(chunks)


def _build_schema_prompt(question: str, entities: list[dict], bundles: list[dict]) -> str:
    return _SCHEMA_PROMPT_TEMPLATE.format(
        anchors_block=_render_anchors_noncount(entities),
        schema_block=_render_schema_noncount(bundles),
        question=question,
    )


_LAST_RUN: dict[str, Any] = {}


def get_last_decomposition_run() -> dict[str, Any]:
    """Metadata from the most recent ``decompose_question`` call (status, error, latency_seconds)."""
    return dict(_LAST_RUN)


def _fallback_result(question: str) -> dict[str, Any]:
    return {
        "subquestions": [{"text": question, "entities": []}],
        "subqueries": [question],
    }


def _validate_payload(data: Any) -> tuple[bool, str]:
    if not isinstance(data, dict):
        return False, "top-level JSON must be an object"
    if data.get("error") == "no_entity_in_question":
        return True, ""
    subs = data.get("subquestions")
    if not isinstance(subs, list) or len(subs) == 0:
        return False, "subquestions must be a non-empty list"
    for i, s in enumerate(subs):
        if not isinstance(s, dict):
            return False, f"subquestions[{i}] must be an object"
        if "text" not in s or "entities" not in s:
            return False, f"subquestions[{i}] missing text/entities keys"
        if not isinstance(s["text"], str) or not str(s["text"]).strip():
            return False, f"subquestions[{i}].text must be a non-empty string"
        if not isinstance(s["entities"], list):
            return False, f"subquestions[{i}].entities must be a list"
        if "subject_change" not in s:
            return False, f"subquestions[{i}] missing subject_change key"
        if not isinstance(s["subject_change"], bool):
            return False, f"subquestions[{i}].subject_change must be a boolean"
    return True, ""


def _call_openai(client: OpenAI, system_prompt: str, user_content: str) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        max_tokens=1000,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    choice = response.choices[0].message.content if response.choices else ""
    return (choice or "").strip()


def decompose_question(
    question: str,
    entities: list[dict],
    selected_bundles: list[dict] | None = None,
) -> dict[str, Any]:
    """
    Decomposes a multi-hop question into linguistic subqueries.

    Args:
        question: original natural language question
        entities: list of linked entities from the entity linking module,
                  each at least with keys: "mention", "uri", "label"
                  (other keys like type_functional may be present but are not used here)
    Returns:
        dict with keys:
          - question_type: str
          - subqueries: list of str

    After each call, use ``get_last_decomposition_run()`` for status, error message, and latency.
    """
    t0 = time.perf_counter()
    client = _get_openai_client()
    base_user = json.dumps({"question": question, "entities": entities}, ensure_ascii=False)

    # --- schema-aware prompt: pipeline bundles or local routing ---
    if selected_bundles is not None:
        _selected_bundles = list(selected_bundles)
    else:
        try:
            _bundles_path = Path(__file__).resolve().parent.parent / "data" / "bundles.json"
            _entity_types: list[str] = [
                str(e.get("type_functional") or e.get("node_type") or "")
                for e in entities
                if str(e.get("type_functional") or e.get("node_type") or "").strip()
            ]
            _selected_bundles = route_question(
                question=question,
                entity_types=_entity_types,
                bundles_path=str(_bundles_path),
            )
        except Exception as _route_exc:
            log.warning("bundle routing failed, falling back to fixed prompt: %s", _route_exc)
            _selected_bundles = []

    if _selected_bundles:
        system_prompt = _build_schema_prompt(question, entities, _selected_bundles)
    else:
        system_prompt = SYSTEM_PROMPT.replace("{QUESTION}", question)

    original_question_entities = [
        str(item.get("mention") or item.get("surface_form") or "").strip().lower()
        for item in entities
        if str(item.get("mention") or item.get("surface_form") or "").strip()
    ]
    original_question_entities = list(dict.fromkeys(original_question_entities))

    def _set_run(status: str, error: str | None, validation_failed: bool = False) -> None:
        global _LAST_RUN
        _LAST_RUN = {
            "status": status,
            "error": error,
            "validation_failed": validation_failed,
            "latency_seconds": round(time.perf_counter() - t0, 6),
        }

    last_err: str | None = None
    best_available: dict[str, Any] | None = None
    for attempt in range(2):
        user_content = base_user
        if attempt == 1 and last_err:
            user_content = (
                base_user
                + "\n\nThe previous decomposition was invalid: "
                + str(last_err)
                + ". Please correct it and return only the JSON in the specified format."
            )
        try:
            raw = _call_openai(client, system_prompt, user_content)
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            last_err = f"JSON parse error: {exc}"
            if attempt == 0:
                continue
            log.error("query decomposition failed after retry: %s", last_err)
            fallback = best_available or _fallback_result(question)
            fallback["validation_failed"] = True
            _set_run("fallback", last_err, validation_failed=True)
            return fallback
        except Exception as exc:
            last_err = str(exc)
            if attempt == 0:
                continue
            log.error("query decomposition failed after retry: %s", last_err)
            fallback = best_available or _fallback_result(question)
            fallback["validation_failed"] = True
            _set_run("fallback", last_err, validation_failed=True)
            return fallback

        ok, err_msg = _validate_payload(data)
        if ok:
            if data.get("error") == "no_entity_in_question":
                fallback = _fallback_result(question)
                fallback["validation_failed"] = True
                _set_run("fallback", "no_entity_in_question", validation_failed=True)
                return fallback
            subquestions = list(data["subquestions"])
            is_valid, validation_error = validate_decomposition(subquestions, original_question_entities)
            # Build decomposition list with schema fields for PATH A consumption.
            # Fields are present when the schema-aware prompt was used; otherwise empty strings.
            decomposition_steps = [
                {
                    "step": idx + 1,
                    "sub_question": str(sq.get("text", "")).strip(),
                    "text": str(sq.get("text", "")).strip(),
                    "entities": list(sq.get("entities") or []),
                    "subject_change": bool(sq.get("subject_change", False)),
                    "expected_anchor_type": str(sq.get("expected_anchor_type") or ""),
                    "expected_property_or_relation": str(sq.get("expected_property_or_relation") or ""),
                    "expected_tail_type": str(sq.get("expected_tail_type") or ""),
                    "notes": str(sq.get("notes") or ""),
                }
                for idx, sq in enumerate(subquestions)
            ]
            out = {
                "subquestions": subquestions,
                "subqueries": [str(sq.get("text", "")).strip() for sq in subquestions],
                "decomposition": decomposition_steps,
            }
            best_available = out
            if is_valid:
                if attempt == 0:
                    _set_run("ok", None)
                    return out
                _set_run("retry_succeeded", None)
                return out
            last_err = validation_error or "decomposition validation failed"
            if attempt == 0:
                continue
            log.warning("query decomposition validation failed after retry: %s", last_err)
            out["validation_failed"] = True
            _set_run("fallback_with_invalid_decomposition", last_err, validation_failed=True)
            return out

        last_err = err_msg
        if attempt == 0:
            continue
        log.error("query decomposition validation failed after retry: %s", last_err)
        fallback = best_available or _fallback_result(question)
        fallback["validation_failed"] = True
        _set_run("fallback", last_err, validation_failed=True)
        return fallback

    log.error("query decomposition exhausted attempts unexpectedly")
    fallback = best_available or _fallback_result(question)
    fallback["validation_failed"] = True
    _set_run("fallback", last_err, validation_failed=True)
    return fallback
