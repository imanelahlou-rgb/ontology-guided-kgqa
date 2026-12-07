"""Class-anchor pipeline — builds SPARQL directly from bundles
and decomposition when the initial anchor is a class URI.
No bi-encoder, no cross-encoder, no path retrieval needed.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from prompt_builder import append_city_filter_prompt_parts, extract_prefixes
from sparql_guard import (
    append_boolean_prompt_parts,
    counts_literal_values,
    generation_fixes_enabled,
    is_value_wrapper,
)
from reification_patterns import build_reification_patterns
from dictionnaire.kgqa_whitelist import get_surface_for_uri
from routing.inferred_class_resolver import resolve_inferred_class_membership
import city_fixes

logger = logging.getLogger(__name__)


def build_class_anchor_context(
    class_uri: str,
    class_label: str,
    decomposition_steps: list[dict[str, Any]],
    selected_bundles: list[dict[str, Any]],
    count_sq: str | None = None,
    count_variable: str = "?target",
    is_count: bool = False,
    extracted_literals: list[dict[str, Any]] | None = None,
    question: str = "",
) -> dict[str, Any]:
    """Build the context dict sent to the LLM for class-anchor questions.

    extracted_literals / question are used only when the generation fixes are enabled (sparql_guard,
    KGQA_GENERATION_FIXES=1): linked literal constants are listed with their exact URI (fix 1), and a count of
    dates or values counts the tail of the final value step (fix 5).

    Args:
        class_uri: The class URI used as anchor (e.g. covid:SeniorPerson)
        class_label: Human-readable label of the class
        decomposition_steps: Steps from decompose_question_count() or
                             decompose_question() — each step has
                             sub_question, expected_property_or_relation,
                             expected_tail_type, subject_change, entities
        selected_bundles: Bundles selected by the bundle selector
        count_sq: Terminal COUNT sub-question text (count pipeline only)
        count_variable: Variable to count over (default ?target)
        is_count: True for count pipeline, False for retrieval pipeline
    Returns:
        Context dict to be serialized to JSON for the LLM prompt
    """
    # City fix C1 (KGQA_CITY_FIXES=1): the household -> address -> place chain is a filter on ?target, not a
    # traversal: its steps (and any later step back through household membership) leave the traversal.
    place_uri = None
    if city_fixes.city_fixes_enabled():
        place_uri = city_fixes.place_uri_of(extracted_literals, question)
        if place_uri:
            decomposition_steps, _ = city_fixes.split_city_chain(decomposition_steps)

    bundle_properties: list[dict[str, Any]] = []
    seen_predicates: set[str] = set()
    for bundle in selected_bundles:
        for prop in bundle.get("properties", []):
            pred = prop.get("predicate", "")
            if pred and pred not in seen_predicates:
                seen_predicates.add(pred)
                bundle_properties.append(prop)

    traversal_steps = []
    subject_var = "?target"
    hop_index = 0
    for step in decomposition_steps:
        prop = step.get("expected_property_or_relation", "")
        if prop in ("rdf:type", "COUNT DISTINCT"):
            continue
        hop_index += 1
        tail_var = f"?hop_{hop_index}"
        traversal_steps.append({
            "sub_question": step.get(
                "sub_question", step.get("text", "")
            ),
            "expected_property": prop,
            "expected_tail_type": step.get("expected_tail_type", ""),
            "subject_var": subject_var,
            "tail_var": tail_var,
            "subject_change": step.get("subject_change", False),
        })
        if step.get("subject_change", False):
            subject_var = tail_var

    computed_count_var = "?target"
    if is_count:
        count_target_flag = False
        for step in decomposition_steps:
            prop = str(step.get("expected_property_or_relation", "")).strip().upper()
            if prop == "COUNT DISTINCT":
                count_target_flag = bool(step.get("count_target", False))
                break
        if count_target_flag:
            for ts in reversed(traversal_steps):
                if ts.get("subject_change"):
                    computed_count_var = ts["tail_var"]
                    break
        # Fix 5 (generation fixes v1): the question counts dates / values and the traversal ends on the matching
        # value step (e.g. time:inXSDDate): count the distinct values reached by that last step.
        if generation_fixes_enabled() and traversal_steps:
            wanted = counts_literal_values(question, count_sq)
            last = traversal_steps[-1]
            if wanted and is_value_wrapper(last.get("expected_property", "")) == wanted:
                computed_count_var = last["tail_var"]
        # City fix C1: the counted variable follows the counted noun (persons / class members -> ?target,
        # households -> the household variable of the filter); otherwise the rule above decides.
        if place_uri:
            kind = city_fixes.counted_kind(question, count_sq, class_label)
            if kind == "target":
                computed_count_var = "?target"
            elif kind == "household":
                computed_count_var = city_fixes.HOUSEHOLD_VAR
            elif traversal_steps:
                # dev tuning (dev_set_city_v1): tests / symptoms / contact records ... are counted at the tail of the
                # last remaining traversal step, never as members of the class
                computed_count_var = traversal_steps[-1]["tail_var"]

    context: dict[str, Any] = {
        "type_constraint": {
            "class_uri": class_uri,
            "class_label": class_label,
        },
        "available_properties": bundle_properties,
        "traversal_steps": traversal_steps,
    }

    all_uris: list[str] = []
    all_uris.append(class_uri)
    for step in traversal_steps:
        if step.get("expected_property"):
            all_uris.append(step["expected_property"])
        if step.get("expected_tail_type"):
            all_uris.append(step["expected_tail_type"])
    for prop in bundle_properties:
        if prop.get("predicate"):
            all_uris.append(prop["predicate"])
        if prop.get("domain"):
            all_uris.append(prop["domain"])
        if prop.get("range"):
            all_uris.append(prop["range"])

    dynamic_prefixes = extract_prefixes(
        [u for u in all_uris if u and u.startswith("http")]
    )
    _MANDATORY_PREFIXES = {
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "xsd": "http://www.w3.org/2001/XMLSchema#",
        "covid": "http://ontology.eil.utoronto.ca/icity/COVID#",
        "person": "http://ontology.eil.utoronto.ca/icity/Person/",
    }
    context["prefixes"] = {**dynamic_prefixes, **_MANDATORY_PREFIXES}

    # Fix 1 (generation fixes v1): linked literal constants (cities, ...) with their exact URI.
    if generation_fixes_enabled() and extracted_literals:
        constants = [
            {"surface_form": lit.get("surface_form"), "uri": str(lit.get("uri", "")).strip()}
            for lit in extracted_literals
            if str(lit.get("uri", "")).strip()
        ]
        if constants:
            context["constants"] = constants

    if place_uri:
        context["place_filter"] = {
            "place_uri": place_uri,
            "applies_to": "?target",
            "triple_patterns": city_fixes.city_filter_triples(place_uri),
        }

    if is_count:
        context["count_variable"] = computed_count_var
        if count_sq:
            context["count_sq"] = count_sq

    return context


def build_class_anchor_prompt(
    question: str,
    class_uri: str,
    class_label: str,
    decomposition_steps: list[dict[str, Any]],
    selected_bundles: list[dict[str, Any]],
    count_sq: str | None = None,
    count_variable: str = "?target",
    is_count: bool = False,
    extracted_literals: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Build system + user prompts for class-anchor SPARQL generation.

    Returns:
        dict with "system" and "user" keys
    """
    context = build_class_anchor_context(
        class_uri=class_uri,
        class_label=class_label,
        decomposition_steps=decomposition_steps,
        selected_bundles=selected_bundles,
        count_sq=count_sq,
        count_variable=count_variable,
        is_count=is_count,
        extracted_literals=extracted_literals,
        question=question,
    )

    bundle_names = [
        str(bundle.get("name", "")).strip()
        for bundle in selected_bundles
        if str(bundle.get("name", "")).strip()
    ]
    reification_section = build_reification_patterns(bundle_names)

    system_prompt = _build_class_anchor_system_prompt(is_count=is_count)
    user_prompt = _build_class_anchor_user_prompt(
        question=question,
        context=context,
        is_count=is_count,
        count_variable=count_variable,
        reification_section=reification_section,
    )
    # Fixes 1 and 4 (generation fixes v1): constants rule + city filter, ASK for a yes/no question.
    if generation_fixes_enabled():
        extra: list[str] = []
        if context.get("constants"):
            extra += ["", "CONSTANTS — named values of the question (cities, ...) are listed in context.constants.",
                      "Use their exact URI from context.constants; never write them as strings and never build",
                      "another URI for them."]
        if not context.get("place_filter"):  # with city fix C1 the block below replaces the generic one
            append_city_filter_prompt_parts(extra, extracted_literals)
        if not is_count:
            append_boolean_prompt_parts(extra, question)
        if extra:
            user_prompt = user_prompt + "\n" + "\n".join(extra)
    # City fix C1 (KGQA_CITY_FIXES=1, independent of the generation fixes): explicit filter block on ?target.
    if context.get("place_filter"):
        user_prompt = user_prompt + "\n\n" + city_fixes.city_filter_block(
            context["place_filter"]["place_uri"], context.get("count_variable") if is_count else None)
        values_block = city_fixes.value_filters_block(extracted_literals)
        if values_block:
            user_prompt = user_prompt + "\n\n" + values_block

    return {
        "system": system_prompt,
        "user": user_prompt,
        "prefixes": context.get("prefixes") or {},
    }


def _build_class_anchor_system_prompt(is_count: bool = False) -> str:
    base = """You are a SPARQL query generator for a COVID-19 ontology.
Generate exactly one valid SPARQL query from the context provided.

ONTOLOGY OVERVIEW
This ontology tracks individuals health status with respect to COVID-19.
It models people, COVID tests, vaccinations, health states, contacts,
households, and demographic information.

OUTCOME TEST FILTER RULE
To filter COVID test results, always use the literal string form:
  ?test covid:hasOutcomeTest "Positive"^^xsd:string .
  ?test covid:hasOutcomeTest "Negative"^^xsd:string .
NEVER use URI form: ?test covid:hasOutcomeTest covid:Positive

GENERATION RULES
- Use ONLY predicates listed in context.available_properties.
- Follow context.traversal_steps in order — each step tells you
  exactly which predicate to use and what it connects.
- When subject_change=false on a step, the subject stays ?target.
- When subject_change=true on a step, the subject changes to the
  tail variable of that step.
- The type constraint (?target a <class_uri>) is always the first
  triple pattern.
- Never invent predicates or URIs not in the context.
- Output the SPARQL query ONLY: no explanation, no markdown fences.
"""

    if is_count:
        base += """
COUNT RULES
- The variable to count is given EXACTLY in context.count_variable.
- The query MUST use that exact variable in COUNT(DISTINCT ...).
- NEVER substitute a different variable name.
- Never use ORDER BY or LIMIT.
CRITICAL — FORBIDDEN unless context.count_variable is explicitly ?hop_N:
  SELECT (COUNT(DISTINCT ?hop_N) AS ?count)
ALWAYS follow context.count_variable exactly:
  context.count_variable = "?target" -> COUNT(DISTINCT ?target)
  context.count_variable = "?hop_2"  -> COUNT(DISTINCT ?hop_2)
"""
    else:
        base += """
SELECT RULES
- Use SELECT DISTINCT ?answer WHERE { ... }
- Project the final answer as ?answer.
- Add rdfs:label triple if the answer is a named instance.
"""
    return base


def _build_class_anchor_user_prompt(
    question: str,
    context: dict[str, Any],
    is_count: bool = False,
    count_variable: str = "?target",
    reification_section: str = "",
) -> str:
    query_type = "COUNT" if is_count else "SELECT"
    prefix_lines = "\n".join(
        f"PREFIX {alias}: <{uri}>"
        for alias, uri in context.get("prefixes", {}).items()
    )
    rules_tail = """5. For subject_change=false steps: subject stays ?target.
   For subject_change=true steps: subject becomes the tail
   variable of that step."""
    if is_count:
        counted_var = context["count_variable"]
        rules_tail += f"""
6. The counted variable is exactly {counted_var}.
   Use COUNT(DISTINCT {counted_var}) — never substitute
   any other variable name.
7. Never invent URIs. Return ONLY the SPARQL query."""
    else:
        rules_tail += """
6. Never invent URIs. Return ONLY the SPARQL query."""
    reification_block = ""
    if reification_section.strip():
        reification_block = f"\n{reification_section.strip()}\n"

    return f"""Generate a SPARQL {query_type} query for the question below
using ONLY the context provided.

CONTEXT (JSON):
```json
{json.dumps(context, ensure_ascii=False, indent=2)}
```

QUESTION:
{question}
{reification_block}
INSTRUCTION:
REQUIRED PREFIX DECLARATIONS — include ALL of these:
{prefix_lines}

Generate a SPARQL {query_type} query to answer the question above.
CRITICAL RULES:
1. Use ONLY predicates from context.available_properties.
2. Follow context.traversal_steps in order — each step specifies
   the exact predicate to use.
3. Begin WHERE clause with:
   ?target a <{context["type_constraint"]["class_uri"]}> .
4. For each step in context.traversal_steps:
   - Use step.subject_var as the triple subject
   - Use step.expected_property as the predicate
   - Use step.tail_var as the triple object
   - When subject_change=true, the next step subject_var
     equals this step tail_var
   - Chain all steps into one WHERE clause
{rules_tail}
"""


def detect_class_anchor(
    decomposition_steps: list[dict[str, Any]],
    type_constraints: list[dict[str, Any]],
    selected_initial_anchor_uri: str | None,
    full_linked_entities: list[dict[str, Any]] | None = None,
    question: str = "",
) -> tuple[bool, str, str]:
    """Detect whether the fast path should activate.

    Returns True when no instance-type entity was found by the
    entity linker — meaning the question has no named KG node
    to navigate from and SPARQL can be built directly from
    bundles and decomposition.

    Returns:
        (is_class_anchor, class_uri, class_label)
    """
    import v10_fixes as _v10

    if _v10.enabled() and _v10.named_instance_in_question(full_linked_entities, question) is not None:
        return False, "", ""  # v10 fix C1: a named instance is navigated from, never replaced by a class
    is_membership, inferred_class_uri = resolve_inferred_class_membership(
        question,
        linked_entities=full_linked_entities,
    )
    if is_membership and inferred_class_uri:
        class_label = get_surface_for_uri(inferred_class_uri, "class")
        return True, inferred_class_uri, class_label

    # Primary rule: if any linked entity is an instance,
    # the path retriever must navigate real KG triples.
    if full_linked_entities:
        has_instance = any(
            str(e.get("node_type", "")).strip() == "instance"
            for e in full_linked_entities
        )
        if has_instance:
            return False, "", ""

    # No instances found — determine class URI and label
    # Priority 1: use type_constraints (inferred classes)
    if type_constraints:
        first_tc = type_constraints[0]
        class_uri = str(first_tc.get("class_uri", "")).strip()
        class_label = str(first_tc.get("class_label", "")).strip()
        if class_uri:
            return True, class_uri, class_label

    # Priority 2: use selected_initial_anchor if it is a class
    if selected_initial_anchor_uri:
        uri = str(selected_initial_anchor_uri).strip()
        if uri and not uri.startswith("?"):
            # Derive label from URI local name
            local = uri.split("#")[-1].split("/")[-1]
            return True, uri, local

    return False, "", ""
