"""Prompt assembly for dynamic schema-aware decomposition."""

from __future__ import annotations

from kgqa_decomposer.models import Bundle, Entity

PROMPT_TEMPLATE = """You are a question decomposer for a KGQA system over the COVID-19 Health
State Tracking ontology. Your job is to split a question into the minimum
sequence of single-triple sub-questions whose composition matches a real RDF
path in the schema below.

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
2. The first sub-question MUST contain at least one anchor by its surface form.
3. Each sub-question after the first MUST reference the typed result of a
   previous step (e.g. "that address", "the birth date stamp from step 1").
4. Use ONLY predicates listed in the schema subset above. Any other predicate
   is forbidden.
5. Use ONLY domain/range combinations consistent with the schema. If property
   P has domain D, the previous step must have produced a node typed D.
6. For value-node patterns (birthDate, hasAge), produce 2 sub-questions: one
   to reach the value-node, one to extract the literal via time:inXSDDate or
   the appropriate datatype property.
7. For health state queries, TWO parallel access patterns exist:
   (A) DIRECT — simple state/outcome (no date): ?person covid:hasState ?state .
       Optional outcome: ?state covid:hasOutcomeTest ?outcome .
   (B) REIFIED — temporal (with date): ?manif change:manifestationOf ?person .
       ?manif covid:hasState ?state . ?manif change:existsAt ?instant .
   Use (A) for "what is the state/outcome of X"; use (B) when a specific date
   is mentioned ("what was the state of X on date D").
8. For boolean verification questions ("is X equal to Y?"), the LAST
   sub-question is a comparison step (no RDF hop), with predicate
   "comparison" and tail type "xsd:boolean".
9. For inferred-class questions ("is X a SuperSpreader?"), produce ONE
   sub-question with predicate rdf:type.
10. For COUNT questions, the LAST step in the
   decomposition MUST be the COUNT step:
     - sub_question starts with the word COUNT
     - expected_property_or_relation = 'COUNT DISTINCT'
     - expected_tail_type = 'xsd:integer'
   All preceding steps are intermediate retrieval steps.
   Never place the COUNT step anywhere other than last.
11. subject_change — set to true when this step navigates FROM the current
    subject TO a related entity (the tail becomes the new subject of the
    next step). Set to false when this step adds a FILTER or CONSTRAINT
    on the current subject without changing it.

    subject_change = true  examples:
      "Who are the contacts of these persons?"
      "What is the COVID test of this person?"
      "Which household does this person belong to?"
      "What is the result of these tests?"

    subject_change = false examples:
      "Which of these are SeniorPersons?"
      "Which of these have been vaccinated?"
      "Which of these had a positive result?"
    COUNT steps always have subject_change = false.

    CRITICAL: covid:hasCovidTest and covid:hasOutcomeTest are ALWAYS
    subject_change=false when used as filters on the current subject.
    Only set subject_change=true when navigating to a genuinely new
    entity type that becomes the subject of the next hop (e.g. contacts,
    households). Never set subject_change=true for test or outcome nodes
    when the question counts persons.

12. count_target — set to true ONLY on the final COUNT step, AND ONLY IF
    at least one previous step had subject_change = true. In that case the
    COUNT is taken over the last node reached by a subject_change=true step,
    not over the original ?target. In all other cases set to false.

============================================================
DECOMPOSITION EXAMPLE
============================================================
{few_shot_block}

============================================================
QUESTION
============================================================
{question}

============================================================
OUTPUT FORMAT — return ONLY this JSON, no prose
============================================================
{{
  "decomposition": [
    {{
      "step": 1,
      "sub_question": "...",
      "entities": ["..."],
      "expected_anchor_type": "...",
      "expected_property_or_relation": "...",
      "expected_tail_type": "...",
      "subject_change": false,
      "count_target": false,
      "notes": "..."
    }}
  ]
}}"""


def _render_few_shot_block() -> str:
    return '''Question: "How many senior persons were vaccinated and had a positive COVID test?"
Bundles: inferred_classes, vaccination, covid_test

{
  "decomposition": [
    {
      "step": 1,
      "sub_question": "Which persons are senior persons?",
      "entities": [],
      "expected_anchor_type": "covid:SeniorPerson",
      "expected_property_or_relation": "rdf:type",
      "expected_tail_type": "covid:SeniorPerson",
      "subject_change": false,
      "count_target": false,
      "notes": "Retrieve all SeniorPerson instances — subject stays ?target"
    },
    {
      "step": 2,
      "sub_question": "Which of these persons have been vaccinated?",
      "entities": [],
      "expected_anchor_type": "covid:SeniorPerson",
      "expected_property_or_relation": "covid:hasBeenVaccinated",
      "expected_tail_type": "covid:Vaccination",
      "subject_change": false,
      "count_target": false,
      "notes": "Filter vaccinated senior persons — subject stays ?target"
    },
    {
      "step": 3,
      "sub_question": "Which of these persons had a positive COVID test?",
      "entities": [],
      "expected_anchor_type": "covid:SeniorPerson",
      "expected_property_or_relation": "covid:hasCovidTest",
      "expected_tail_type": "covid:CovidTest",
      "subject_change": false,
      "count_target": false,
      "notes": "Filter to those with a COVID test — subject stays ?target"
    },
    {
      "step": 4,
      "sub_question": "Which of these COVID tests had a positive outcome?",
      "entities": [],
      "expected_anchor_type": "covid:CovidTest",
      "expected_property_or_relation": "covid:hasOutcomeTest",
      "expected_tail_type": "xsd:string",
      "subject_change": false,
      "count_target": false,
      "notes": "Filter to positive outcome — use hasOutcomeTest not hasResult"
    },
    {
      "step": 5,
      "sub_question": "COUNT how many distinct persons remain.",
      "entities": [],
      "expected_anchor_type": "covid:SeniorPerson",
      "expected_property_or_relation": "COUNT DISTINCT",
      "expected_tail_type": "xsd:integer",
      "subject_change": false,
      "count_target": false,
      "notes": "No subject_change occurred — count over ?target"
    }
  ]
}

Question: "How many contacts of persons at risk had a positive COVID test?"
Bundles: inferred_classes, contact, covid_test

{
  "decomposition": [
    {
      "step": 1,
      "sub_question": "Which persons are at risk?",
      "entities": [],
      "expected_anchor_type": "covid:PersonAtRisk",
      "expected_property_or_relation": "rdf:type",
      "expected_tail_type": "covid:PersonAtRisk",
      "subject_change": false,
      "count_target": false,
      "notes": "Retrieve all PersonAtRisk instances"
    },
    {
      "step": 2,
      "sub_question": "Who are the contact event nodes of these persons?",
      "entities": [],
      "expected_anchor_type": "covid:PersonAtRisk",
      "expected_property_or_relation": "covid:hasContact",
      "expected_tail_type": "covid:ContactPerson",
      "subject_change": true,
      "count_target": false,
      "notes": "Navigate to ContactPerson nodes — subject changes to ContactPerson"
    },
    {
      "step": 3,
      "sub_question": "Which persons do these contact nodes point to?",
      "entities": [],
      "expected_anchor_type": "covid:ContactPerson",
      "expected_property_or_relation": "covid:hasContactWith",
      "expected_tail_type": "person:Person",
      "subject_change": true,
      "count_target": false,
      "notes": "Navigate to actual contact persons via hasContactWith — subject changes to Person"
    },
    {
      "step": 4,
      "sub_question": "Which of these persons had a COVID test?",
      "entities": [],
      "expected_anchor_type": "person:Person",
      "expected_property_or_relation": "covid:hasCovidTest",
      "expected_tail_type": "covid:CovidTest",
      "subject_change": false,
      "count_target": false,
      "notes": "Filter contact persons with a COVID test — subject stays"
    },
    {
      "step": 5,
      "sub_question": "Which of these tests had a positive outcome?",
      "entities": [],
      "expected_anchor_type": "covid:CovidTest",
      "expected_property_or_relation": "covid:hasOutcomeTest",
      "expected_tail_type": "xsd:string",
      "subject_change": false,
      "count_target": false,
      "notes": "Filter to positive outcome using hasOutcomeTest"
    },
    {
      "step": 6,
      "sub_question": "COUNT how many distinct contact persons remain.",
      "entities": [],
      "expected_anchor_type": "person:Person",
      "expected_property_or_relation": "COUNT DISTINCT",
      "expected_tail_type": "xsd:integer",
      "subject_change": false,
      "count_target": true,
      "notes": "count_target=true — count last reached node after subject_change, not ?target"
    }
  ]
}

Question: "How many persons have both a positive test result and a vaccination record?"
Bundles: covid_test, vaccination, core

{
  "decomposition": [
    {
      "step": 1,
      "sub_question": "Which persons had a COVID test?",
      "entities": [],
      "expected_anchor_type": "person:Person",
      "expected_property_or_relation": "covid:hasCovidTest",
      "expected_tail_type": "covid:CovidTest",
      "subject_change": false,
      "count_target": false,
      "notes": "Filter persons with a COVID test — subject stays ?target"
    },
    {
      "step": 2,
      "sub_question": "Which of these tests had a positive outcome?",
      "entities": [],
      "expected_anchor_type": "covid:CovidTest",
      "expected_property_or_relation": "covid:hasOutcomeTest",
      "expected_tail_type": "xsd:string",
      "subject_change": false,
      "count_target": false,
      "notes": "Filter to positive outcome — subject stays ?target (filter only)"
    },
    {
      "step": 3,
      "sub_question": "Which of these persons have a vaccination record?",
      "entities": [],
      "expected_anchor_type": "person:Person",
      "expected_property_or_relation": "covid:hasBeenVaccinated",
      "expected_tail_type": "covid:Vaccination",
      "subject_change": false,
      "count_target": false,
      "notes": "Filter vaccinated persons — subject stays ?target"
    },
    {
      "step": 4,
      "sub_question": "COUNT how many distinct persons remain.",
      "entities": [],
      "expected_anchor_type": "person:Person",
      "expected_property_or_relation": "COUNT DISTINCT",
      "expected_tail_type": "xsd:integer",
      "subject_change": false,
      "count_target": false,
      "notes": "No subject_change occurred — count over ?target"
    }
  ]
}'''


def build_prompt_count(question: str, entities: list[Entity], bundles: list[Bundle]) -> str:
    anchors_block = _render_anchors(entities)
    schema_block = _render_schema(bundles)
    few_shot_block = _render_few_shot_block()
    return PROMPT_TEMPLATE.format(
        anchors_block=anchors_block,
        schema_block=schema_block,
        few_shot_block=few_shot_block,
        question=question,
    )


def _render_anchors(entities: list[Entity]) -> str:
    if not entities:
        return "- (none)"
    lines = [f"- {entity.surface} (IRI: {entity.iri}, type: {entity.type_iri})" for entity in entities]
    return "\n".join(lines)


def _render_schema(bundles: list[Bundle]) -> str:
    chunks: list[str] = []
    for bundle in bundles:
        lines = [f"[Bundle: {bundle.name}] {bundle.description}"]
        for prop in bundle.properties:
            lines.append(f"  {prop.domain} --{prop.predicate}--> {prop.range}")
        chunks.append("\n".join(lines))
    return "\n\n".join(chunks)
