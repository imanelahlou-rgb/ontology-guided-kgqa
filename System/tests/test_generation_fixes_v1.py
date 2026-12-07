"""Offline tests of the SPARQL generation fixes v1 (System/sparql_guard.py). No API call: the correction call is
replaced by a stub. Run from System/: venv_kgqa\\Scripts\\python.exe -m pytest tests/test_generation_fixes_v1.py -q
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from pathlib import Path

import pytest
import rdflib

SYSTEM = Path(__file__).resolve().parents[1]
if str(SYSTEM) not in sys.path:
    sys.path.insert(0, str(SYSTEM))

import sparql_guard as sg  # noqa: E402

OWL = SYSTEM.parent / "Application" / "ontology" / "covid_inferred.ttl"
PFX = (
    "PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>\n"
    "PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n"
    "PREFIX household: <http://ontology.eil.utoronto.ca/icity/Household/>\n"
    "PREFIX icontact: <http://ontology.eil.utoronto.ca/icontact.owl#>\n"
    "PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>\n"
    "PREFIX time: <http://www.w3.org/2006/time#>\n"
)
CITY_OK = PFX + (
    "SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE { ?p rdf:type covid:SuperSpreader ; household:isMemberOfHousehold ?h . "
    "?h icontact:hasAddress ?a . ?a icontact:hasCity covid:Tangier . }"
)
CITY_INVENTED = CITY_OK.replace("covid:Tangier", "<http://ontology.eil.utoronto.ca/icity/Contact/City/Tangier>")
TANGIER = "http://ontology.eil.utoronto.ca/icity/COVID#Tangier"


@pytest.fixture(scope="module")
def graph() -> rdflib.Graph:
    g = rdflib.Graph()
    g.parse(str(OWL), format="turtle")
    return g


@pytest.fixture
def fixes_on(monkeypatch):
    monkeypatch.setenv(sg.FLAG_ENV, "1")


@pytest.fixture
def fixes_off(monkeypatch):
    monkeypatch.delenv(sg.FLAG_ENV, raising=False)


# ── fix 4 ──────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("q,expected", [
    ("Is Nora Idrissi one of the senior persons?", True),
    ("Does the graph classify Omar Filali as a super spreader?", True),
    ("Can Imane Tazi be counted among the persons at risk?", True),
    ("Is Nora Idrissi male or female?", False),
    ("Did Nora Idrissi test positive or negative?", False),
    ("How many senior persons live in Rabat?", False),
    ("Which persons at risk live in Tangier?", False),
])
def test_boolean_question(q, expected):
    assert sg.is_boolean_question(q) is expected


def test_boolean_block_only_with_flag(fixes_off):
    parts: list[str] = []
    sg.append_boolean_prompt_parts(parts, "Is Nora Idrissi one of the senior persons?")
    assert parts == []


def test_boolean_block_with_flag(fixes_on):
    parts: list[str] = []
    sg.append_boolean_prompt_parts(parts, "Is Nora Idrissi one of the senior persons?")
    assert any("ASK" in p for p in parts)


# ── fix 5 helpers ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("q,expected", [
    ("Give the number of vaccination days of senior persons.", "date"),
    ("What is the count of days with a vaccination of a vaccinated person?", "date"),
    ("On how many different dates were the senior persons vaccinated?", "date"),
    ("How many distinct days had a contact event of Nora Idrissi?", "date"),
    ("How many senior persons were vaccinated?", None),
    ("Give the number of COVID tests of super spreaders residing in Tangier.", None),
])
def test_counts_literal_values(q, expected):
    assert sg.counts_literal_values(q) == expected


# ── fixes 2 and 3: grounding and empty results ────────────────────────────────────
def test_unknown_iris(graph):
    assert sg.unknown_iris(CITY_OK, graph) == []
    assert sg.unknown_iris(CITY_INVENTED, graph) == ["http://ontology.eil.utoronto.ca/icity/Contact/City/Tangier"]


def test_empty_result_detection(graph):
    assert sg.is_empty_result(graph.query(CITY_INVENTED)) is True  # COUNT = 0
    res = graph.query(CITY_OK)
    assert sg.is_empty_result(res) is False
    assert [int(r[0]) for r in res] == [3]  # result still readable after the check
    assert sg.is_empty_result(graph.query(PFX + "SELECT ?x WHERE { ?x covid:hasCity covid:Nowhere . }")) is True
    assert sg.is_empty_result(graph.query(PFX + "ASK { covid:Tangier ?p ?o . }")) is False
    assert sg.is_empty_result(graph.query(PFX + "ASK { covid:Nowhere ?p ?o . }")) is False  # 'No' is an answer


def test_check_and_correct_is_noop_without_flag(graph, fixes_off, monkeypatch):
    monkeypatch.setattr(sg, "correct_sparql_feedback", lambda *a, **k: pytest.fail("no correction without the flag"))
    res = graph.query(CITY_INVENTED)
    q, r, corrected, info = sg.check_and_correct(CITY_INVENTED, res, {"system": "", "user": ""}, graph)
    assert (q, corrected, info["correction_attempted"]) == (CITY_INVENTED, False, False)


def test_check_and_correct_keeps_a_grounded_non_empty_correction(graph, fixes_on, monkeypatch):
    seen = {}

    def stub(prompt_package, previous_sparql, feedback):
        seen["feedback"] = feedback
        return CITY_OK

    monkeypatch.setattr(sg, "correct_sparql_feedback", stub)
    q, r, corrected, info = sg.check_and_correct(CITY_INVENTED, graph.query(CITY_INVENTED), {"system": "", "user": ""}, graph)
    assert corrected is True and q == CITY_OK and [int(x[0]) for x in r] == [3]
    assert "do not exist" in seen["feedback"] and "no result" in seen["feedback"]


def test_check_and_correct_keeps_empty_answer_when_correction_does_not_help(graph, fixes_on, monkeypatch):
    calls = []
    monkeypatch.setattr(sg, "correct_sparql_feedback", lambda *a, **k: calls.append(1) or CITY_INVENTED)
    q, r, corrected, info = sg.check_and_correct(CITY_INVENTED, graph.query(CITY_INVENTED), {"system": "", "user": ""}, graph)
    assert corrected is False and q == CITY_INVENTED and len(calls) == 1  # exactly one correction round


# ── fixes 1 and 5 in the class-anchor prompt ─────────────────────────────────────
STEPS_CITY = [
    {"sub_question": "Which persons are super spreaders?", "expected_property_or_relation": "rdf:type", "subject_change": False},
    {"sub_question": "Their household?", "expected_property_or_relation": "household:isMemberOfHousehold", "subject_change": True},
    {"sub_question": "Its address?", "expected_property_or_relation": "icontact:hasAddress", "subject_change": True},
    {"sub_question": "In Tangier?", "expected_property_or_relation": "icontact:hasCity", "subject_change": False},
    {"sub_question": "COUNT", "expected_property_or_relation": "COUNT DISTINCT", "count_target": False},
]
STEPS_DATES = [
    {"sub_question": "Senior persons?", "expected_property_or_relation": "rdf:type", "subject_change": False},
    {"sub_question": "Vaccinated?", "expected_property_or_relation": "covid:hasBeenVaccinated", "subject_change": True},
    {"sub_question": "Day of the vaccination?", "expected_property_or_relation": "activity:beginOf", "subject_change": True},
    {"sub_question": "Date value?", "expected_property_or_relation": "time:inXSDDate", "subject_change": False},
    {"sub_question": "COUNT how many distinct vaccination dates.", "expected_property_or_relation": "COUNT DISTINCT", "count_target": True},
]
LITERALS = [{"surface_form": "tangier", "uri": TANGIER}]


def _load_backup_class_anchor():
    path = SYSTEM / "multi_hop" / "pipeline_class_anchor.py.bak_2026-12-03_pre_genfix"
    spec = importlib.util.spec_from_file_location("pipeline_class_anchor_pre_genfix", path,
                                                  loader=importlib.machinery.SourceFileLoader("pipeline_class_anchor_pre_genfix", str(path)))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prompt(mod, steps, question, literals, is_count=True):
    kwargs = dict(question=question, class_uri="http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader",
                  class_label="Super Spreader", decomposition_steps=steps, selected_bundles=[], is_count=is_count)
    if literals is not None:
        kwargs["extracted_literals"] = literals
    return mod.build_class_anchor_prompt(**kwargs)


def test_class_anchor_prompt_unchanged_without_flag(fixes_off):
    from multi_hop import pipeline_class_anchor as new

    old = _load_backup_class_anchor()
    q = "Give the number of super spreaders residing in Tangier."
    assert _prompt(new, STEPS_CITY, q, LITERALS) == _prompt(old, STEPS_CITY, q, None)
    q2 = "Give the number of vaccination days of senior persons."
    assert _prompt(new, STEPS_DATES, q2, []) == _prompt(old, STEPS_DATES, q2, None)


def test_class_anchor_prompt_has_city_iri_with_flag(fixes_on):
    from multi_hop import pipeline_class_anchor as new

    user = _prompt(new, STEPS_CITY, "Give the number of super spreaders residing in Tangier.", LITERALS)["user"]
    assert TANGIER in user and "CITY FILTER" in user and "context.constants" in user


def test_count_variable_for_dates(fixes_on):
    from multi_hop import pipeline_class_anchor as new

    ctx = new.build_class_anchor_context("covid:SeniorPerson", "Senior Person", STEPS_DATES, [], is_count=True,
                                         question="Give the number of vaccination days of senior persons.")
    assert ctx["count_variable"] == "?hop_3"
    steps_no_flag = [dict(s) for s in STEPS_DATES]
    steps_no_flag[-1]["count_target"] = False  # Q088-like decomposition: count_target false
    ctx2 = new.build_class_anchor_context("covid:VaccinatedPerson", "Vaccinated Person", steps_no_flag, [], is_count=True,
                                          question="What is the count of days with a vaccination of a vaccinated person?")
    assert ctx2["count_variable"] == "?hop_3"
    ctx3 = new.build_class_anchor_context("covid:SeniorPerson", "Senior Person", STEPS_DATES, [], is_count=True,
                                          question="How many senior persons were vaccinated?")
    assert ctx3["count_variable"] == "?hop_2"  # not a count of dates: previous rule kept


def test_count_variable_previous_rule_without_flag(fixes_off):
    from multi_hop import pipeline_class_anchor as new

    ctx = new.build_class_anchor_context("covid:SeniorPerson", "Senior Person", STEPS_DATES, [], is_count=True,
                                         question="Give the number of vaccination days of senior persons.")
    assert ctx["count_variable"] == "?hop_2"


# ── dev tuning 2026-12-03: fixes 3b, 4b, 5b ─────────────────────────────────────
def test_unbound_count_variables():
    q_bad = "SELECT (COUNT(DISTINCT ?hop_3) AS ?count) WHERE { ?target a covid:SuperSpreader . ?target covid:hasState ?hop_1 . }"
    q_ok = "SELECT (COUNT(DISTINCT ?hop_1) AS ?count) WHERE { ?target a covid:SuperSpreader . ?target covid:hasState ?hop_1 . }"
    q_prefix = "SELECT (COUNT(DISTINCT ?hop_1) AS ?count) WHERE { ?target covid:hasState ?hop_10 . }"
    assert sg.unbound_count_variables(q_bad) == ["?hop_3"]
    assert sg.unbound_count_variables(q_ok) == []
    assert sg.unbound_count_variables(q_prefix) == ["?hop_1"]


def test_check_and_correct_reports_unbound_count_variable(graph, fixes_on, monkeypatch):
    seen = {}
    q = PFX + ("SELECT (COUNT(DISTINCT ?hop_3) AS ?count) WHERE { ?p rdf:type covid:SuperSpreader ; "
               "household:isMemberOfHousehold ?h . }")
    monkeypatch.setattr(sg, "correct_sparql_feedback", lambda pkg, prev, fb: seen.setdefault("fb", fb) and prev)
    sg.check_and_correct(q, graph.query(q), {"system": "", "user": ""}, graph)
    assert "?hop_3" in seen["fb"] and "does not occur in the WHERE clause" in seen["fb"]


@pytest.fixture
def count_prompt():
    try:
        import prompt_builder  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"prompt_builder not importable here: {exc}")
    from prompt_builder import build_prompt_single_hop_count

    class _ER:
        anchor_entity = {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#SeniorPerson", "label": "Senior Person"}
        other_entities: list = []
        filter_values: list = []
        status = "success"

    def make(question):
        return build_prompt_single_hop_count(question=question, entity_result=_ER(), schema_candidates=[], prefixes={},
                                             count_template="SELECT (COUNT(DISTINCT ?x) AS ?count) WHERE { }")["user"]
    return make


def test_count_prompt_unchanged_without_flag(fixes_off, count_prompt):
    for q in ("How many COVID tests did the senior persons take?", "Does Karim Chraibi count as a senior person?"):
        u = count_prompt(q)
        assert "COUNTED OBJECT RULE" not in u and "ASK query" not in u


def test_count_prompt_counted_object_rule(fixes_on, count_prompt):
    u = count_prompt("How many COVID tests did the senior persons take?")
    assert "COUNTED OBJECT RULE" in u and "ASK query" not in u


def test_count_prompt_ask_for_yes_no(fixes_on, count_prompt):
    u = count_prompt("Does Karim Chraibi count as a senior person?")
    assert "ASK query" in u and "replaces the COUNT template" in u and "COUNTED OBJECT RULE" not in u
