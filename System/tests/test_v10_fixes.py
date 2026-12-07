"""Offline unit tests of v10_fixes.py and its call sites (no API call; the LLM correction is mocked).
Run from System/: venv_kgqa\\Scripts\\python.exe -m pytest tests/test_v10_fixes.py -q"""
import sys
from pathlib import Path

import pytest
import rdflib

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import sparql_guard as sg  # noqa: E402
import v8_improvements as v8  # noqa: E402
import v10_fixes as v10  # noqa: E402

EX = "http://example.org/kg#"
EX2 = "http://example.org/other#"
PFX = f"PREFIX ex: <{EX}>\nPREFIX ex2: <{EX2}>\n"
TTL = f"""
@prefix ex: <{EX}> . @prefix ex2: <{EX2}> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
ex:Person a owl:Class . ex:CovidTest a owl:Class . ex:Household a owl:Class . ex:HealthState a owl:Class .
ex:ContactPerson a owl:Class . ex:Symptom a owl:Class .
ex:p1 a ex:Person ; rdfs:label "Amina Fassi" ; ex:hasCovidTest ex:t1, ex:t2 ; ex:hasState ex:s1 ;
      ex:hasContact ex:c1 ; ex:memberOf ex:household_family_0007 ; ex2:hasSymptom ex:y1 .
ex:p2 a ex:Person ; rdfs:label "Omar Rais" ; ex:hasCovidTest ex:t3 ; ex:hasState ex:s2, ex:s3 ;
      ex:memberOf ex:household_family_0007 .
ex:c1 a ex:ContactPerson ; ex:hasContactWith ex:p2 .
ex:household_family_0007 a ex:Household ; rdfs:label "Household of Amina Fassi" .
ex:t1 a ex:CovidTest . ex:t2 a ex:CovidTest . ex:t3 a ex:CovidTest .
ex:s1 a ex:HealthState . ex:s2 a ex:HealthState . ex:s3 a ex:HealthState . ex:y1 a ex:Symptom .
"""


@pytest.fixture(scope="module")
def g():
    graph = rdflib.Graph()
    graph.parse(data=TTL, format="turtle")
    return graph


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(v10.FLAG_ENV, "1")
    monkeypatch.setenv(sg.FLAG_ENV, "1")
    monkeypatch.delenv("KGQA_V8_IMPROVEMENTS", raising=False)
    monkeypatch.delenv("KGQA_V9_FIXES", raising=False)
    monkeypatch.setattr(sg, "correct_sparql_feedback", lambda pkg, prev, fb: prev)  # mocked LLM: no change


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv(v10.FLAG_ENV, raising=False)
    monkeypatch.setenv(sg.FLAG_ENV, "1")
    monkeypatch.delenv("KGQA_V8_IMPROVEMENTS", raising=False)
    monkeypatch.delenv("KGQA_V9_FIXES", raising=False)
    monkeypatch.setattr(sg, "correct_sparql_feedback", lambda pkg, prev, fb: prev)


def _val(res):
    return [str(v) for row in res for v in row][0]


def test_flag_off_by_default(monkeypatch):
    monkeypatch.delenv(v10.FLAG_ENV, raising=False)
    assert not v10.enabled()


# ---------- C1: named instance before class ----------

def test_named_instance_found_by_label():
    ents = [{"node_type": "class", "label": "Person"}, {"node_type": "instance", "label": "Amina Fassi"}]
    assert v10.named_instance_in_question(ents, "How many tests did Amina Fassi take?")["label"] == "Amina Fassi"


def test_named_instance_needs_two_words_and_an_instance():
    ents = [{"node_type": "instance", "label": "Rabat"}, {"node_type": "class", "label": "Super Spreader"}]
    assert v10.named_instance_in_question(ents, "How many super spreaders live in Rabat?") is None


def test_anchor_selector_keeps_named_instance_for_counts(monkeypatch):
    from entity_linking.anchor_selector import AnchorSelector

    ents = [{"uri": EX + "Person", "label": "Person", "mention": "persons", "operational_type": "class",
             "final_score": 0.9},
            {"uri": EX + "p1", "label": "Amina Fassi", "mention": "Amina Fassi", "operational_type": "instance",
             "final_score": 0.5}]
    q = "How many persons did Amina Fassi meet?"
    monkeypatch.delenv(v10.FLAG_ENV, raising=False)
    off = AnchorSelector().select_anchor(question=q, final_entities=[dict(e) for e in ents], property_hints=[])
    monkeypatch.setenv(v10.FLAG_ENV, "1")
    on = AnchorSelector().select_anchor(question=q, final_entities=[dict(e) for e in ents], property_hints=[])
    assert off["anchor_entity"]["uri"] == EX + "Person"
    assert on["anchor_entity"]["uri"] == EX + "p1"


def test_class_fast_path_skipped_for_named_instance(monkeypatch):
    from multi_hop.pipeline_class_anchor import detect_class_anchor

    ents = [{"node_type": "instance", "label": "Amina Fassi", "uri": EX + "p1"}]
    q = "Number of vaccination dates of Amina Fassi?"
    monkeypatch.setenv(v10.FLAG_ENV, "1")
    assert detect_class_anchor([], [], EX + "p1", ents, q)[0] is False


# ---------- C2: identifier names ----------

def test_identifier_entities(g):
    ents = v10.identifier_entities("How many health states for the residents of household family 0007?", g)
    assert [e["uri"] for e in ents] == [EX + "household_family_0007"]
    assert ents[0]["type_functional"] == "instance" and ents[0]["label"] == "Household of Amina Fassi"


def test_identifier_needs_digit_and_exact_words(g):
    assert v10.identifier_entities("How many households are there?", g) == []
    assert v10.identifier_entities("household family 00077", g) == []


# ---------- C4: counted variable ----------

def test_counted_phrase_head():
    assert v10.counted_phrase_words("Find how many COVID tests the senior persons took.") == ["covid", "test"]
    assert v10.counted_phrase_words("How many contact records persons at risk have") == ["contact", "record"]
    assert v10.counted_phrase_words("How many people did she meet?") == ["person"]


def test_align_moves_count_to_named_objects(g):
    q = PFX + "SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE { ?p a ex:Person . ?p ex:hasCovidTest ?t . }"
    new, info = v10.align_count_variable("How many COVID tests do persons have?", q, g)
    assert "COUNT(DISTINCT ?t)" in new and _val(g.query(new)) == "3"


def test_align_keeps_person_count(g):
    q = PFX + "SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE { ?p a ex:Person . ?p ex:hasCovidTest ?t . }"
    assert v10.align_count_variable("How many persons took a COVID test?", q, g)[0] is None


# ---------- C3: repair of an empty count ----------

def test_repair_same_name_other_namespace(g):
    q = PFX + "SELECT (COUNT(DISTINCT ?y) AS ?n) WHERE { ex:p1 ex:hasSymptom ?y . }"
    c = v10.repair_candidates(q, g)
    assert c and c[0]["rank"] == 0 and c[0]["value"] == "1"


def test_repair_bridge_inverse_membership(g):
    q = PFX + "SELECT (COUNT(DISTINCT ?s) AS ?n) WHERE { ex:household_family_0007 ex:hasState ?s . }"
    c = v10.repair_candidates(q, g)
    assert c[0]["rank"] == 1 and "inverse" in c[0]["kind"] and c[0]["value"] == "3"


def test_repair_bridge_contact_record(g):
    q = PFX + "SELECT (COUNT(DISTINCT ?t) AS ?n) WHERE { ex:p1 ex:hasContact ?c . ?c ex:hasCovidTest ?t . }"
    c = v10.repair_candidates(q, g)
    assert c and c[0]["value"] == "1"


def test_check_and_correct_keeps_repair_when_llm_fails(g, on):
    q = PFX + "SELECT (COUNT(DISTINCT ?s) AS ?n) WHERE { ex:household_family_0007 ex:hasState ?s . }"
    s2, res, corrected, info = sg.check_and_correct(q, g.query(q), {"system": "", "user": ""}, g)
    assert corrected and _val(res) == "3" and info.get("v10_repair_kept")


def test_check_and_correct_flag_off_unchanged(g, off):
    q = PFX + "SELECT (COUNT(DISTINCT ?s) AS ?n) WHERE { ex:household_family_0007 ex:hasState ?s . }"
    s2, res, corrected, info = sg.check_and_correct(q, g.query(q), {"system": "", "user": ""}, g)
    assert not corrected and s2 == q and "v10_repair_candidates" not in info


def test_check_and_correct_realigns_count(g, on):
    v8.set_current_question("How many COVID tests do persons have?")
    q = PFX + "SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE { ?p a ex:Person . ?p ex:hasCovidTest ?t . }"
    s2, res, corrected, info = sg.check_and_correct(q, g.query(q), {"system": "", "user": ""}, g)
    assert corrected and _val(res) == "3" and info.get("v10_count_variable_realigned")
    v8.set_current_question("")


def test_repair_feedback_text():
    fb = v10.repair_feedback([{"rank": 1, "kind": "bridge <a> then <b>", "value": "3", "query": "q"}])
    assert "GROUNDED REPAIRS" in fb and "value 3" in fb


# ── step 8: C1b (longest label) and C5 (projection) ──────────────────────────────────────────────────────────────
TTL8 = f"""
@prefix ex: <{EX}> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:Person a owl:Class . ex:CovidTest a owl:Class . ex:Day a owl:Class . ex:Result a owl:Class . ex:Vaccine a owl:Class .
ex:p1 a ex:Person ; rdfs:label "Amina Fassi" ; ex:hasCovidTest ex:t1, ex:t2 ; ex:hasBeenVaccinated ex:v1 .
ex:hh1 a ex:Household ; rdfs:label "Household of Amina Fassi" .
ex:t1 a ex:CovidTest ; ex:hasResult ex:Positive ; ex:testDay ex:d1 .
ex:t2 a ex:CovidTest ; ex:hasResult ex:Negative ; ex:testDay ex:d2 .
ex:Positive a ex:Result ; rdfs:label "Positive" . ex:Negative a ex:Result ; rdfs:label "Negative" .
ex:d1 a ex:Day ; ex:inXSDDate "2021-03-01"^^xsd:date . ex:d2 a ex:Day ; ex:inXSDDate "2021-04-01"^^xsd:date .
ex:v1 a ex:Vaccination ; ex:beginOf ex:d1 ; ex:isVaccinatedWith ex:Pfizer .
ex:Pfizer a ex:Vaccine ; rdfs:label "Pfizer" .
"""


@pytest.fixture(scope="module")
def g8():
    graph = rdflib.Graph()
    graph.parse(data=TTL8, format="turtle")
    return graph


def test_long_label_links_household_not_person(g8):
    ents = v10.long_label_entities("How many members does Household of Amina Fassi have?", g8)
    assert [e["uri"] for e in ents] == [EX + "hh1"]


def test_drop_contained_person_inside_household_label(g8):
    ents = [{"uri": EX + "p1", "label": "Amina Fassi", "type_functional": "instance"},
            {"uri": EX + "hh1", "label": "Household of Amina Fassi", "type_functional": "instance"}]
    kept = v10.drop_contained_instances(ents, "Who lives in Household of Amina Fassi?", g8)
    assert [e["uri"] for e in kept] == [EX + "hh1"]


def test_named_instance_prefers_longest_label():
    ents = [{"uri": "p", "label": "Amina Fassi", "type_functional": "instance"},
            {"uri": "h", "label": "Household of Amina Fassi", "type_functional": "instance"}]
    assert v10.named_instance_in_question(ents, "How many people are in Household of Amina Fassi?")["uri"] == "h"


def test_requested_nouns():
    assert v10.requested_nouns("List the test dates and results of Amina Fassi.") == ["date", "result"]


def test_projection_test_node_to_result(g8):
    q = PFX + "SELECT ?t WHERE { ex:p1 ex:hasCovidTest ?t . }"
    new, info = v10.align_projection("List the results of the COVID tests of Amina Fassi.", q, g8, {"ex": EX})
    assert new and sorted(str(r[0]) for r in g8.query(new)) == [EX + "Negative", EX + "Positive"]


def test_projection_day_node_to_date(g8):
    q = PFX + "SELECT ?d WHERE { ex:p1 ex:hasCovidTest ?t . ?t ex:testDay ?d . }"
    new, info = v10.align_projection("List the dates of the COVID tests of Amina Fassi.", q, g8, {"ex": EX})
    assert new and sorted(str(r[0]) for r in g8.query(new)) == ["2021-03-01", "2021-04-01"]


def test_projection_adds_missing_column(g8):
    q = PFX + "SELECT ?date WHERE { ex:p1 ex:hasBeenVaccinated ?v . ?v ex:beginOf ?d . ?d ex:inXSDDate ?date . }"
    new, info = v10.align_projection("List the vaccination dates and vaccines of Amina Fassi.", q, g8, {"ex": EX})
    assert new and [len(r) for r in g8.query(new)] == [2]


def test_projection_left_alone_when_matched(g8):
    q = PFX + "SELECT ?r WHERE { ex:p1 ex:hasCovidTest ?t . ?t ex:hasResult ?r . }"
    new, _ = v10.align_projection("List the results of the COVID tests of Amina Fassi.", q, g8, {"ex": EX})
    assert new is None


def test_projection_skips_counts(g8):
    q = PFX + "SELECT (COUNT(DISTINCT ?t) AS ?n) WHERE { ex:p1 ex:hasCovidTest ?t . }"
    assert v10.align_projection("List the results of the tests of Amina Fassi.", q, g8, {"ex": EX})[0] is None
