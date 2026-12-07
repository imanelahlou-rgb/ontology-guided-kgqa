"""Offline unit tests of v9_fixes.py and its call sites (no API call; the LLM correction is mocked).
Run from System/: venv_kgqa\\Scripts\\python.exe -m pytest tests/test_v9_fixes.py -q"""
import sys
from pathlib import Path

import pytest
import rdflib
from rdflib import Literal, URIRef

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import sparql_guard as sg  # noqa: E402
import v9_fixes as v9  # noqa: E402

EX = "http://example.org/kg#"
PFX = f"PREFIX ex: <{EX}>\n"
TTL = f"""
@prefix ex: <{EX}> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:Person a owl:Class . ex:CovidTest a owl:Class . ex:CalendarDay a owl:Class . ex:HealthState a owl:Class .
ex:ContactPerson a owl:Class .
ex:hasState a owl:ObjectProperty . ex:hasCovidTest a owl:ObjectProperty .
ex:p1 a ex:Person ; rdfs:label "Amina Fassi" ; ex:hasCovidTest ex:t1 ; ex:hasState ex:s1, ex:s2 ;
      ex:hasContact ex:c1 .
ex:c1 a ex:ContactPerson ; ex:hasContactWith ex:p2 .
ex:p2 a ex:Person ; rdfs:label "Omar Rais" .
ex:s1 a ex:HealthState . ex:s2 a ex:HealthState .
ex:t1 a ex:CovidTest ; ex:hasOutcomeTest "Positive" ; ex:hasResult ex:Positive ; ex:beginOf ex:d1 .
ex:d1 a ex:CalendarDay ; ex:inXSDDate "2021-05-01"^^xsd:date .
"""


@pytest.fixture(scope="module")
def g():
    graph = rdflib.Graph()
    graph.parse(data=TTL, format="turtle")
    return graph


@pytest.fixture
def v9_on(monkeypatch):
    monkeypatch.setenv(v9.FLAG_ENV, "1")
    monkeypatch.setenv(sg.FLAG_ENV, "1")


@pytest.fixture
def v9_off(monkeypatch):
    monkeypatch.delenv(v9.FLAG_ENV, raising=False)
    monkeypatch.setenv(sg.FLAG_ENV, "1")


def test_flag_off_by_default(monkeypatch):
    monkeypatch.delenv(v9.FLAG_ENV, raising=False)
    assert not v9.enabled()


# ---------- fix A: empty result diagnosis ----------

def test_diagnosis_names_first_empty_pattern_and_real_predicates(g):
    q = PFX + "SELECT (COUNT(DISTINCT ?o) AS ?n) WHERE { ex:p1 ex:hasContact ?c . ?c ex:hasContact ?o . }"
    d = v9.empty_pattern_diagnosis(q, g)
    assert d and "?c ex:hasContact ?o" not in d  # IRIs are written in full
    assert f"<{EX}hasContact>" in d and "matches nothing" in d
    assert f"<{EX}hasContactWith>" in d  # the predicate the bound contact node really has
    assert "ContactPerson" in d


def test_diagnosis_is_none_when_join_not_empty(g):
    q = PFX + "SELECT ?s WHERE { ex:p1 ex:hasState ?s . FILTER(?s = ex:nothing) }"
    assert v9.empty_pattern_diagnosis(q, g) is None


def test_named_instances_skip_classes_and_properties(g):
    found = v9.named_instances([PFX + "SELECT ?x WHERE { ex:p1 ex:hasState ?x . ?x a ex:HealthState }"], g)
    assert found == [URIRef(EX + "p1")]


def test_instance_facts_list_predicates_with_counts(g):
    facts = v9.instance_facts([URIRef(EX + "p1")], g)
    assert f"<{EX}hasState> -> 2 value(s) [HealthState]" in facts


def test_check_and_correct_without_v9_sends_bare_feedback(g, v9_off, monkeypatch):
    seen = []
    monkeypatch.setattr(sg, "correct_sparql_feedback", lambda pkg, prev, fb: seen.append(fb) or prev)
    q = PFX + "SELECT ?o WHERE { ex:p1 ex:hasContact ?c . ?c ex:hasContact ?o . }"
    sg.check_and_correct(q, g.query(q), {"system": "", "user": ""}, g)
    assert len(seen) == 1 and "PATH DIAGNOSIS" not in seen[0]


def test_check_and_correct_with_v9_adds_diagnosis_and_second_round(g, v9_on, monkeypatch):
    seen = []
    good = PFX + "SELECT ?o WHERE { ex:p1 ex:hasContact ?c . ?c ex:hasContact ?o . }"
    fixed = PFX + "SELECT ?o WHERE { ex:p1 ex:hasContact ?c . ?c ex:hasContactWith ?o . }"

    def stub(pkg, prev, fb):
        seen.append(fb)
        return good if len(seen) == 1 else fixed  # first round still empty, second round correct

    monkeypatch.setattr(sg, "correct_sparql_feedback", stub)
    q, r, corrected, info = sg.check_and_correct(good, g.query(good), {"system": "", "user": ""}, g)
    assert len(seen) == 2 and "PATH DIAGNOSIS" in seen[0] and "PATH DIAGNOSIS" in seen[1]
    assert info.get("v9_second_round") is True
    assert corrected and q == fixed and [str(row[0]) for row in r] == [EX + "p2"]


def test_check_and_correct_with_v9_does_not_touch_non_empty_answers(g, v9_on, monkeypatch):
    monkeypatch.setattr(sg, "correct_sparql_feedback", lambda *a, **k: pytest.fail("no correction for a good answer"))
    q = PFX + "SELECT ?s WHERE { ex:p1 ex:hasState ?s . }"
    q2, _r, corrected, _info = sg.check_and_correct(q, g.query(q), {"system": "", "user": ""}, g)
    assert q2 == q and not corrected


# ---------- fix B: literal mid-chain anchor ----------

P1, T1, D1 = URIRef(EX + "p1"), URIRef(EX + "t1"), URIRef(EX + "d1")
HAS_TEST, OUTCOME, BEGIN, XSD_DATE = (URIRef(EX + x) for x in ("hasCovidTest", "hasOutcomeTest", "beginOf", "inXSDDate"))


def test_midchain_keeps_subject_of_literal_edge(g):
    chain = [(P1, HAS_TEST, T1, "outgoing"), (T1, OUTCOME, Literal("Positive"), "outgoing")]
    node, why = v9.literal_midchain_anchor("What is the date of this test?", chain, g)
    assert node == T1 and why.startswith("type_word_overlap")


def test_midchain_goes_back_to_the_node_named_by_the_next_subquestion(g):
    chain = [(P1, HAS_TEST, T1, "outgoing"), (T1, BEGIN, D1, "outgoing"),
             (D1, XSD_DATE, Literal("2021-05-01"), "outgoing")]
    node, _why = v9.literal_midchain_anchor("What is the outcome of this COVID test?", chain, g)
    assert node == T1


def test_midchain_without_shared_word_uses_subject_of_literal_edge(g):
    chain = [(P1, HAS_TEST, T1, "outgoing"), (T1, OUTCOME, Literal("Positive"), "outgoing")]
    node, why = v9.literal_midchain_anchor("And then?", chain, g)
    assert node == T1 and why == "subject_of_literal_edge"


def test_midchain_empty_chain(g):
    assert v9.literal_midchain_anchor("What is the date?", [], g) == (None, "no_chain_node")
