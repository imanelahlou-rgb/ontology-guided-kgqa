"""Offline tests of the baselines B1 and B2 (mocked LLM, no API call).
Run from System/: venv_kgqa\\Scripts\\python.exe -m pytest tests/test_baselines.py -q"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import rdflib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval" / "baselines")]
import b1_direct as b1  # noqa: E402
import b2_zero_shot_sparql as b2  # noqa: E402
import common as c  # noqa: E402

COVID = "http://ontology.eil.utoronto.ca/icity/COVID#"
PERSON = "http://ontology.eil.utoronto.ca/icity/Person/"
TTL = f"""
@prefix covid: <{COVID}> . @prefix person: <{PERSON}> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
covid:CovidTest a owl:Class . covid:hasCovidTest a owl:ObjectProperty .
person:amina a covid:Person ; rdfs:label "Amina" ; covid:hasCovidTest covid:t1, covid:t2 .
covid:t1 a covid:CovidTest ; covid:hasResult covid:Positive .
covid:t2 a covid:CovidTest ; covid:hasResult covid:Negative .
"""
ITEMS = [
    {"id": "Q1", "category": "B_count", "question": "How many tests did Amina take?",
     "sparql_query": "SELECT (COUNT(DISTINCT ?t) AS ?n) WHERE { person:amina covid:hasCovidTest ?t . }"},
    {"id": "Q2", "category": "A_list", "question": "Which results did Amina get?",
     "sparql_query": "SELECT DISTINCT ?r WHERE { person:amina covid:hasCovidTest ?t . ?t covid:hasResult ?r . }"},
]


@pytest.fixture(scope="module")
def g():
    graph = rdflib.Graph()
    graph.parse(data=TTL, format="turtle")
    return graph


def fake_create(answers):
    it = iter(answers)

    def create(**kw):
        assert kw["temperature"] == 0.0
        text = next(it)
        return SimpleNamespace(model="gpt-4o-mock", usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100),
                               choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    return create


def test_b1_parses_and_scores(g, tmp_path):
    chat = c.Chat("gpt-4o", create=fake_create(["2", "Positive ; Negative"]))
    summ = c.run("B1", ITEMS, b1.make_answer_one(chat, g), tmp_path, cap_usd=1.0, per_question_reserve_usd=0.01)
    o = summ["overall"]
    assert o["relaxed_em"] == 2 and o["A"] == 2 and o["W"] == 0 and o["M"] == 0
    assert o["cost_usd"] == pytest.approx(2 * (1000 * 2.5 + 100 * 10) / 1e6, abs=1e-4)
    assert set(summ["by_category"]) == {"A", "B"}


def test_b1_wrong_and_strict_vs_relaxed(g, tmp_path):
    chat = c.Chat("gpt-4o", create=fake_create(["3", "positive; negative"]))
    rows = [b1.make_answer_one(chat, g)(it) for it in ITEMS]
    assert c.awm(rows[0]) == "W"
    assert rows[1]["exact_match"] and not rows[1]["strict_exact_match"]  # local names match only under relaxed EM


def test_b2_executes_generated_query_without_correction(g, tmp_path):
    good = "```sparql\nSELECT (COUNT(DISTINCT ?t) AS ?n) WHERE { person:amina covid:hasCovidTest ?t . }\n```"
    bad = "SELECT ?r WHERE { person:amina covid:hasCovidTest ?t . ?t covid:hasResult ?r "  # syntax error
    calls = []
    create = fake_create([good, bad])
    chat = c.Chat("gpt-4o", create=lambda **kw: calls.append(kw) or create(**kw))
    rows = [b2.make_answer_one(chat, g)(it) for it in ITEMS]
    assert rows[0]["exact_match"] and rows[0]["sparql_status"] == "success"
    assert rows[1]["sparql_status"] == "execution_error" and c.awm(rows[1]) == "M"
    assert len(calls) == 2  # one call per question: no correction round


def test_b2_prompt_has_schema_names_but_no_instances(g):
    user = b2.build_user_prompt("How many tests did Amina take?", g)
    assert "covid:CovidTest" in user and "covid:hasCovidTest" in user
    assert "amina" not in user.split("Question:")[0].lower() and "covid:t1" not in user


def test_cap_stops_before_overspending(g, tmp_path):
    chat = c.Chat("gpt-4o", create=fake_create(["2", "x"]))
    summ = c.run("B1", ITEMS, b1.make_answer_one(chat, g), tmp_path, cap_usd=0.005, per_question_reserve_usd=0.002)
    assert summ["n_answered"] == 1 and summ["stopped"]
