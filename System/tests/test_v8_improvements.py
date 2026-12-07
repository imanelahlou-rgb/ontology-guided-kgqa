"""Offline unit tests of v8_improvements.py (no API call). Run from System/: venv_kgqa\\Scripts\\python.exe -m pytest
tests/test_v8_improvements.py -q"""
import os
import sys
from pathlib import Path

import pytest
import rdflib

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import v8_improvements as v8  # noqa: E402

EX = "http://example.org/kg#"
TTL = f"""
@prefix ex: <{EX}> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:Person a owl:Class . ex:Household a owl:Class . ex:CovidTest a owl:Class .
ex:p1 a ex:Person ; rdfs:label "Amina Fassi" ; ex:hasCovidTest ex:t1 ; ex:hasSex ex:female .
ex:p2 a ex:Person ; rdfs:label "Omar Rais" ; ex:hasCovidTest ex:t2 .
ex:p3 a ex:Person ; rdfs:label "Omar Rais" .
ex:h1 a ex:Household ; rdfs:label "Amina Fassi" ; ex:hasMember ex:p1 .
ex:t1 a ex:CovidTest ; ex:hasResult ex:Positive ; ex:day "2021-05-01"^^xsd:date .
ex:t2 a ex:CovidTest ; ex:hasResult ex:Negative .
"""


@pytest.fixture(scope="module")
def g():
    graph = rdflib.Graph()
    graph.parse(data=TTL, format="turtle")
    return graph


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setenv(v8.FLAG_ENV, "1")


def test_flag_off_by_default(monkeypatch):
    monkeypatch.delenv(v8.FLAG_ENV, raising=False)
    monkeypatch.delenv(v8.SC_FLAG_ENV, raising=False)
    assert not v8.enabled() and not v8.self_consistency_enabled()
    assert v8.augment_user_prompt("prompt") == "prompt"


def test_self_consistency_needs_main_flag(monkeypatch):
    monkeypatch.delenv(v8.FLAG_ENV, raising=False)
    monkeypatch.setenv(v8.SC_FLAG_ENV, "1")
    assert not v8.self_consistency_enabled()
    monkeypatch.setenv(v8.FLAG_ENV, "1")
    assert v8.self_consistency_enabled()


def test_sparql_model_override(monkeypatch):
    monkeypatch.delenv(v8.MODEL_ENV, raising=False)
    assert v8.sparql_model("gpt-4o") == "gpt-4o"
    monkeypatch.setenv(v8.MODEL_ENV, "gpt-4.1")
    assert v8.sparql_model("gpt-4o") == "gpt-4.1"


def test_reasoning_models_get_no_temperature():
    assert v8.sampling_kwargs("gpt-4.1", 0.0) == {"temperature": 0.0}
    assert v8.sampling_kwargs("gpt-5.3-codex", 0.0) == {}
    assert v8.sampling_kwargs("o3", 0.7) == {}


def test_whether_cue():
    assert v8.whether_yes_no("Check whether Amina Fassi is a senior person.")
    assert not v8.whether_yes_no("Tell me whether Amina is male or female.")
    assert not v8.whether_yes_no("List the tests of Amina Fassi.")


def test_expected_answer_type():
    assert v8.expected_answer_type("How many tests did Amina take?") == "number"
    assert v8.expected_answer_type("Is Amina Fassi a senior person?") == "boolean"
    assert v8.expected_answer_type("Show the dates of the tests of Amina.") == "date"
    assert v8.expected_answer_type("Show the tests of Amina.") is None


def test_answer_type_problem(g):
    q_count = "SELECT (COUNT(?t) AS ?n) WHERE { ?p <%shasCovidTest> ?t }" % EX
    q_list = "SELECT ?t WHERE { ?p <%shasCovidTest> ?t }" % EX
    assert v8.answer_type_problem("How many tests are there?", g.query(q_count)) is None
    assert "single number" in v8.answer_type_problem("How many tests are there?", g.query(q_list))
    q_day = "SELECT ?d WHERE { ?t <%sday> ?d }" % EX
    assert v8.answer_type_problem("Show the test dates.", g.query(q_day)) is None
    assert "dates" in v8.answer_type_problem("Show the test dates.", g.query(q_list))


def test_vocabulary_check(g):
    bad = ("PREFIX ex: <%s> SELECT ?t WHERE { ?p a ex:Persons ; ex:hasCovidTests ?t . }" % EX)
    probs = v8.vocabulary_problems(bad, g)
    roles = {(p["role"], p["iri"].rsplit("#", 1)[1]) for p in probs}
    assert roles == {("class", "Persons"), ("predicate", "hasCovidTests")}
    near = {p["iri"].rsplit("#", 1)[1]: p["nearest"] for p in probs}
    assert EX + "hasCovidTest" in near["hasCovidTests"] and EX + "Person" in near["Persons"]
    assert "nearest valid predicates" in v8.vocabulary_feedback(probs)
    good = "PREFIX ex: <%s> SELECT ?t WHERE { ?p a ex:Person ; ex:hasCovidTest ?t . }" % EX
    assert v8.vocabulary_problems(good, g) == []


def test_schema_subgraph_block(g):
    block = v8.schema_subgraph_block(f"Anchor entity URI: {EX}p1", g)
    assert f"<{EX}Person>" in block and f"<{EX}hasCovidTest>" in block and f"<{EX}hasMember>" in block
    assert v8.schema_subgraph_block("no IRI here", g) == ""


def test_shape_query_label_to_value():
    q = "SELECT ?lab WHERE { ?p ex:hasCovidTest ?t . ?t rdfs:label ?lab . }"
    assert v8.shape_query(q).startswith("SELECT ?t ")
    q2 = "SELECT ?t ?lab WHERE { ?p ex:hasCovidTest ?t . ?t rdfs:label ?lab . }"
    assert v8.shape_query(q2).startswith("SELECT ?t ")
    assert v8.shape_query("SELECT ?t WHERE { ?p ex:hasCovidTest ?t . }") is None


def test_exact_label_anchor_with_type_filter(g):
    a = v8.exact_label_anchor("List the COVID tests of Amina Fassi.", g)
    assert a and a["uri"] == EX + "p1"
    h = v8.exact_label_anchor("How many members does the household Amina Fassi have?", g)
    assert h and h["uri"] == EX + "h1"
    assert v8.exact_label_anchor("List the tests of Omar Rais.", g) is None  # two persons share the label


def test_vote():
    rows_a = [("x",)]
    rows_b = [("y",)]
    assert v8.vote([("q0", rows_a), ("q1", rows_b), ("q2", rows_b)]) == 1
    assert v8.vote([("q0", rows_a), ("q1", rows_b)]) == 0
    assert v8.vote([("q0", None), ("q1", []), ("q2", rows_b)]) == 2
    assert v8.vote([("q0", None), ("q1", None)]) == 0


def test_no_few_shot_in_module():
    src = Path(v8.__file__).read_text(encoding="utf-8")
    assert "example_bank" not in src and "few_shot_block" not in src


# ── wiring: flag-off identity and flag-on behaviour of the production call sites (stubbed client) ──
class _StubClient:
    def __init__(self, replies):
        self.calls, self._replies = [], list(replies)
        self.chat = self
        self.completions = self

    def create(self, **kw):
        from types import SimpleNamespace
        self.calls.append(kw)
        text = self._replies.pop(0) if self._replies else "SELECT ?x WHERE { ?x ?p ?o }"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


@pytest.fixture
def flags_off(monkeypatch):
    for k in (v8.FLAG_ENV, v8.SC_FLAG_ENV, v8.MODEL_ENV, "OPENAI_CHAT_MODEL"):
        monkeypatch.delenv(k, raising=False)


def test_generate_sparql_flag_off_identity(monkeypatch, flags_off):
    import sparql_generator as sg
    stub = _StubClient(["```sparql\nSELECT ?x WHERE { ?x ?p ?o }\n```"])
    monkeypatch.setattr(sg, "_get_openai_client", lambda: stub)
    out = sg.generate_sparql("SYS", "USER <http://example.org/kg#p1>")
    assert out == "SELECT ?x WHERE { ?x ?p ?o }"
    assert stub.calls == [{"model": "gpt-4o", "temperature": 0.0,
                           "messages": [{"role": "system", "content": "SYS"},
                                        {"role": "user", "content": "USER <http://example.org/kg#p1>"}]}]


def test_sparql_model_override_reaches_generation_and_correction(monkeypatch, flags_off):
    import sparql_generator as sg
    import sparql_guard
    monkeypatch.setenv(v8.MODEL_ENV, "gpt-5.3-codex")
    stub = _StubClient([])
    monkeypatch.setattr(sg, "_get_openai_client", lambda: stub)
    sg.generate_sparql("S", "U")
    sg.correct_sparql("q", "SELECT", "err")
    sparql_guard.correct_sparql_feedback({"system": "S", "user": "U"}, "SELECT", "fb")
    assert [c["model"] for c in stub.calls] == ["gpt-5.3-codex"] * 3
    assert all("temperature" not in c for c in stub.calls)


def test_generate_sparql_flag_on_appends_schema_block(monkeypatch, flags_off, g):
    import sparql_generator as sg
    monkeypatch.setenv(v8.FLAG_ENV, "1")
    v8.register_graph(g)
    stub = _StubClient([])
    monkeypatch.setattr(sg, "_get_openai_client", lambda: stub)
    sg.generate_sparql("S", f"Anchor URI: {EX}p1")
    user = stub.calls[0]["messages"][1]["content"]
    assert "SCHEMA OF THE LINKED ENTITIES" in user and "FEW-SHOT" not in user and "EXAMPLE" not in user


def test_self_consistency_votes(monkeypatch, flags_off, g):
    import sparql_generator as sg
    monkeypatch.setenv(v8.FLAG_ENV, "1")
    monkeypatch.setenv(v8.SC_FLAG_ENV, "1")
    v8.register_graph(g)
    q_a = f"SELECT ?t WHERE {{ <{EX}p1> <{EX}hasCovidTest> ?t }}"
    q_b = f"SELECT ?t WHERE {{ <{EX}p2> <{EX}hasCovidTest> ?t }}"
    stub = _StubClient([q_a, q_b, q_b])
    monkeypatch.setattr(sg, "_get_openai_client", lambda: stub)
    assert sg.generate_sparql("S", "U") == q_b
    assert len(stub.calls) == 3 and stub.calls[0]["temperature"] == 0.0 and stub.calls[1]["temperature"] == 0.7


def test_whether_only_with_flag(monkeypatch, flags_off):
    from sparql_guard import is_boolean_question
    q = "Check whether Amina Fassi is a senior person."
    assert not is_boolean_question(q)
    monkeypatch.setenv(v8.FLAG_ENV, "1")
    assert is_boolean_question(q)


def test_check_and_correct_flag_off_ignores_v8_checks(monkeypatch, flags_off, g):
    import sparql_guard
    monkeypatch.setenv("KGQA_GENERATION_FIXES", "1")
    bad_vocab = f"SELECT ?t WHERE {{ ?p <{EX}hasCovidTest> ?t . ?p a <{EX}Person> }}"
    res = g.query(bad_vocab)
    called = []
    monkeypatch.setattr(sparql_guard, "correct_sparql_feedback", lambda *a: called.append(a) or bad_vocab)
    s, r, corrected, info = sparql_guard.check_and_correct(bad_vocab, res, {"system": "", "user": ""}, g)
    assert s == bad_vocab and not corrected and not called and "v8_vocabulary_problems" in info


def test_check_and_correct_flag_on_vocab_correction(monkeypatch, flags_off, g):
    import sparql_guard
    monkeypatch.setenv("KGQA_GENERATION_FIXES", "1")
    monkeypatch.setenv(v8.FLAG_ENV, "1")
    v8.set_current_question("Show the COVID tests of Amina Fassi.")
    good = f"SELECT ?t WHERE {{ <{EX}p1> <{EX}hasCovidTest> ?t }}"
    bad = f"SELECT ?t WHERE {{ <{EX}p1> <{EX}hasCovidTest> ?t . ?t a <{EX}CovidTests> }}"
    feedback = []
    monkeypatch.setattr(sparql_guard, "correct_sparql_feedback", lambda pp, prev, fb: feedback.append(fb) or good)
    s, r, corrected, info = sparql_guard.check_and_correct(bad, g.query(bad), {"system": "", "user": ""}, g)
    assert corrected and s == good and "nearest valid classes" in feedback[0] and f"<{EX}CovidTest>" in feedback[0]


def test_check_and_correct_flag_on_answer_type(monkeypatch, flags_off, g):
    import sparql_guard
    monkeypatch.setenv("KGQA_GENERATION_FIXES", "1")
    monkeypatch.setenv(v8.FLAG_ENV, "1")
    v8.set_current_question("How many COVID tests did Amina Fassi take?")
    lst = f"SELECT ?t WHERE {{ <{EX}p1> <{EX}hasCovidTest> ?t }}"
    cnt = f"SELECT (COUNT(?t) AS ?n) WHERE {{ <{EX}p1> <{EX}hasCovidTest> ?t }}"
    monkeypatch.setattr(sparql_guard, "correct_sparql_feedback", lambda pp, prev, fb: cnt)
    s, r, corrected, info = sparql_guard.check_and_correct(lst, g.query(lst), {"system": "", "user": ""}, g)
    assert corrected and s == cnt and info["v8_answer_type_problem"]
