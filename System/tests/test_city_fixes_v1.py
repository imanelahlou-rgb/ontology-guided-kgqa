"""Offline tests of the city fixes v1 (city_fixes.py, flag KGQA_CITY_FIXES). No API call.

1. Unit tests of C1-C8 with the flag on (dev-style phrases only; no question of a test set is used).
2. Flag off = previous behaviour: every modified entry point gives exactly the output of the pre-fix code, loaded from
   the .bak_2026-12-03_pre_cityfix copies, on the questions of the dev sets and of tests v3/v4.
3. KG check: the fixed filter chain (full IRIs, icontact.owl#hasCity) returns the reference answer of dev CD001 (3).
Run from System/: venv_kgqa\\Scripts\\python.exe -m pytest tests/test_city_fixes_v1.py -q
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

SYSTEM = Path(__file__).resolve().parents[1]
ROOT = SYSTEM.parent
sys.path.insert(0, str(SYSTEM))

import city_fixes as cf  # noqa: E402

BAK = ".bak_2026-12-03_pre_cityfix"
COVID = "http://ontology.eil.utoronto.ca/icity/COVID#"


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setenv(cf.FLAG_ENV, "1")


@pytest.fixture
def flag_off(monkeypatch):
    monkeypatch.delenv(cf.FLAG_ENV, raising=False)


def _load_bak(rel: str, name: str):
    from importlib.machinery import SourceFileLoader
    path = str(SYSTEM / (rel + BAK))
    spec = importlib.util.spec_from_file_location(name, path, loader=SourceFileLoader(name, path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _questions() -> list[str]:
    out = []
    for p in (ROOT / "data" / "dev_set_city_v1.json", ROOT / "data" / "dev_set_generation_v1.json",
              ROOT / "data" / "dev_set_routing_v2.json", ROOT / "data" / "dev_set_routing_v3.json",
              ROOT / "dataset test" / "kgqa_eval_dataset_100_v3.json",
              ROOT / "dataset test" / "kgqa_eval_dataset_100_v4.json"):
        out += [r["question"] for r in json.loads(p.read_text(encoding="utf-8"))]
    return out


# ---------------------------------------------------------------- 1. unit tests (flag on)

def test_places_word_boundary_and_address(flag_on):
    assert [p["uri"] for p in cf.places_in_text("How many seniors live in Rabat?")] == [f"{COVID}Rabat"]
    assert cf.places_in_text("Count the persons of Rabatville") == []
    assert cf.places_in_text("Who lives at Boulevard Zerktouni Casablanca 3?") == []
    assert [p["uri"] for p in cf.places_in_text("persons from Tanger")] == [f"{COVID}Tangier"]


def test_literal_extractor_c7(flag_on):
    from entity_extraction.literal_extractor import extract_literal_entities
    uris = {x["uri"] for x in extract_literal_entities("Who lives at Boulevard Zerktouni Casablanca 3?")}
    assert f"{COVID}Casablanca" not in uris
    uris = {x["uri"] for x in extract_literal_entities("How many female persons live in Casablanca?")}
    assert {f"{COVID}Casablanca", "http://ontology.eil.utoronto.ca/icity/Person/female"} <= uris


def test_country_gets_has_country_c5(flag_on):
    assert cf.place_predicate(f"{COVID}Morocco") == cf.HAS_COUNTRY
    assert cf.place_predicate(f"{COVID}Rabat") == cf.HAS_CITY
    block = cf.place_filter_pattern(f"{COVID}Morocco")
    assert "hasCountry" in block and "hasCity" not in block


def test_filter_block_full_iris_c6(flag_on):
    from prompt_builder import append_city_filter_prompt_parts
    parts: list[str] = []
    append_city_filter_prompt_parts(parts, [{"uri": f"{COVID}Rabat"}])
    text = "\n".join(parts)
    assert "<ihouse:" not in text and "<icontact:" not in text
    assert f"<{cf.HOUSEHOLD_MEMBER}>" in text and f"<{cf.HAS_CITY}> <{COVID}Rabat>" in text


def test_dictionary_property_override_c4(flag_on):
    assert cf.fix_filter_value_property(f"{COVID}Rabat", "covid:hasCity", "city") == cf.HAS_CITY
    assert cf.fix_filter_value_property(f"{COVID}Morocco", "covid:hasCountry", "country") == cf.HAS_COUNTRY
    assert cf.fix_filter_value_property("http://ontology.eil.utoronto.ca/icity/Person/female", "person:hasSex", "") \
        == "person:hasSex"
    from entity_linking.pipeline_orchestrator import _filter_value_payload
    assert _filter_value_payload({"uri": f"{COVID}Tangier", "span": "tangier"})["property"] == cf.HAS_CITY


def test_routing_c3_c8(flag_on):
    from question_type_detector_v4 import detect_question_type
    for q in ("How many persons from Rabat were tested?", "Count the vaccinated people of Casablanca.",
              "Which senior persons live in Tangier?"):
        assert detect_question_type(q)[0].startswith("multi_hop"), q


def test_counted_kind(flag_on):
    assert cf.counted_kind("How many super spreaders from Tangier are vaccinated?", None, "Super Spreader") == "target"
    assert cf.counted_kind("How many households of Rabat have a senior member?", None, "Senior Person") == "household"
    assert cf.counted_kind("How many COVID tests did seniors of Rabat take?", None, "Senior Person") is None


def _steps():
    return [
        {"sub_question": "Which senior persons are members of a household?",
         "expected_property_or_relation": cf.HOUSEHOLD_MEMBER, "subject_change": True},
        {"sub_question": "What is the address of that household?",
         "expected_property_or_relation": cf.HAS_ADDRESS, "subject_change": True},
        {"sub_question": "Is the city of that address Rabat?",
         "expected_property_or_relation": cf.HAS_CITY, "subject_change": False},
        {"sub_question": "Which persons are members of these households?",
         "expected_property_or_relation": cf.HOUSEHOLD_MEMBER, "subject_change": True},
        {"sub_question": "What COVID tests did they take?",
         "expected_property_or_relation": f"{COVID}hasTest", "subject_change": True},
        {"sub_question": "Count", "expected_property_or_relation": "COUNT DISTINCT", "count_target": True},
    ]


def test_class_anchor_c1_persons(flag_on):
    from multi_hop.pipeline_class_anchor import build_class_anchor_context
    steps = _steps()[:3] + [{"sub_question": "Count", "expected_property_or_relation": "COUNT DISTINCT",
                             "count_target": True}]
    ctx = build_class_anchor_context(f"{COVID}SeniorPerson", "Senior Person", steps, [], is_count=True,
                                     extracted_literals=[{"uri": f"{COVID}Rabat"}],
                                     question="How many senior persons live in Rabat?")
    assert ctx["traversal_steps"] == []
    assert ctx["count_variable"] == "?target"
    assert ctx["place_filter"]["triple_patterns"][2].endswith(f"<{cf.HAS_CITY}> <{COVID}Rabat> .")


def test_class_anchor_c1_tests_no_reentry(flag_on):
    from multi_hop.pipeline_class_anchor import build_class_anchor_prompt
    pkg = build_class_anchor_prompt("How many COVID tests did senior persons of Rabat take?", f"{COVID}SeniorPerson",
                                    "Senior Person", _steps(), [], is_count=True,
                                    extracted_literals=[{"uri": f"{COVID}Rabat"}])
    user = pkg["user"]
    assert '"subject_var": "?target"' in user and "hasTest" in user
    assert "isMemberOfHousehold\",\n" not in user  # the household steps left the traversal
    assert "Count exactly ?hop_1." in user  # tests reached from ?target, not from the address


def test_class_anchor_c1_households(flag_on):
    from multi_hop.pipeline_class_anchor import build_class_anchor_context
    steps = _steps()[:3] + [{"sub_question": "Count", "expected_property_or_relation": "COUNT DISTINCT"}]
    ctx = build_class_anchor_context(f"{COVID}SeniorPerson", "Senior Person", steps, [], is_count=True,
                                     extracted_literals=[], question="How many households of Rabat have a senior?")
    assert ctx["count_variable"] == cf.HOUSEHOLD_VAR  # place found in the question text (no linked literal)


def test_single_hop_c2(flag_on):
    from prompt_builder import EntityLinkingResult, build_prompt
    ent = EntityLinkingResult(status="success", anchor_entity={"uri": f"{COVID}SeniorPerson", "label": "senior"},
                              other_entities=[], filter_values=[{"uri": f"{COVID}Rabat", "property": "covid:hasCity",
                                                                 "filter_role": "city"}])
    pkg = build_prompt("How many senior persons live in Rabat?", "single_hop_count", ent, [], [])
    assert f"<{cf.HAS_CITY}> <{COVID}Rabat>" in pkg["user"]
    assert "covid:hasCity" not in pkg["user"]


# ---------------------------------------------------------------- 2. flag off = previous behaviour

def test_flag_off_literal_extractor_unchanged(flag_off):
    new = importlib.import_module("entity_extraction.literal_extractor")
    old = _load_bak("entity_extraction/literal_extractor.py", "literal_extractor_old")
    for q in _questions() + ["Who lives at Boulevard Zerktouni Casablanca 3?"]:
        assert new.extract_literal_entities(q) == old.extract_literal_entities(q), q


def test_flag_off_router_unchanged(flag_off):
    new = importlib.import_module("question_type_detector_v4")
    old = _load_bak("question_type_detector_v4.py", "qtd_v4_old")
    for q in _questions():
        assert new.detect_question_type(q) == old.detect_question_type(q), q


def test_flag_off_prompts_unchanged(flag_off):
    import prompt_builder as new
    old = _load_bak("prompt_builder.py", "prompt_builder_old")
    import multi_hop.pipeline_class_anchor as ca_new
    ca_old = _load_bak("multi_hop/pipeline_class_anchor.py", "pipeline_class_anchor_old")
    lits = [[], [{"uri": f"{COVID}Rabat", "surface_form": "rabat"}], [{"uri": f"{COVID}Morocco"}]]
    for lit in lits:
        a, b = [], []
        new.append_city_filter_prompt_parts(a, lit)
        old.append_city_filter_prompt_parts(b, lit)
        assert a == b
    for gen in ("0", "1"):
        os.environ["KGQA_GENERATION_FIXES"] = gen
        try:
            for q in _questions()[:60]:
                for lit in lits:
                    for is_count in (False, True):
                        args = (q, f"{COVID}SeniorPerson", "Senior Person", _steps(), [])
                        kw = dict(is_count=is_count, extracted_literals=lit)
                        assert ca_new.build_class_anchor_prompt(*args, **kw) == ca_old.build_class_anchor_prompt(*args, **kw)
                ent = new.EntityLinkingResult(status="success", anchor_entity={"uri": f"{COVID}SeniorPerson"},
                                              other_entities=[], filter_values=[
                                                  {"uri": f"{COVID}Rabat", "property": "covid:hasCity", "filter_role": "city"}])
                for qt in ("single_hop", "single_hop_count"):
                    assert new.build_prompt(q, qt, ent, [], []) == old.build_prompt(q, qt, ent, [], [])
        finally:
            os.environ.pop("KGQA_GENERATION_FIXES", None)


def test_flag_off_filter_value_payload_unchanged(flag_off):
    from entity_linking.pipeline_orchestrator import _filter_value_payload
    assert _filter_value_payload({"uri": f"{COVID}Tangier", "span": "tangier"})["property"] == "covid:hasCity"


# ---------------------------------------------------------------- 3. KG check of the fixed chain (dev CD001)

def test_fixed_chain_on_kg_cd001():
    import rdflib
    g = rdflib.Graph()
    g.parse(str(ROOT / "Application" / "ontology" / "covid_inferred.ttl"), format="turtle")
    body = " ".join(cf.city_filter_triples(f"{COVID}Tangier"))
    q = (f"SELECT (COUNT(DISTINCT ?target) AS ?n) WHERE {{ ?target a <{COVID}SuperSpreader> ; "
         f"<{COVID}hasBeenVaccinated> ?v . {body} }}")
    assert int(next(iter(g.query(q)))[0]) == 3
    # the old block (covid:hasCity, or hasCity on Morocco) returns nothing on this graph
    assert int(next(iter(g.query(f"SELECT (COUNT(*) AS ?n) WHERE {{ ?a <{COVID}hasCity> ?c }}")))[0]) == 0
    assert int(next(iter(g.query(f"SELECT (COUNT(*) AS ?n) WHERE {{ ?a <{cf.HAS_CITY}> <{COVID}Morocco> }}")))[0]) == 0


# ---------------------------------------------------------------- 4. dev tuning (dev_set_city_v1 run 1)

def test_dev_tuning_object_count_is_tail(flag_on):
    from multi_hop.pipeline_class_anchor import build_class_anchor_context
    steps = [{"sub_question": "Which persons are senior persons?", "expected_property_or_relation": ""},
             {"sub_question": "Which of these senior persons had a COVID test?", "expected_property_or_relation": ""},
             {"sub_question": "COUNT how many distinct COVID tests remain.", "expected_property_or_relation": "COUNT DISTINCT"}]
    ctx = build_class_anchor_context(f"{COVID}SeniorPerson", "Senior Person", steps, [], is_count=True,
                                     extracted_literals=[{"uri": f"{COVID}Casablanca"}],
                                     question="Casablanca: number of COVID tests of senior persons?")
    assert ctx["count_variable"] == ctx["traversal_steps"][-1]["tail_var"]


def test_dev_tuning_value_filters(flag_on):
    block = cf.value_filters_block([{"uri": f"{COVID}Tangier"},
                                    {"uri": "http://ontology.eil.utoronto.ca/icity/Person/female"}])
    assert "<http://ontology.eil.utoronto.ca/icity/Person/hasSex> <http://ontology.eil.utoronto.ca/icity/Person/female>" in block
    assert "Tangier" not in block
    assert cf.value_filters_block([{"uri": f"{COVID}Tangier"}]) == ""
