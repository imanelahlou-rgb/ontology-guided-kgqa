from __future__ import annotations

import json

from kgqa_decomposer.decomposition.decomposer import Decomposer
from kgqa_decomposer.models import Entity, SelectedBundles


class MockRouter:
    def select_bundles(self, question: str, entity_types: list[str], threshold: float = 0.35, max_selected: int = 3) -> SelectedBundles:
        if "birth date" in question.lower():
            names = ["person_identity", "core"]
        else:
            names = ["address", "core"]
        return SelectedBundles(names=names, scores={name: 1.0 for name in names if name != "core"}, weak_signal=False, applied_rules=[])


class MockLlmClient:
    def complete(self, prompt: str) -> str:
        if "household family 0018" in prompt:
            payload = {
                "decomposition": [
                    {
                        "step": 1,
                        "sub_question": "What is the address associated with household family 0018?",
                        "entities": ["gci-shelters-owl:household_family_0018"],
                        "expected_anchor_type": "gci-shelters-owl:Household",
                        "expected_property_or_relation": "icontact-owl:hasAddress",
                        "expected_tail_type": "icontact-owl:Address",
                        "notes": "",
                    },
                    {
                        "step": 2,
                        "sub_question": "What is the street name of that address?",
                        "entities": ["address from step 1"],
                        "expected_anchor_type": "icontact-owl:Address",
                        "expected_property_or_relation": "icontact-owl:hasStreet",
                        "expected_tail_type": "xsd:string",
                        "notes": "",
                    },
                ]
            }
        elif "household family 0035" in prompt:
            payload = {
                "decomposition": [
                    {
                        "step": 1,
                        "sub_question": "What is the address associated with household family 0035?",
                        "entities": ["gci-shelters-owl:household_family_0035"],
                        "expected_anchor_type": "gci-shelters-owl:Household",
                        "expected_property_or_relation": "icontact-owl:hasAddress",
                        "expected_tail_type": "icontact-owl:Address",
                        "notes": "",
                    },
                    {
                        "step": 2,
                        "sub_question": "What is the building number of that address?",
                        "entities": ["address from step 1"],
                        "expected_anchor_type": "icontact-owl:Address",
                        "expected_property_or_relation": "icontact-owl:hasBuilding",
                        "expected_tail_type": "xsd:string",
                        "notes": "",
                    },
                    {
                        "step": 3,
                        "sub_question": "Is that building number equal to 51?",
                        "entities": ["building number from step 2", "51"],
                        "expected_anchor_type": "xsd:string",
                        "expected_property_or_relation": "comparison",
                        "expected_tail_type": "xsd:boolean",
                        "notes": "",
                    },
                ]
            }
        elif "household family 0023" in prompt:
            payload = {
                "decomposition": [
                    {
                        "step": 1,
                        "sub_question": "What is the address associated with household family 0023?",
                        "entities": ["gci-shelters-owl:household_family_0023"],
                        "expected_anchor_type": "gci-shelters-owl:Household",
                        "expected_property_or_relation": "icontact-owl:hasAddress",
                        "expected_tail_type": "icontact-owl:Address",
                        "notes": "",
                    },
                    {
                        "step": 2,
                        "sub_question": "What is the street name of that address?",
                        "entities": ["address from step 1"],
                        "expected_anchor_type": "icontact-owl:Address",
                        "expected_property_or_relation": "icontact-owl:hasStreet",
                        "expected_tail_type": "xsd:string",
                        "notes": "",
                    },
                ]
            }
        else:
            payload = {
                "decomposition": [
                    {
                        "step": 1,
                        "sub_question": "What is the birth date node for person Adam Qadiri?",
                        "entities": ["covid:person_adam_qadiri"],
                        "expected_anchor_type": "person:Person",
                        "expected_property_or_relation": "schema1:birthDate",
                        "expected_tail_type": "time:Instant",
                        "notes": "",
                    },
                    {
                        "step": 2,
                        "sub_question": "What is the xsd:date value of that birth date instant?",
                        "entities": ["birth date instant from step 1"],
                        "expected_anchor_type": "time:Instant",
                        "expected_property_or_relation": "time:inXSDDate",
                        "expected_tail_type": "xsd:date",
                        "notes": "",
                    },
                ]
            }
        return json.dumps(payload)


def test_decomposer_acceptance_cases_with_mock_llm():
    decomposer = Decomposer(
        bundles_path="data/bundles.json",
        ttl_path="tests/fixtures/mini_kg.ttl",
        llm_client=MockLlmClient(),
        router=MockRouter(),
    )

    q36 = decomposer.decompose(
        "What is the street name of household family 0018?",
        [Entity(surface="household_family_0018", iri="gci-shelters-owl:household_family_0018", type_iri="gci-shelters-owl:Household")],
    )
    q45 = decomposer.decompose(
        "Is the building number of household family 0035 equal to 51?",
        [Entity(surface="household_family_0035", iri="gci-shelters-owl:household_family_0035", type_iri="gci-shelters-owl:Household")],
    )
    q82 = decomposer.decompose(
        "What is the street name of household family 0023?",
        [Entity(surface="household_family_0023", iri="gci-shelters-owl:household_family_0023", type_iri="gci-shelters-owl:Household")],
    )
    q19 = decomposer.decompose(
        "What is the birth date of person Adam Qadiri?",
        [Entity(surface="Adam Qadiri", iri="covid:person_adam_qadiri", type_iri="person:Person")],
    )

    assert q36.bundles_used == ["address", "core"]
    assert q45.bundles_used == ["address", "core"]
    assert q82.bundles_used == ["address", "core"]
    assert q19.bundles_used == ["person_identity", "core"]

    assert len(q36.decomposition) == 2
    assert len(q45.decomposition) == 3
    assert len(q82.decomposition) == 2
    assert len(q19.decomposition) == 2

