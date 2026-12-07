"""COUNT multi-hop prompt builder must not index empty retained_chain."""

from __future__ import annotations

from multi_hop.prompt_builder_multihop_count import build_prompt_multihop_count

SENIOR_PERSON = "http://ontology.eil.utoronto.ca/icity/COVID#SeniorPerson"


def test_build_prompt_count_empty_chain_with_type_constraint():
    """Type-constraint-only COUNT questions used to crash on retained_chain[0]."""
    pkg = build_prompt_multihop_count(
        question="How many senior persons were vaccinated and had a positive COVID test?",
        retained_chain=[],
        entities=[{"uri": SENIOR_PERSON, "label": "Senior Person"}],
        type_constraints=[
            {
                "sq_index": 1,
                "class_uri": SENIOR_PERSON,
                "class_label": "Senior Person",
                "sq_text": "Which persons are senior persons?",
            }
        ],
        count_sq={"text": "COUNT how many distinct persons remain.", "sq_index": 3},
    )
    assert pkg["system"]
    assert pkg["user"]
    assert SENIOR_PERSON in pkg["user"] or "Senior" in pkg["user"]
