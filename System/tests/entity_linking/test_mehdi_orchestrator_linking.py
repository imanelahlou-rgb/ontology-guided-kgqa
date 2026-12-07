"""Full orchestrator regression for Mehdi birth-date linking (requires venv + HF + Chroma)."""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("KGQA_RUN_LINKER_INTEGRATION") != "1",
    reason="Set KGQA_RUN_LINKER_INTEGRATION=1 to run (loads Chroma + HF models).",
)


def test_mehdi_mouline_birth_date_question_retains_person_anchor() -> None:
    from entity_linking.pipeline_orchestrator import EntityLinkingPipelineOrchestrator

    orch = EntityLinkingPipelineOrchestrator()
    result = orch.run("What is the birth date of mehdi mouline?")

    assert "mehdi mouline" in (result.get("raw_spans") or []), result.get("raw_spans")
    hints = result.get("property_hints_from_typing") or []
    assert any(h.get("uri") == "http://schema.org/birthDate" for h in hints), hints

    inst_uris = {
        str(e.get("uri"))
        for e in result.get("final_entities", [])
        if str(e.get("operational_type", "")).strip().upper() == "INSTANCE"
    }
    assert inst_uris, f"expected instance URIs, got {result.get('final_entities')}"
    assert "http://schema.org/birthDate" in {str(e.get("uri")) for e in result.get("final_entities", [])}
    assert "no_valid_instance_or_class_anchor_found" not in (result.get("errors") or []), result.get("errors")
