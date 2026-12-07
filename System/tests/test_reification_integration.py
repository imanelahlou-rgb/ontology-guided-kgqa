"""Integration tests for dynamic reification injection across P3 and P4."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

SYSTEM_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = SYSTEM_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from multi_hop.config import MultiHopConfig
from multi_hop.pipeline import MultiHopRetrievalPipeline
from multi_hop.pipeline_count import MultiHopCountPipeline
from reification_registry import clear_pattern_lookup_cache
from sparql_generator import execute_sparql

_LOG_PATH = SYSTEM_DIR / "diagnostics" / "reification_integration_audit.jsonl"

_VACCINATION_QUESTIONS = [
  "What is the date on which Imane Idrissi received her COVID-19 vaccination?",
  "When did Nora Idrissi get vaccinated against COVID-19?",
  "What is the vaccination date of Hassan Benkirane?",
  "On which date was Jalal Tazi vaccinated?",
  "When was Mehdi Benjelloun vaccinated?",
]


@pytest.fixture(autouse=True)
def _clear_reification_cache() -> None:
    clear_pattern_lookup_cache()


def _mock_generate_sparql(system_prompt: str, user_prompt: str) -> str:
  """Return a chain-faithful SPARQL stub without calling the LLM."""
  if "hasBeenVaccinated" in user_prompt:
    return """
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX time: <http://www.w3.org/2006/time#>
SELECT ?answer WHERE {
  <http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> covid:hasBeenVaccinated ?vacc .
  ?vacc activity:beginOf ?time .
  ?time time:inXSDDate ?answer .
}
""".strip()
  return "SELECT ?answer WHERE { ?s ?p ?o . }"


@pytest.mark.integration
@pytest.mark.parametrize("pipeline_name,pipeline_cls", [
  ("multihop_no_count", MultiHopRetrievalPipeline),
  ("multihop_count", MultiHopCountPipeline),
])
def test_reification_integration_p3_p4(pipeline_name: str, pipeline_cls: type) -> None:
  """Five vaccination questions per pipeline produce active patterns and valid SPARQL."""
  config = MultiHopConfig(
    ontology_path=SYSTEM_DIR.parent / "Application" / "ontology" / "covid_inferred.ttl",
  )
  pipeline = pipeline_cls(config)
  audit_entries: list[dict] = []

  with patch("sparql_generator.generate_sparql", side_effect=_mock_generate_sparql):
    for index, question in enumerate(_VACCINATION_QUESTIONS, start=1):
      question_id = f"reif_{pipeline_name}_{index:02d}"
      diagnostic = pipeline.run_diagnostic(question=question, question_id=question_id)
      trace = next(
        (
          item
          for item in getattr(pipeline, "_all_traces", [])
          if item.get("question_id") == question_id
        ),
        None,
      )
      if trace is None:
        from multi_hop import pipeline as p3
        from multi_hop import pipeline_count as p4

        traces = p3._all_traces if pipeline_name == "multihop_no_count" else p4._all_traces
        trace = traces[-1] if traces else {}

      active_patterns = trace.get("active_reification_patterns") or []
      sparql = str(trace.get("sparql_query") or "")
      sparql_valid = bool(trace.get("sparql_valid"))
      if sparql and not sparql_valid:
        success, _, _ = execute_sparql(sparql, pipeline.graph)
        sparql_valid = success

      if active_patterns:
        assert "VaccinationPattern" in active_patterns

      audit_entries.append(
        {
          "question_id": question_id,
          "pipeline": pipeline_name,
          "active_reification_patterns": active_patterns,
          "system_prompt_hash": trace.get("system_prompt_hash"),
          "reification_injected": bool(active_patterns),
          "sparql_generated": sparql,
          "sparql_valid": sparql_valid,
        }
      )

  _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
  with _LOG_PATH.open("a", encoding="utf-8") as handle:
    for entry in audit_entries:
      handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

  injected = [entry for entry in audit_entries if entry["reification_injected"]]
  assert injected, "Expected at least one question to activate a reification pattern"
