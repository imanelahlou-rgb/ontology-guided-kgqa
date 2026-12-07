from __future__ import annotations

import os
import re
import logging
import time
from pathlib import Path
from typing import Any

import rdflib
from openai import OpenAI

try:
    from multi_hop.node_classifier import classify_node
except ImportError:
    def classify_node(uri: rdflib.URIRef, graph: rdflib.Graph) -> str:
        """Fallback when multi_hop is unavailable."""
        from rdflib.namespace import OWL, RDF

        if (uri, RDF.type, OWL.Class) in graph:
            return "class"
        return "instance"

log = logging.getLogger(__name__)

_COUNT_QUESTION_TYPES = frozenset({"single_hop_count", "multi_hop_count"})


def _get_openai_client() -> OpenAI:
    """Create an OpenAI client from OPENAI_API_KEY environment variable."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set. Run set_env.bat first.")
    return OpenAI(api_key=api_key)


def _default_chat_model() -> str:
    """Model for SPARQL + fallback LLM calls; override with OPENAI_CHAT_MODEL (see set_env.bat)."""
    return (os.environ.get("OPENAI_CHAT_MODEL") or "gpt-4o").strip()


def _strip_markdown_code_blocks(text: str) -> str:
    """Remove markdown code fences and return clean SPARQL text."""
    value = (text or "").strip()
    fenced = re.match(r"^\s*```(?:sparql)?\s*(.*?)\s*```\s*$", value, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return value.strip()


def generate_sparql(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
) -> str:
    """Generate a SPARQL query from system/user prompts using OpenAI.

    v8 improvements (v8_improvements.py): KGQA_SPARQL_MODEL overrides the model of this call (unset: unchanged);
    with KGQA_V8_IMPROVEMENTS=1 the schema subgraph of the linked entities is appended to the user prompt, and with
    KGQA_V8_SELF_CONSISTENCY=1 as well, three generations are voted by execution. Flags off: previous behaviour.
    """
    import v8_improvements as _v8

    resolved = _v8.sparql_model((model or "").strip() or _default_chat_model())
    user_prompt = _v8.augment_user_prompt(user_prompt)
    client = _get_openai_client()

    def _one(i: int) -> str:
        try:
            response = client.chat.completions.create(
                model=resolved,
                **_v8.sampling_kwargs(resolved, 0.0 if i == 0 else _v8.SC_TEMPERATURE),
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except Exception as exc:
            raise RuntimeError(f"OpenAI API call failed during SPARQL generation: {exc}") from exc
        content = response.choices[0].message.content if response.choices else ""
        return _strip_markdown_code_blocks(content or "")

    if _v8.self_consistency_enabled():
        return _v8.self_consistent_generate(_one)
    return _one(0)


def execute_sparql(
    sparql_query: str,
    graph: rdflib.Graph,
    known_prefixes: dict[str, str] | None = None,
) -> tuple[bool, Any, str]:
    """Execute SPARQL query on an rdflib graph."""
    from sparql_postprocess import postprocess_sparql

    import v8_improvements as _v8

    if _v8.enabled():  # v8: the graph used by self-consistency and the schema subgraph
        _v8.register_graph(graph)

    cleaned_query = postprocess_sparql(
        sparql_query,
        fallback_prefixes=known_prefixes,
    )
    if cleaned_query != sparql_query:
        log.warning(
            "SPARQL post-processing repaired PREFIX declarations before execution"
        )
    try:
        results = graph.query(cleaned_query)
        return True, results, ""
    except Exception as exc:
        return False, None, str(exc)


def correct_sparql(
    original_question: str,
    failed_sparql: str,
    error_message: str,
    model: str | None = None,
) -> str:
    """Request a corrected SPARQL query from OpenAI after execution failure."""
    import v8_improvements as _v8

    resolved = _v8.sparql_model((model or "").strip() or _default_chat_model())
    client = _get_openai_client()
    system_prompt = (
        "You are a SPARQL expert. Your task is to fix a \n"
        "SPARQL query that failed to execute. \n"
        "Return ONLY the corrected SPARQL query, \n"
        "no explanation, no markdown."
    )
    user_prompt = (
        "## Original question\n"
        f"{original_question}\n\n"
        "## Failed SPARQL query\n"
        f"{failed_sparql}\n\n"
        "## Execution error\n"
        f"{error_message}\n\n"
        "## Instructions\n"
        "Fix the SPARQL query to resolve the execution error.\n"
        "Common issues to check:\n"
        "- Missing or incorrect PREFIX declarations\n"
        "- Wrong property direction (subject/object inverted)\n"
        "- Incorrect use of rdf:type or rdfs:label\n"
        "- Missing dot at end of triple patterns\n"
        "- Incorrect COUNT structure\n"
        "- Hallucinated URIs not in the original query\n"
        "Return only the corrected SPARQL query."
    )
    try:
        response = client.chat.completions.create(
            model=resolved,
            **_v8.sampling_kwargs(resolved, 0.0),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except Exception as exc:
        raise RuntimeError(f"OpenAI API call failed during SPARQL correction: {exc}") from exc

    content = response.choices[0].message.content if response.choices else ""
    return _strip_markdown_code_blocks(content or "")


def fallback_count_from_template(anchor_uri: str, anchor_node_type: str) -> str | None:
    """
    Generate a safe COUNT query from the linked class URI without LLM.
    Used when LLM-generated COUNT SPARQL fails and correction also fails.
    """
    if anchor_node_type in ("class", "instance") and anchor_uri:
        return f"""PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
SELECT (COUNT(DISTINCT ?x) AS ?count) WHERE {{
    ?x rdf:type <{anchor_uri}> .
}}"""
    return None


def _resolve_anchor_node_type(
    anchor_uri: str,
    anchor_node_type: str | None,
    graph: rdflib.Graph,
) -> str:
    """Normalize anchor node type for COUNT template fallback."""
    explicit = str(anchor_node_type or "").strip().lower()
    if explicit in ("class", "instance"):
        return explicit
    if not anchor_uri:
        return ""
    try:
        return classify_node(rdflib.URIRef(anchor_uri), graph)
    except Exception:
        return "instance"


def fallback_llm_response(
    original_question: str,
    model: str | None = None,
) -> str:
    """Return a concise fallback answer from OpenAI when SPARQL fails for single_hop."""
    resolved = (model or "").strip() or _default_chat_model()
    client = _get_openai_client()
    system_prompt = (
        "You are a COVID-19 knowledge expert. Answer the \n"
        "question based on your general knowledge.\n"
        "Be concise and factual."
    )
    user_prompt = (
        "## Question\n"
        f"{original_question}\n\n"
        "## Instruction\n"
        "Answer the question directly and concisely."
    )
    try:
        response = client.chat.completions.create(
            model=resolved,
            temperature=0.3,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except Exception as exc:
        raise RuntimeError(f"OpenAI API call failed during fallback response: {exc}") from exc

    return (response.choices[0].message.content if response.choices else "") or ""


def run_sparql_pipeline(
    question: str,
    question_type: str,
    prompt_package: dict,
    graph: rdflib.Graph,
    anchor_uri: str | None = None,
    anchor_node_type: str | None = None,
) -> dict:
    """Run SPARQL generation, execution, correction, and fallback policy."""
    t0 = time.perf_counter()
    log.info(
        "[sparql_generation] enter | input_summary=question_type=%s question=%r",
        question_type,
        (question or "")[:80],
    )
    sparql = generate_sparql(
        system_prompt=str(prompt_package.get("system", "")),
        user_prompt=str(prompt_package.get("user", "")),
    )

    success, results, error_message = execute_sparql(sparql, graph)
    if success:
        # Generation fixes v1 (flag KGQA_GENERATION_FIXES=1): grounding check and one correction round for an
        # empty result / COUNT of 0; an empty result stays empty (no general-knowledge fallback). No-op when off.
        from sparql_guard import check_and_correct

        sparql, results, was_corrected, _guard = check_and_correct(sparql, results, prompt_package, graph)
        if was_corrected:
            return {
                "question": question,
                "question_type": question_type,
                "status": "corrected",
                "sparql": sparql,
                "answer": results,
                "error": "",
            }
        log.info(
            "[sparql_generation] exit  | output_summary=status=success sparql_head=%r elapsed=%dms",
            (sparql or "")[:80],
            int((time.perf_counter() - t0) * 1000),
        )
        return {
            "question": question,
            "question_type": question_type,
            "status": "success",
            "sparql": sparql,
            "answer": results,
            "error": "",
        }

    corrected_query = correct_sparql(
        original_question=question,
        failed_sparql=sparql,
        error_message=error_message,
    )
    corrected_success, corrected_results, corrected_error = execute_sparql(corrected_query, graph)
    if corrected_success:
        log.info(
            "[sparql_fallback] exit  | output_summary=status=corrected sparql_head=%r elapsed=%dms",
            (corrected_query or "")[:80],
            int((time.perf_counter() - t0) * 1000),
        )
        return {
            "question": question,
            "question_type": question_type,
            "status": "corrected",
            "sparql": corrected_query,
            "answer": corrected_results,
            "error": "",
        }

    if question_type == "single_hop":
        log.info(
            "[sparql_fallback] enter | input_summary=reason=%r",
            (corrected_error or error_message or "sparql_failure")[:80],
        )
        fallback_text = fallback_llm_response(original_question=question)
        log.info(
            "[sparql_fallback] exit  | output_summary=status=fallback answer_head=%r elapsed=%dms",
            (fallback_text or "")[:80],
            int((time.perf_counter() - t0) * 1000),
        )
        return {
            "question": question,
            "question_type": question_type,
            "status": "fallback",
            "sparql": None,
            "answer": fallback_text,
            "error": "",
        }

    if question_type in _COUNT_QUESTION_TYPES:
        resolved_anchor_uri = str(anchor_uri or "").strip()
        if not resolved_anchor_uri:
            resolved_anchor_uri = str(
                (prompt_package.get("anchor_uri") or "")
            ).strip()
        resolved_node_type = _resolve_anchor_node_type(
            resolved_anchor_uri,
            anchor_node_type,
            graph,
        )
        fallback_sparql = fallback_count_from_template(
            resolved_anchor_uri,
            resolved_node_type,
        )
        if fallback_sparql:
            log.warning(
                "COUNT fallback template used for question_type=%s anchor_uri=%r",
                question_type,
                resolved_anchor_uri,
            )
            fallback_success, fallback_results, fallback_error = execute_sparql(
                fallback_sparql,
                graph,
            )
            if fallback_success:
                log.info(
                    "[sparql_fallback] exit  | output_summary=status=fallback_count_template "
                    "sparql_head=%r elapsed=%dms",
                    (fallback_sparql or "")[:80],
                    int((time.perf_counter() - t0) * 1000),
                )
                return {
                    "question": question,
                    "question_type": question_type,
                    "status": "fallback_count_template",
                    "sparql": fallback_sparql,
                    "answer": fallback_results,
                    "error": "",
                }
            log.warning(
                "COUNT fallback template execution failed for anchor_uri=%r: %s",
                resolved_anchor_uri,
                fallback_error,
            )

    log.info(
        "[sparql_fallback] exit  | output_summary=status=failed error=%r elapsed=%dms",
        "SPARQL correction failed — no fallback for COUNT queries",
        int((time.perf_counter() - t0) * 1000),
    )
    return {
        "question": question,
        "question_type": question_type,
        "status": "failed",
        "sparql": corrected_query,
        "answer": None,
        "error": "SPARQL correction failed — no fallback for COUNT queries",
    }


if __name__ == "__main__":
    print("Run set_env.bat first to set OPENAI_API_KEY (and optionally OPENAI_CHAT_MODEL, default gpt-4o).")
    graph_path = Path(__file__).resolve().parent.parent / "Application" / "ontology" / "covid_inferred.ttl"
    graph = rdflib.Graph()
    graph.parse(str(graph_path))

    question = "What is the health state of person amina chraibi 2?"
    question_type = "single_hop"
    prompt_package = {
        "system": (
            "You are a SPARQL query generator for a COVID-19 ontology.\n"
            "Generate exactly one valid SPARQL SELECT query.\n"
            "Use only URIs provided in the context; do not invent URIs.\n"
            "Return only the SPARQL query."
        ),
        "user": (
            "## Prefixes\n"
            "PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>\n\n"
            "## Anchor entity\n"
            "URI: http://ontology.eil.utoronto.ca/icity/COVID#person_amina_chraibi_2\n"
            "Label: amina chraibi 2\n\n"
            "## Schema candidates\n"
            "URI: http://ontology.eil.utoronto.ca/icity/COVID#hasHealthState | Type: property | Label: hasHealthState\n\n"
            "## Instruction\n"
            "Generate a SPARQL SELECT query to answer the question."
        ),
    }

    result = run_sparql_pipeline(
        question=question,
        question_type=question_type,
        prompt_package=prompt_package,
        graph=graph,
    )
    print(result)
