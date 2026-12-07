# Single-Hop KGQA Pipeline (With COUNT)

Technical reference for **single-hop counting** questions: *"How many …"* / *"number of …"* answered with **`SELECT (COUNT(DISTINCT ?x) AS ?count)`** SPARQL.

**Project root:** `C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System`

---

## 1. Overview

### What it does

Same retrieval stack as non-COUNT single-hop (entity linking → schema retrieval), but **skips triple retrieval** in the default test harness, uses a **COUNT-specific prompt**, and returns a **numeric** binding for `?count`.

### When it is triggered

| Signal | Location | Rule |
|--------|----------|------|
| Test / integration | `test_pipeline_single_hop.py` → `detect_question_type()` | `"how many"` or `"number of"` in question → `single_hop_count` |
| Orchestrator | `pipeline_orchestrator._detect_question_category()` | COUNT regex → `B_count` |
| Anchor policy | `entity_linking/anchor_selector.py` | `is_count_question()` can **force class anchor** when a class candidate exists |

Multi-hop COUNT uses `multi_hop/pipeline_count.py` — not this pipeline.

---

## 2. Difference from single-hop without COUNT (delta only)

| Aspect | `single_hop` | `single_hop_count` |
|--------|----------------|---------------------|
| **Question type string** | `single_hop` | `single_hop_count` |
| **Prompt builder** | `build_prompt_single_hop()` | `build_prompt_single_hop_count()` |
| **SPARQL shape** | `SELECT DISTINCT ?var` + optional `LIMIT 1` | `SELECT (COUNT(DISTINCT ?x) AS ?count)` (mandatory) |
| **Triples in prompt** | Full 1-hop triple list | Empty list in `build_prompt()` path (`triples=[]`) |
| **Template** | N/A | `select_count_template()` → lightweight skeleton in JSON context |
| **Anchor semantics** | Instance anchor → subject of first triple | Class anchor → `?x rdf:type <CLASS>`; instance → scoped COUNT |
| **SPARQL fallback** | `fallback_llm_response()` after failed correction | **None** — `run_sparql_pipeline` returns `status: failed` |
| **City literals** | `append_city_filter_prompt_parts()` | Same 3-hop city chain instructions |

Shared modules: `hybrid_extractor`, `literal_extractor`, `pipeline_orchestrator`, `cross_encoder_reranker`, `schema_retriever`, `sparql_generator.generate_sparql` / `execute_sparql`.

---

## 3. Module-by-module description

Execution order matches the non-COUNT pipeline except where noted.

### 3.1–3.4 Entity extraction, literals, linking, reranking

Identical to [README_pipeline_single_hop.md](./README_pipeline_single_hop.md):

- `extract_mentions_hybrid()` / `extract_spans_for_chroma_retrieval()`
- `extract_literal_entities()` — cities still injected as **filter literals**, not anchors
- `EntityLinkingPipelineOrchestrator.run()` with `question_category=B_count` logged
- `rerank_span_candidates()` with class/instance/property thresholds

**COUNT-specific linking:** class anchors are preferred for count questions at anchor selection time (see `anchor_selector`).

### 3.5 Schema retrieval — `SchemaRetriever.retrieve_schema()`

Still run in `test_pipeline_single_hop.py`; critical for choosing **count target class** and properties in the prompt.

### 3.6 Triple retrieval

**Skipped** in `test_pipeline_single_hop.run_triples_retriever()` usage for COUNT: `build_prompt_single_hop_count()` receives `triples=[]` from `build_prompt()`.

### 3.7 Prompt — `prompt_builder.py`

| Function | Purpose |
|----------|---------|
| `build_prompt()` | Dispatches to `build_prompt_single_hop_count` when `question_type == "single_hop_count"` |
| `build_prompt_single_hop_count()` | COUNT system/user prompts + ontology blocks |
| `select_count_template()` | Returns minimal `COUNT(DISTINCT ?x)` skeleton (placeholders in comments) |

```380:405:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\prompt_builder.py
def build_prompt_single_hop_count(
    question: str,
    entity_result: EntityLinkingResult,
    schema_candidates: list[SchemaCandidate],
    prefixes: dict[str, str],
    count_template: str,
    extracted_literals: list[dict] | None = None,
) -> dict[str, str]:
    """Build system and user prompts for single-hop COUNT query generation."""
    system_prompt = (
        "You are a SPARQL query generator for a COVID-19 ontology.\n"
        "Generate a SPARQL COUNT query for a single-hop counting question.\n\n"
        ...
        "- Use `SELECT (COUNT(DISTINCT ?x) AS ?count)` exactly, with no variation.\n"
```

**City filter (when literal linked):**

```48:57:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\prompt_builder.py
CITY_FILTER_PATTERN = (
    "CITY FILTER — when the question filters by city, "
    "you MUST use this exact 3-hop chain:\n"
    "  ?target <ihouse:isMemberOfHousehold> ?h1 .\n"
    "  ?h1 <icontact:hasAddress> ?h2 .\n"
    "  ?h2 <icontact:hasCity> <city_uri> .\n"
    ...
)
```

### 3.8 SPARQL — `sparql_generator.run_sparql_pipeline()`

Same generate → execute → correct flow; **no third-stage fallback** when `question_type != "single_hop"`:

```211:235:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\sparql_generator.py
    if question_type == "single_hop":
        ...
        return { ..., "status": "fallback", "answer": fallback_text, ... }

    log.info(
        "[sparql_fallback] exit  | output_summary=status=failed error=%r elapsed=%dms",
        "SPARQL correction failed — no fallback for COUNT queries",
        ...
    )
```

---

## 4. COUNT query generation logic

1. Collect URIs from anchor, other entities, schema candidates → `extract_prefixes()`.
2. Build JSON context via `_build_context_json()` including `count_template`.
3. LLM must emit exactly:

```sparql
SELECT (COUNT(DISTINCT ?x) AS ?count)
WHERE {
  -- patterns from template + schema --
}
```

4. **Class-global COUNT:** `?x rdf:type <CLASS_URI> .` when anchor is a class.
5. **Instance-scoped COUNT:** anchor URI as subject of first pattern when anchor is an instance.
6. **Minimum triples rule:** prompt asks for the minimum patterns needed (avoid over-constraining).
7. **City:** mandatory 3-hop household → address → city when city literal present.

---

## 5. Error handling and fallback strategy

| Condition | Behavior |
|-----------|----------|
| Entity linking failure | `PipelineStopException` |
| SPARQL failure | `correct_sparql()` once |
| Correction failure | **`status: failed`**, `answer` empty; no NL fallback |
| Wrong count variable / missing DISTINCT | Relies on LLM + correction pass only (no deterministic repair) |
| Class vs instance mis-anchor | Can skew global vs scoped COUNT |

---

## 6. Worked example

**Question:** *"How many persons live in households located in Casablanca?"* (pattern aligned with multi-hop eval MHC_01, single-hop variant would be similar)

| Step | Output |
|------|--------|
| Type detection | `single_hop_count` |
| Literals | `Casablanca` → `covid:Casablanca` URI in `constraints_and_literals` |
| Anchor | Often `person:Person` class or instance depending on linking |
| SPARQL (reference shape) | |

```sparql
PREFIX ihouse: <http://ontology.eil.utoronto.ca/icity/Household/>
PREFIX icontact: <http://ontology.eil.utoronto.ca/icontact.owl#>
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
SELECT (COUNT(DISTINCT ?x) AS ?count)
WHERE {
  ?x ihouse:isMemberOfHousehold ?h1 .
  ?h1 icontact:hasAddress ?h2 .
  ?h2 icontact:hasCity covid:Casablanca .
}
```

| Answer | Integer binding, e.g. `196` |

---

## 7. Known limitations

- COUNT shape and target variable (`?x`) are **not validated** after generation (unlike multi-hop COUNT integer extraction in `pipeline_count`).
- `select_count_template()` does not switch between Template A/B in code (both `_COUNT_TEMPLATE_A/B` exist but `select_count_template` returns a single generic skeleton).
- No compositional planner for **COUNT + negation** (*"How many have no symptoms?"*).
- Depends on LLM compliance for DISTINCT and class vs instance anchoring.
- Triple-free prompt may miss useful 1-hop evidence that triple retrieval would provide.
- Same extraction/linking cold-start costs as non-COUNT.

---

## Related documentation

- Non-COUNT single-hop: [README_pipeline_single_hop.md](./README_pipeline_single_hop.md)
- Multi-hop COUNT: [README_pipeline_multihop_count.md](./README_pipeline_multihop_count.md)
- Shared infrastructure: [README_SINGLE_HOP_PIPELINE.md](./README_SINGLE_HOP_PIPELINE.md)
