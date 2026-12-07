# Multi-Hop Decomposers — Technical Documentation

This document describes the two multi-hop question decomposers used in the COVID-19 KGQA pipeline. Every statement below is derived from the source files audited for this document.

**Audited source files (actual paths in the repository):**

| User-specified path | Actual path |
|---|---|
| `System/multi_hop/query_decomposer.py` | `System/query_decomposer.py` |
| `System/multi_hop/query_decomposer_count.py` | `System/query_decomposer_count.py` |
| `System/kgqa_decomposer/decomposer_count.py` | `System/kgqa_decomposer/decomposer_count.py` |
| `System/kgqa_decomposer/decomposition/prompt_builder_count.py` | `kgqa_decomposer/decomposition/prompt_builder_count.py` (repo root) |
| `System/kgqa_decomposer/models.py` | `kgqa_decomposer/models.py` (repo root) |
| `System/kgqa_decomposer/routing/router.py` | `kgqa_decomposer/routing/router.py` (repo root) |
| `System/kgqa_decomposer/schema_bundles/registry.py` | `kgqa_decomposer/schema_bundles/registry.py` (repo root) |

Supporting pipeline code referenced for `subject_change` / `count_target` consumption: `System/multi_hop/pipeline_class_anchor.py`, `System/multi_hop/pipeline.py`, `System/multi_hop/pipeline_count.py`.

---

## 1. Overview

A **decomposer** takes a natural-language question (plus linked entities from entity linking) and splits it into an ordered sequence of simpler sub-questions. Each sub-question is intended to correspond to one RDF hop (or, for COUNT questions, to a terminal COUNT step).

**Pipeline placement:**

1. Entity linking runs first (`entity_linker.run(question)`).
2. The appropriate decomposer runs on the question + linked entities.
3. **Before path retrieval**, the pipeline checks `detect_class_anchor()` (`pipeline_class_anchor.py`). When the fast path activates (no linked **instance** entity, but a class anchor is available), path retrieval is skipped and SPARQL is generated directly from decomposition + schema bundles via `build_class_anchor_prompt()`.
4. Otherwise, the multi-hop **path retriever** walks sub-questions SQ1…SQn (for COUNT: SQ1…SQ_{n−1}; the last COUNT step is excluded from retrieval).

**Which decomposer is used:**

| Pipeline | Decomposer entry point | Source file |
|---|---|---|
| Non-COUNT multi-hop | `decompose_question()` | `System/query_decomposer.py` — called from `multi_hop/pipeline.py` |
| COUNT multi-hop | `decompose_question_count()` | `System/query_decomposer_count.py` — called from `multi_hop/pipeline_count.py` |

The non-count decomposer produces linguistic sub-questions only (`text`, `entities`, `subject_change`). The count decomposer additionally produces schema-aware decomposition steps (`expected_anchor_type`, `expected_property_or_relation`, `expected_tail_type`, `count_target`, etc.) used by the COUNT pipeline and the class-anchor fast path.

---

## 2. Decomposer without COUNT (`query_decomposer.py`)

### Entry point

```python
def decompose_question(question: str, entities: list[dict]) -> dict[str, Any]
```

- **Input `entities`:** linked entities from entity linking; each dict should have at least `"mention"`, `"uri"`, `"label"` (other keys may be present but are not used here).
- **Returns:** a dict with keys:
  - `"subquestions"`: list of dicts, each with `"text"`, `"entities"`, `"subject_change"`
  - `"subqueries"`: list of sub-question text strings (derived from `subquestions`)
  - `"validation_failed"`: present and `True` when a fallback path was taken

Run metadata is available via `get_last_decomposition_run()` (`status`, `error`, `validation_failed`, `latency_seconds`).

### LLM configuration

| Parameter | Value |
|---|---|
| Model | `gpt-4o` (`MODEL_NAME`) |
| Temperature | `0` |
| Max tokens | `1000` |
| Response format | `{"type": "json_object"}` |
| Client | `_get_openai_client()` from `sparql_generator` (reads `OPENAI_API_KEY`) |
| Messages | system = `SYSTEM_PROMPT` (with `{QUESTION}` replaced); user = JSON `{"question": ..., "entities": ...}` |

### System prompt rules (given to the LLM)

The system prompt instructs the model to decompose multi-hop questions into single-hop sub-questions. Key rules:

1. **First sub-question** must contain at least one named entity from the original question in its `entities` list.
2. **Dependent sub-questions** (pronouns / “that household”, etc.) must have `"entities": []`.
3. **New named entities** from the original question must be listed in `entities` when first introduced.
4. Use **natural language** — no meta sub-questions (“identify the entity…”, “retrieve the value…”).
5. **Reasoning depth** must match the question; single-hop → exactly one sub-question.
6. Do **not invent** entities not present in the original question.
7. **Person names** must appear in `entities` of the first sub-question that involves that person.
8. **`subject_change`** (see Section 4):
   - `true` — hop navigates FROM the current node TO a related entity (tail becomes next subject).
   - `false` — hop adds a filter/constraint on the current subject without changing it.

**Output format:**

```json
{"subquestions": [
  {"text": "...", "entities": ["..."], "subject_change": true|false}
]}
```

If the question contains **no named entity at all**, return:

```json
{"error": "no_entity_in_question"}
```

**Prompt examples** (embedded in `SYSTEM_PROMPT`):

| Input (abbreviated) | subject_change pattern |
|---|---|
| “What birth date is recorded for person mehdi mouline?” | Single hop; no `subject_change` in example |
| “What vaccination did each breakthrough infection person receive?” | Step 1: `false` (filter class); Step 2: `true` (navigate to vaccination) |
| “Which senior persons were vaccinated and also had a positive COVID test?” | Steps 1–3: all `false` (filters on same subject) |

### Validation logic

**`_validate_payload(data)`** — structural JSON checks:

- Top-level must be a dict.
- `"error": "no_entity_in_question"` → valid (triggers fallback, see below).
- `"subquestions"` must be a non-empty list.
- Each item must be a dict with non-empty string `"text"`, list `"entities"`, and boolean `"subject_change"`.

**`validate_decomposition(subquestions, original_question_entities)`** (`multi_hop/decomposition_validator.py`) — semantic checks:

1. Decomposition non-empty.
2. Each sub-question has `"text"` and `"entities"`.
3. **sq_1** must have at least one entity in `entities`.
4. All declared entities must appear in `original_question_entities` (normalized mentions from the linker payload).

### Retry logic (2 attempts)

- **Attempt 0:** send base user JSON.
- **Attempt 1:** append the previous error message and ask for a corrected JSON.
- On JSON parse / API error on attempt 0 → retry; on attempt 1 → fallback.
- On `_validate_payload` failure on attempt 0 → retry; on attempt 1 → fallback.
- On `validate_decomposition` failure on attempt 0 → retry; on attempt 1 → return best decomposition with `"validation_failed": True` and status `"fallback_with_invalid_decomposition"`.

### Fallback behavior

| Condition | Result |
|---|---|
| `"error": "no_entity_in_question"` | `_fallback_result(question)`: single sub-question with original question text, empty entities; `validation_failed=True`; status `"fallback"` |
| JSON/API failure after 2 attempts | `_fallback_result(question)` or last `best_available`; `validation_failed=True`; status `"fallback"` |
| Payload validation failure after 2 attempts | Same as above |
| `validate_decomposition` failure after 2 attempts | Return decomposition with `validation_failed=True`; status `"fallback_with_invalid_decomposition"` |

`_fallback_result` returns:

```python
{"subquestions": [{"text": question, "entities": []}], "subqueries": [question]}
```

---

## 3. Decomposer with COUNT (`query_decomposer_count.py` + `decomposer_count.py`)

### Entry point (wrapper)

```python
def decompose_question_count(question: str, entities: list[dict]) -> dict[str, Any]
```

(`System/query_decomposer_count.py`)

- Converts linker entities to `Entity` Pydantic objects (`surface`, `iri`, `type_iri`; default type `owl:NamedIndividual`).
- Dynamically loads `DecomposerCount` from `System/kgqa_decomposer/decomposer_count.py`.
- Instantiates `DecomposerCount(bundles_path, ttl_path, llm_client=LlmClient())`.
- Default paths: `data/bundles.json`, `Application/ontology/covid_inferred.ttl` (ttl path is accepted but unused: `_ = ttl_path` in `DecomposerCount.__init__`).

**Returns:**

| Key | Content |
|---|---|
| `"subquestions"` | Simplified steps: `text`, `entities`, `subject_change`, `count_target` |
| `"subqueries"` | Text of each sub-question |
| `"decomposition"` | Full steps with all schema fields (see below) |

### Core orchestrator

```python
class DecomposerCount:
    def decompose_count(self, question: str, entities: list[Entity]) -> Decomposition
```

(`System/kgqa_decomposer/decomposer_count.py`)

### How it differs from the non-count decomposer

| Aspect | Non-count | COUNT |
|---|---|---|
| Prompt | Fixed `SYSTEM_PROMPT` (NL sub-questions) | Dynamic prompt from `build_prompt_count()` with anchors + schema bundles + few-shot |
| Schema awareness | None | `expected_anchor_type`, `expected_property_or_relation`, `expected_tail_type` per step |
| Bundle routing | None | `Router.select_bundles()` before LLM call |
| Terminal step | N/A | Last step must be COUNT DISTINCT |
| `count_target` field | Absent | Present on every step |
| Output model | Plain dict | Pydantic `Decomposition` / `SubQuestion` |

### Bundle routing via `Router.select_bundles`

(`kgqa_decomposer/routing/router.py`)

```python
def select_bundles(
    self, question: str, entity_types: list[str],
    threshold: float = 0.35, max_selected: int = 3,
) -> SelectedBundles
```

**Scoring:** for each non-`core` bundle, `combined_score = 0.5 * normalized_keyword + 0.5 * embedding_score` (keyword normalized by `/3.0`, capped at 1.0).

**Primary selection (`_primary_selection`):**

- Pick bundles with `combined_score >= threshold`, up to `max_selected`.
- If none qualify → fallback: top 2 bundles by score; `weak_signal=True`.

**Entity-type rules (`_apply_entity_rules`):** may force-add bundles (e.g. `address`, `health_state`, `inferred_classes`) based on entity types and keyword sets. `"core"` is always appended to the final bundle list.

**Retry thresholds in `decompose_count`:**

| Attempt | `threshold` | `max_selected` |
|---|---|---|
| 1 | `0.35` | `3` |
| 2 (on `_validate_decomposition_structure` failure) | `0.20` | `5` |

### LLM call via `build_prompt_count`

(`kgqa_decomposer/decomposition/prompt_builder_count.py`)

- Assembles `PROMPT_TEMPLATE` with: detected anchors, relevant schema subset (from selected bundles), few-shot examples, and the question.
- Called by `_run_once_count` → `self.llm_client.complete(prompt, temperature=0.0)`.

**LLM configuration** (`kgqa_decomposer/decomposition/llm_client.py`):

| Parameter | Value |
|---|---|
| Model | `gpt-4o` |
| Temperature | `0.0` |
| Response format | `{"type": "json_object"}` |
| Messages | single user message (full prompt) |
| Rate-limit retry | up to 3 attempts with exponential backoff |

### Output structure — decomposition steps

Pydantic model `SubQuestion` (`kgqa_decomposer/models.py`):

| Field | Type | Default |
|---|---|---|
| `step` | `int` | — |
| `sub_question` | `str` | — |
| `entities` | `list[str]` | — |
| `expected_anchor_type` | `str` | — |
| `expected_property_or_relation` | `str` | — |
| `expected_tail_type` | `str` | — |
| `subject_change` | `bool` | `False` |
| `count_target` | `bool` | `False` |
| `notes` | `str` | `""` |

Wrapped in `Decomposition`: `question`, `bundles_used`, `decomposition: list[SubQuestion]`.

### Prompt rules for COUNT steps (from `prompt_builder_count.py`)

- **Rule 10:** Last step MUST be COUNT: `sub_question` starts with `"COUNT"`, `expected_property_or_relation = 'COUNT DISTINCT'`, `expected_tail_type = 'xsd:integer'`.
- **Rule 11:** `subject_change` semantics (same as non-count); **COUNT steps always have `subject_change = false`**.
- **Rule 12:** `count_target = true` ONLY on the final COUNT step AND ONLY IF at least one previous step had `subject_change = true`. Otherwise `count_target = false` on all steps.

### Structural validation

**`_validate_decomposition_steps_raw(steps)`** — on raw LLM JSON before Pydantic:

- Non-empty list; each step is a dict.
- `subject_change` and `count_target` must be booleans.
- `count_target=true` only allowed on the **last** step.
- If `sub_question` starts with `"COUNT"` (case-insensitive), `subject_change` must be `false`.

**`_validate_decomposition_structure(decomp)`** — on parsed `Decomposition`:

- Each step: integer `step`, non-empty `sub_question`, list `entities`, non-empty `expected_anchor_type`, `expected_property_or_relation`, `expected_tail_type`.
- **Last step:** `sub_question` must start with `"COUNT"`; `expected_property_or_relation` must be exactly `"COUNT DISTINCT"`; `expected_tail_type` must be `"xsd:integer"`.
- **Non-terminal steps:** must NOT start with `"COUNT"`.

On validation failure at attempt 1 → retry with lower bundle threshold; attempt 2 must pass or raises `ValueError`.

---

## 4. `subject_change` — Detailed explanation

### Semantic definition

`subject_change` marks whether a decomposition step **changes the active RDF subject** for subsequent hops:

- **`true`:** navigate FROM the current subject TO a related entity; the tail of this hop becomes the subject of the next hop.
- **`false`:** add a FILTER or CONSTRAINT on the current subject without changing it.

Both decomposers encode the same rule in their prompts. The COUNT prompt additionally states: **COUNT steps always have `subject_change = false`.**

### When to set `true` vs `false` (from prompts)

**`subject_change = true` examples (non-count prompt):**

- “What is the COVID test of this person?”
- “Who are the contacts of this person?”
- “What vaccination did this person receive?”
- “Which household does this person belong to?”

**`subject_change = false` examples (non-count prompt):**

- “Is this person a SeniorPerson?”
- “Which of these persons have been vaccinated?”
- “Which of these had a positive result?”

**COUNT prompt adds:**

- `true`: “Who are the contacts of these persons?”, “What is the result of these tests?”, etc.
- `false`: “Which of these are SeniorPersons?”, “Which of these have been vaccinated?”, “Which of these had a positive result?”

### Effect on `traversal_steps` in `build_class_anchor_context`

(`pipeline_class_anchor.py`)

```python
subject_var = "?target"
hop_index = 0
for step in decomposition_steps:
    prop = step.get("expected_property_or_relation", "")
    if prop in ("rdf:type", "COUNT DISTINCT"):
        continue                          # skipped — no hop variable allocated
    hop_index += 1
    tail_var = f"?hop_{hop_index}"
    traversal_steps.append({..., "subject_var": subject_var, "tail_var": tail_var, "subject_change": ...})
    if step.get("subject_change", False):
        subject_var = tail_var            # subject advances to tail
```

**Variable naming:**

| Variable | Role |
|---|---|
| `?target` | Initial class-anchored subject (always typed with the class constraint) |
| `?hop_1`, `?hop_2`, … | Tail variables for non-skipped hops (in order, skipping `rdf:type` and `COUNT DISTINCT`) |

**Chaining rule (also in SPARQL system prompt):**

- `subject_change=false` → next step keeps the same `subject_var`.
- `subject_change=true` → next step’s `subject_var` equals this step’s `tail_var`.

### Examples from prompt few-shots

**Correct — filters only (`subject_change=false` throughout), count `?target`:**

Question: *“How many senior persons were vaccinated and had a positive COVID test?”*

Steps 1–4 are filters (`rdf:type`, `hasBeenVaccinated`, `hasCovidTest`, `hasOutcomeTest`) — all `subject_change: false`. COUNT step: `count_target: false` → count over `?target`.

**Correct — navigation then count intermediate node (`count_target=true`):**

Question: *“How many contacts of persons at risk had a positive COVID test?”*

- Step 2 `hasContact`: `subject_change: true` (→ ContactPerson nodes)
- Step 3 `hasContactWith`: `subject_change: true` (→ contact Person nodes)
- Steps 4–5: filters, `subject_change: false`
- COUNT step: `count_target: true` — count the last node reached after `subject_change=true`, not `?target`

**Incorrect pattern (would fail validation):**

- COUNT step with `subject_change: true` → rejected by `_validate_decomposition_steps_raw`.
- `count_target: true` on a non-last step → rejected.

**Non-count example — mixed true/false:**

Question: *“What vaccination did each breakthrough infection person receive?”*

- Step 1: “Which persons are breakthrough infection persons?” → `subject_change: false`
- Step 2: “What vaccination did each of these persons receive?” → `subject_change: true`

---

## 5. `count_target` — Detailed explanation

### Semantic definition

(from `prompt_builder_count.py` rule 12)

`count_target` controls **which SPARQL variable** the terminal `COUNT(DISTINCT ?var)` aggregates over:

| Value | Meaning |
|---|---|
| `false` | Count over the original class-anchored subject **`?target`**. Used when no prior step changed the subject (all filters on `?target`). |
| `true` | Count over the **last node reached by a `subject_change=true` step**, not `?target`. Allowed **only on the final COUNT step**, and only when at least one earlier step had `subject_change=true`. |

### How the pipeline resolves `count_variable`

`build_class_anchor_context` does **not** read `count_target` directly. It receives a precomputed `count_variable` string. Resolution happens in `pipeline_count.py`:

**Class-anchor fast path** (lines ~1109–1120):

```python
_count_variable = "?target"
if count_target on last structured subquestion:
    for step in reversed(decomposition_steps[:-1]):
        if step["subject_change"]:
            _count_variable = f"?hop_{decomposition_steps.index(step) + 1}"
            break
```

**Path-retrieval path** (lines ~2064–2069):

```python
use_count_target = last structured subquestion's count_target
if use_count_target and last_subject_change_hop_var is not None:
    count_variable = last_subject_change_hop_var   # set during retrieval: f"?hop_{len(retained_chain)}"
else:
    count_variable = "?target"
```

The resolved `count_variable` is passed to `build_class_anchor_prompt(..., count_variable=..., is_count=True)`, which sets `context["count_variable"]` and instructs the SPARQL LLM to emit `SELECT (COUNT(DISTINCT {count_variable}) AS ?count)`.

### Examples determining `COUNT(DISTINCT ?variable)`

**Example A — `count_target=false` → `COUNT(DISTINCT ?target)`**

From few-shot: *“How many senior persons were vaccinated and had a positive COVID test?”*

All intermediate steps keep the subject on senior persons. Last step notes: *“No subject_change occurred — count over ?target”*. `count_target: false`.

**Example B — `count_target=true` → count last navigated node**

From few-shot: *“How many contacts of persons at risk had a positive COVID test?”*

Steps 2–3 navigate via `hasContact` and `hasContactWith` (`subject_change: true`). Last COUNT step: `count_target: true`, notes: *“count last reached node after subject_change, not ?target”*.

**Example C — navigation occurred but count still over `?target` when filters return subject**

From few-shot: *“How many persons have both a positive test result and a vaccination record?”*

Step 2 navigates to test outcome (`subject_change: true`), but step 4 filters persons with vaccination (`subject_change: false`, subject “back to ?target” per notes). COUNT: `count_target: true` with note *“subject_change occurred — count over last reached node”* — the LLM/prompt treats prior navigation as requiring `count_target=true`; downstream resolution picks the last `subject_change=true` hop variable.

---

## 6. Data flow (ASCII diagram)

```
question
  │
  ▼
entity linking  ──►  linked entities (mention, uri, label, …)
  │
  ├─── COUNT pipeline (pipeline_count.py)
  │         │
  │         ▼
  │    decompose_question_count()          [query_decomposer_count.py]
  │         │
  │         ▼
  │    DecomposerCount.decompose_count()   [kgqa_decomposer/decomposer_count.py]
  │         │  Router.select_bundles(threshold, max_selected)
  │         │  build_prompt_count(question, entities, bundles)
  │         │  LlmClient.complete(temperature=0.0)
  │         │  _validate_decomposition_steps_raw + _validate_decomposition_structure
  │         ▼
  │    decomposition steps (full schema fields + subject_change + count_target)
  │         │
  │         ├── detect_class_anchor() == True  AND  len(subquestions) > 1
  │         │        │
  │         │        ▼
  │         │   resolve count_variable from count_target + subject_change
  │         │        │
  │         │        ▼
  │         │   build_class_anchor_context()
  │         │     → traversal_steps (?target, ?hop_1, ?hop_2, … from subject_change)
  │         │     → count_variable
  │         │        │
  │         │        ▼
  │         │   build_class_anchor_prompt() → LLM SPARQL generation
  │         │
  │         └── else: path retrieval on SQ1…SQ_{n-1}
  │                  → count_variable from count_target + retained_chain
  │                  → build_prompt_multihop_count() → LLM SPARQL generation
  │
  └─── Non-COUNT pipeline (pipeline.py)
            │
            ▼
       decompose_question()               [query_decomposer.py]
            │  gpt-4o, SYSTEM_PROMPT
            │  _validate_payload + validate_decomposition
            │  2-attempt retry
            ▼
       subquestions (text, entities, subject_change)
            │
            ├── detect_class_anchor() == True  AND  len(subquestions) > 1
            │        │
            │        ▼
            │   build_class_anchor_context(decomposition_steps=[])
            │     → traversal_steps often empty (no schema fields from non-count decomposer)
            │        │
            │        ▼
            │   build_class_anchor_prompt(is_count=False) → LLM SPARQL generation
            │
            └── else: path retrieval on all subquestions
                      → build_prompt_multihop() → LLM SPARQL generation
```

---

## 7. Key differences between the two decomposers

| Aspect | Without COUNT | With COUNT |
|---|---|---|
| **Primary file** | `System/query_decomposer.py` | `System/query_decomposer_count.py` + `System/kgqa_decomposer/decomposer_count.py` |
| **Entry function** | `decompose_question()` | `decompose_question_count()` |
| **LLM model** | `gpt-4o` | `gpt-4o` (via `LlmClient`) |
| **Temperature** | `0` | `0.0` |
| **Prompt style** | Fixed system prompt + JSON user payload | Single user prompt from `build_prompt_count()` (anchors + schema + few-shot) |
| **Bundle routing** | None | `Router.select_bundles()` with keyword+embedding fusion; `"core"` always added |
| **Output fields** | `text`, `entities`, `subject_change` | Above plus `step`, `expected_anchor_type`, `expected_property_or_relation`, `expected_tail_type`, `notes` |
| **`count_target` field** | Absent | Required boolean on every step; `true` only on last step |
| **Terminal step** | None | Last step must be COUNT DISTINCT / `xsd:integer` |
| **Validation** | `_validate_payload` + `validate_decomposition` (entity rules) | `_validate_decomposition_steps_raw` + `_validate_decomposition_structure` (COUNT shape) |
| **Retry strategy** | 2 attempts; append error to user message | 2 bundle-threshold levels: `0.35/3` then `0.20/5`; re-run LLM on structure failure |
| **Fallback** | Single-subquestion fallback; may return invalid decomposition with flag | No explicit fallback — raises `ValueError` if second attempt fails validation |
| **Pipeline consumer** | `multi_hop/pipeline.py` | `multi_hop/pipeline_count.py` |

---

## 8. Known limitations and edge cases

### `subject_change` incorrectly set by the LLM

- **Filter vs navigate confusion:** Questions like “Which of these persons have been vaccinated?” should be `false`, but the LLM may set `true`, causing incorrect subject chaining in `traversal_steps` and wrong anchor propagation during path retrieval.
- **Non-count decomposer:** Early prompt examples omit `subject_change` in JSON (relying on implicit defaults); the model may omit or mis-set the field — caught by `_validate_payload` requiring a boolean.
- **COUNT steps:** If the LLM sets `subject_change=true` on a COUNT step, `_validate_decomposition_steps_raw` rejects it; triggers bundle-threshold retry.

### `count_target` vs semantic intent

- **`count_target` requires prior `subject_change=true`:** If the LLM sets `count_target=true` without any prior `subject_change=true`, validation still passes (only checks last-step placement), but resolution may not match intent.
- **Indexing mismatch (class-anchor fast path):** `build_class_anchor_context` assigns `?hop_N` only for steps whose property is not `rdf:type` or `COUNT DISTINCT`, incrementing `hop_index` sequentially. The class-anchor fast path in `pipeline_count.py` computes `?hop_{list_index + 1}` from the raw `decomposition_steps` list index. When `rdf:type` steps precede relation hops, these two schemes can refer to different variables.
- **Path-retrieval path** uses `?hop_{len(retained_chain)}` from actual retrieved hops, which may differ from decomposition-only hop numbering.

### Fallback when validation fails

| Decomposer | Behavior |
|---|---|
| **Non-count** | After 2 attempts: return single-subquestion fallback and/or last best decomposition with `validation_failed=True`; statuses `"fallback"`, `"fallback_with_invalid_decomposition"`. |
| **COUNT** | After 2 attempts at different bundle thresholds: `ValueError` propagates (no `_fallback_result` equivalent in `DecomposerCount`). |

### Other structural edge cases

- **Non-count `no_entity_in_question`:** Valid JSON but always falls back to undifferentiated single sub-question.
- **COUNT minimum sub-questions:** `pipeline_count.py` errors if fewer than 2 sub-questions (need SQ1…SQ_{n−1} + COUNT).
- **`DecomposerCount` stdout logging:** `_run_once_count` prints raw GPT-4o JSON to stdout on every attempt (may clutter eval logs).
- **Non-count class-anchor path:** `decompose_question()` does not populate `"decomposition"`; `decomposition_steps` in `pipeline.py` is typically `[]`, so `build_class_anchor_context` may produce empty `traversal_steps` even when linguistic sub-questions exist.
