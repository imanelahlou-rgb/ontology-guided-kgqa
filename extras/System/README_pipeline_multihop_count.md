# Multi-Hop KGQA Pipeline (With COUNT)

Technical reference for **multi-hop counting**: decomposition with a **terminal COUNT sub-question**, path retrieval on intermediate SQs only, **type constraints** for inferred classes / health states, optional **PATH C class-anchor** SPARQL, and **`SELECT (COUNT(DISTINCT ?var) AS ?count)`** with `?var` usually `?target` or `?hop_N`.

**Entry class:** `multi_hop/pipeline_count.py` → `MultiHopCountPipeline`  
**Primary method:** `run_diagnostic()`; `run_count()` for strict success-only retrieval result.

---

## 1. Overview

### What it does

Extends the non-COUNT multi-hop orchestrator (`pipeline_count.py` mirrors `pipeline.py` for retrieval) with:

1. COUNT-aware decomposition (`decompose_question_count()` → `DecomposerCount`; `ValueError` if validation fails after bundle retry — no in-pipeline fallback).
2. **Excluding** the terminal COUNT sub-question from path retrieval (`subquestions[:-1]`, ~1080–1081).
3. **`detect_class_anchor()` PATH C** — when no linked instance and `len(subquestions_for_retrieval) > 1`, skip retrieval and use `build_class_anchor_prompt(is_count=True)` with `count_variable` from `count_target` / decomposition hops (~1093–1217).
4. **Skipping** retrieval for class-type-constraint SQs; synthetic `rdf:type` hops for inferred classes; constraints injected into SPARQL prompt.
5. **CLASS→RESET** anchor realignment after skipped class SQs (with auto-typed-class shortcut, ~1288–1344).
6. **No-anchor fallback** — Person class constraint + synthetic city-filter chain when SQ1 has no anchor (~2120–2143).
7. Retrieval branch: `build_prompt_multihop_count()` + `generate_sparql` + `execute_sparql` (no `correct_sparql_multihop` / `fallback_from_chain`); PATH C allows **one** SPARQL regeneration retry on execution failure (~1147–1162).

### When it is triggered

- Eval: `multi_hop/eval_count_pipeline.py` on `data/multihop_count_test_dataset.json`.
- Code: `MultiHopCountPipeline(config).run_diagnostic(question)`.

Non-COUNT multi-hop remains in `multi_hop/pipeline.py`.

```mermaid
flowchart TB
  Q[COUNT question] --> EL[Entity linking]
  EL --> DC[decompose_question_count]
  DC --> RT[route_question]
  RT --> CA{detect_class_anchor\nno instance + multi intermediate SQ?}
  CA -->|yes| CAP[build_class_anchor_prompt\nPATH C]
  CAP --> SP2[generate_sparql + execute_sparql]
  CA -->|no| LOOP[SQ1..SQ_n-1 retrieval\nskip class SQs]
  LOOP --> CV[count_variable from\ncount_target / chain]
  CV --> PB[build_prompt_multihop_count]
  PB --> SP[generate_sparql + execute_sparql]
  SP --> INT[Integer count_value]
  SP2 --> INT
```

---

## 2. Difference from multi-hop without COUNT (delta only)

| Aspect | `pipeline.py` | `pipeline_count.py` |
|--------|---------------|---------------------|
| Decomposer | `query_decomposer.decompose_question` | `query_decomposer_count.decompose_question_count` → `DecomposerCount` |
| Sub-questions in loop | All SQs | **All except last** (terminal COUNT) |
| Min decomposition size | ≥1 | **≥2** (intermediate + COUNT) |
| Class SQ handling | Normal path retrieval | **Skip** hop; record `type_constraints` |
| After skipped class SQ | N/A | **CLASS→RESET** anchor |
| SPARQL entry | `run_sparql_pipeline_multihop` (correct + NL fallback) | `generate_sparql` + `execute_sparql` only |
| Answer | Decoded string / fallback text | **Integer** `count_value` from bindings |
| Prompt module | `prompt_builder_multihop.py` | `prompt_builder_multihop_count.py` |
| Class-anchor fast path (PATH C) | N/A | `detect_class_anchor` + `build_class_anchor_prompt(is_count=True)` (~1093–1217) |
| `count_variable` | N/A | `?target`, last `?hop_N` after subject-changing hops, or PATH C hop-skip logic (~1113–1127, ~2071–2076) |
| `INFERRED_CLASSES` | N/A | `self.inferred_class_uris = INFERRED_CLASSES` from `kgqa_whitelist` (~112) |
| SPARQL retry | Correction + NL fallback | One regen retry on PATH C execute failure only (~1147–1162) |
| Decomposer `ValueError` | Fallback single SQ | Propagates from `decompose_count()` (eval harness catches) |

Shared: entity linking, bi/cross-encoder rankers, `chain_hop_selector`, path generator, anchor selection, bundle router, inferred-class auto-type hops, `subject_change` propagation.

---

## 3. COUNT sub-question rules

### Terminal COUNT (last sub-question)

The retrieval loop **drops the last decomposition step**:

```1053:1088:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\multi_hop\pipeline_count.py
        # The last sub-question is the COUNT terminal step.
        # It is excluded from the retrieval loop — the loop
        # runs only on SQ1...SQ_{n-1}.
        ...
        elif len(subquestions) < 2:
            pipeline_trace["error"] = (
                "COUNT question must have at least 2 "
                "sub-questions (SQ1...SQn-1 + COUNT)."
            )
        else:
            # Drop the last SQ (COUNT terminal) from the loop
            subquestions_for_retrieval = subquestions[:-1]
            structured_subquestions_for_retrieval = (
                structured_subquestions[:-1]
            )
            retrieval_sq_indices = retrieval_subquestion_indices(
                len(subquestions_for_retrieval),
                class_sq_indices,
            )
```

`count_sq` is the normalized text of the last sub-question (~1050). It is passed to `build_prompt_multihop_count(count_sq=...)` (~2162) for LLM context. Type constraints are extracted from intermediate SQs only (`structured_subquestions[:-1]`, ~946–954).

### PATH C — class-anchor fast path (COUNT)

When `detect_class_anchor()` is true and there is more than one intermediate SQ (`len(subquestions_for_retrieval) > 1`), the pipeline **skips** the retrieval loop and builds SPARQL via `build_class_anchor_prompt(is_count=True)` (~1093–1217). See §7 for `count_variable` on this branch.

### `assert_count_is_terminal` invariant

There is **no** function named `assert_count_is_terminal` in the repository. The same rules are enforced structurally by:

**`System/kgqa_decomposer/decomposer_count.py` → `DecomposerCount._validate_decomposition_structure()`** (loaded by `query_decomposer_count.py` via `importlib`)

| Rule | Enforcement |
|------|-------------|
| Last step `sub_question` must start with **`COUNT`** | `last.sub_question.strip().upper().startswith("COUNT")` |
| No earlier step may start with COUNT | Loop over `steps[:-1]` |
| Last step `expected_property_or_relation` | Must be **`COUNT DISTINCT`** |
| Last step `expected_tail_type` | Must be **`xsd:integer`** |

```66:84:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\kgqa_decomposer\decomposer_count.py
        last = steps[-1]
        if not last.sub_question.strip().upper().startswith("COUNT"):
            raise ValueError(
                f"COUNT sub-question must be last. Got: '{last.sub_question[:120]}'"
            )
        for j, step in enumerate(steps[:-1], start=1):
            if step.sub_question.strip().upper().startswith("COUNT"):
                raise ValueError(
                    f"Non-terminal step {j} starts with COUNT: '{step.sub_question[:120]}'"
                )
        if last.expected_property_or_relation.strip().upper() != "COUNT DISTINCT":
            raise ValueError(
                "Last step expected_property_or_relation must be 'COUNT DISTINCT'. "
                ...
            )
```

On validation failure, `decompose_count()` retries with **expanded bundles** (threshold `0.35` → `0.20`, max bundles 3 → 5).

**Wrapper:** `query_decomposer_count.py` → `decompose_question_count()` loads `DecomposerCount` and maps steps to `{text, entities}` for the pipeline.

---

## 4. Type constraint injection

**Extraction:** `MultiHopCountPipeline._extract_type_constraints()`

Sources:

1. Linked entity URI in SQ appears in `INFERRED_CLASSES` (`self.inferred_class_uris`, ~112).
2. Decomposition step has `expected_anchor_type == "class"` or `expected_property_or_relation` is `rdf:type`, with `expected_tail` expanding to an inferred class URI.

Extraction uses intermediate sub-questions only (terminal COUNT SQ excluded, ~946–954).

**Retrieval:** SQs whose index appears in `class_sq_indices` are **skipped** (`skip_reason: class_type_constraint`); no bi-encoder / path step. Inferred classes may still append a synthetic `?target rdf:type <class>` hop via `_maybe_auto_route_inferred_class()` (~1238–1248).

**Prompt injection:** `prompt_builder_multihop_count.py` → `build_user_prompt_multihop_count()`

| Constraint kind | SPARQL pattern in prompt |
|-------------------|-------------------------|
| **Inferred / OWL class** (not in health-state set) | `?target a <class_uri> .` |
| **Health state** (`INFERRED_CLASS_URIS` health subclasses) | `?target covid:hasState ?stateVar .` + `?stateVar a <class_uri> .` |

```841:858:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\multi_hop\prompt_builder_multihop_count.py
    if type_constraints:
        prompt_parts.append("TYPE CONSTRAINTS:")
        for tc in type_constraints:
            class_uri = tc.get("class_uri", "")
            ...
            if class_uri in HEALTH_STATE_URIS:
                prompt_parts.append(
                    f"  - HEALTH STATE constraint: use\n"
                    f"      ?target covid:hasState ?stateVar .\n"
                    f"      ?stateVar a <{class_uri}> .\n"
```

**Combination rule:** When both type constraints and chain walkthrough exist, apply constraints on `?target` first, then **every** hop from retained chain starting from the same `?target`.

`INFERRED_CLASSES` in `dictionnaire/kgqa_whitelist.py` drives constraint detection (senior/at-risk/super-spreader classes, infected/recovered/non-infected health states, etc.).

---

## 5. CLASS→RESET logic

After a **skipped** class-constraint SQ (`previous_sq_was_class == True`), before the next active retrieval SQ (~1287–1344):

**Auto-typed shortcut:** If `current_anchor_node` is already in `_auto_typed_classes` (e.g. SeniorPerson from SQ1 synthetic hop), **no reset** — `just_after_class_reset` is cleared and retrieval continues with propagated `?target`.

Otherwise reset priority:

| Priority | Condition | Anchor |
|----------|-----------|--------|
| **0** (implicit) | Propagated instance still classified as `instance` | Keep `current_anchor_node` |
| **1** | Linked entity surface matches current SQ `entities` | That entity URI |
| **2** | No match | **`last_skipped_class_uri`** (class URI, not a resolved instance) |

There is **no** `_resolve_class_to_instance_for_path_retrieval` in `pipeline_count.py`.

```1288:1344:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\multi_hop\pipeline_count.py
            if previous_sq_was_class:
                if (
                    current_anchor_node is not None
                    and str(current_anchor_node) in self._auto_typed_classes
                ):
                    just_after_class_reset = False
                    previous_sq_was_class = False
                    ...
                else:
                    ...
                    # PRIORITY 2: if no SQ entity found, use the skipped class URI as anchor
                    if reset_anchor is None and last_skipped_class_uri is not None:
                        reset_anchor = rdflib.URIRef(last_skipped_class_uri)
```

**`_coerce_generic_person_class_anchor()`** (~765–784): when a generic `Person` class would replace a propagated instance anchor, keep the instance.

`subject_change` on decomposition steps gates whether the next hop’s tail becomes `current_anchor_node` (same as non-COUNT pipeline).

---

## 6. No-anchor fallback: literal extractor + CITY FILTER PATH

Triggered when SQ1 anchor selection fails (`no_anchor_fallback = True`) but literals or partial state allow SPARQL.

| Step | Behavior |
|------|----------|
| Retrieval loop | Skipped (`subquestions_for_retrieval if not no_anchor_fallback else []`) |
| Synthetic type constraint | If no chain and no constraints: inject `person:Person` class constraint |
| Synthetic retained chain | Person + `icontact:hasCity` placeholder; verbalization *"No path retrieval — use city literal filter."* |
| Prompt | `build_prompt_multihop_count()` + `append_city_filter_prompt_parts()` for city URI |
| SPARQL | Must use 3-hop city chain from prompt rules (`ihouse` → `icontact` → city) |

```2120:2143:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\multi_hop\pipeline_count.py
                if (
                    no_anchor_fallback
                    and not traced_retained_chain
                    and not sparql_type_constraints
                ):
                    sparql_type_constraints = [{ "class_uri": ".../Person/Person", ... }]
                if no_anchor_fallback and not traced_retained_chain:
                    traced_retained_chain = [
                        {
                            "hop": 1,
                            "head": "http://ontology.eil.utoronto.ca/icity/Person/Person",
                            "property_uri": "http://ontology.eil.utoronto.ca/icontact.owl#hasCity",
                            "tail": "",
                            ...
                            "verbalization": "No path retrieval — use city literal filter.",
                        }
                    ]
```

Synthetic hop uses **empty `tail`** (city filter comes from prompt / `append_city_filter_prompt_parts`, not a retrieved city URI in the chain head).

Works with `extract_literal_entities()` surfaces (Casablanca, Rabat, Tangier, Morocco).

---

## 7. SPARQL COUNT generation logic

Two SPARQL entry points:

| Branch | When | Builder | Retry |
|--------|------|---------|-------|
| **PATH C** | `detect_class_anchor` + `len(subquestions_for_retrieval) > 1` | `build_class_anchor_prompt(is_count=True)` | One regen on execute failure (~1147–1162) |
| **Retrieval** | Normal multi-hop loop completed | `build_prompt_multihop_count(..., count_variable=...)` | None |

**Builder (retrieval):** `build_prompt_multihop_count()` in `prompt_builder_multihop_count.py`  
**Executor:** `pipeline_count.run_diagnostic()` — **no** `correct_sparql_multihop`, **no** `fallback_from_chain`.

### Counted variable (`count_variable`)

Not always `?target`. Prompt templates use `SELECT (COUNT(DISTINCT {count_variable}) AS ?count)`.

| Source | Rule |
|--------|------|
| Terminal SQ `count_target: false` | `?target` |
| Terminal SQ `count_target: true` + retrieval | `last_subject_change_hop_var` (last `?hop_N` where `subject_change` was true), else `?target` (~2071–2076) |
| PATH C + `count_target` | Walk `decomposition_steps[:-1]`, skip `rdf:type` / `COUNT DISTINCT`; last `subject_change` → `?hop_{index}` (~1113–1127) |

```2071:2076:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\multi_hop\pipeline_count.py
        use_count_target = bool(count_sq_struct.get("count_target", False))
        if use_count_target and last_subject_change_hop_var is not None:
            count_variable = last_subject_change_hop_var
        else:
            count_variable = "?target"
```

### Prompt shape (retrieval path)

```sparql
SELECT (COUNT(DISTINCT ?target) AS ?count)   -- or ?hop_N per count_variable
WHERE {
  # type constraints on ?target (or counted var per rules)
  # retained_chain hops with anonymous intermediates
  # optional FILTER(SUBSTR(STR(?date), 1, 4) = "YYYY")
}
```

| Rule | Detail |
|------|--------|
| Counted variable | **`count_variable`** as above (default `?target`) |
| Class anchor (PATH C) | `build_class_anchor_prompt` — class typing + filter hops, no retained chain |
| Instance anchor | Fixed URI as subject of first hop |
| City | 3-hop chain only; never `?target icontact:hasCity` direct |
| Health state | Never `?target rdf:type InfectedState` — use `hasState` + `?stateVar a` |
| Prefixes | Fixed set in `_SPARQL_HARD_RULES_COUNT` (covid, ihouse, icontact, activity, time, person) |

**Result parsing (both branches):**

```2186:2201:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\multi_hop\pipeline_count.py
                if success and results:
                    count_value = None
                    for row in results:
                        for val in row:
                            try:
                                count_value = int(val)
                                break
```

On retrieval-path failure: `sparql_status: failed`, `final_answer: None`, warning logged — **fail loud** (no correction pass).

Few-shots: `FEW_SHOT_DB_COUNT` from `data/few_shot_multihop_count_dataset.json`, selected by `select_few_shots_count()` using `PROPERTY_PATTERNS_COUNT`.

---

## 8. Worked example (4-hop COUNT)

**Question (MHC_07):** *"How many persons living in Rabat were vaccinated in 2021?"*  
**Expected answer:** `48`

### Decomposition (dataset reference)

| SQ | Role | Text |
|----|------|------|
| 1 | Intermediate | Persons vaccinated in 2021 |
| 2 | Intermediate | Which of these live in Rabat |
| 3 | **Terminal COUNT** | COUNT distinct persons remaining |

Pipeline runs retrieval on **SQ1–SQ2 only**; SQ3 is COUNT terminal.

### Type constraints / chain

- City literal **Rabat** linked; hops may include `hasBeenVaccinated` → `beginOf` → `inXSDDate` plus household/city chain.
- Year filter in SPARQL: `FILTER(SUBSTR(STR(?date), 1, 4) = "2021")`.

### Reference SPARQL

```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX ihouse: <http://ontology.eil.utoronto.ca/icity/Household/>
PREFIX icontact: <http://ontology.eil.utoronto.ca/icontact.owl#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX time: <http://www.w3.org/2006/time#>
SELECT (COUNT(DISTINCT ?target) AS ?count)
WHERE {
  ?target covid:hasBeenVaccinated ?h1 .
  ?h1 activity:beginOf ?h2 .
  ?h2 time:inXSDDate ?date .
  ?target ihouse:isMemberOfHousehold ?h3 .
  ?h3 icontact:hasAddress ?h4 .
  ?h4 icontact:hasCity covid:Rabat .
  FILTER(SUBSTR(STR(?date), 1, 4) = "2021")
}
```

### Numeric answer

Binding `?count` → **48** (when decomposition, retrieval, and LLM align).

---

## 9. Patterns covered (6/10) and known failure cases

Eval source: `System/diagnostics/eval_count_results_20260515_212549.jsonl` (10 questions, `eval_count_pipeline.py`).

### Summary

| Result | Count |
|--------|-------|
| **Match** | **6 / 10 (60%)** |
| Mismatch / error | 4 / 10 |

### Per-question (latest eval)

| ID | Pattern | Expected | Got | Status |
|----|---------|----------|-----|--------|
| MHC_01 | `count_persons_by_city` | 196 | 196 | ✓ |
| MHC_02 | `count_persons_by_address` | 8 | 200 | ✗ Wrong filter (city Rabat instead of address URI) |
| MHC_03 | `count_class_by_city` | 36 | 36 | ✓ |
| MHC_04 | `count_class_by_city` | 3 | 3 | ✓ |
| MHC_05 | `count_state_by_city` | 34 | 34 | ✓ |
| MHC_06 | `count_state_by_city` | 25 | 25 | ✓ |
| MHC_07 | `count_vaccinated_by_year_city` | 48 | 48 | ✓ |
| MHC_08 | `count_tested_by_year_city` | 101 | `2021-12-06` | ✗ Retrieval stopped early; literal date as `final_answer`, no SPARQL |
| MHC_09 | `count_contacted_by_class` | 98 | 0 | ✗ Wrong contact pattern (`hasContact` loop, not `hasContactWith`) |
| MHC_10 | `count_infections_by_year` | 11 | 0 | ✗ Hallucinated chain (manifestation URI, wrong properties) |

### Covered patterns (6)

1. **City-only COUNT** (Casablanca persons) — including no-anchor + Person class fallback.  
2. **Inferred class + city** (SeniorPerson, SuperSpreader).  
3. **Health state + city** (InfectedState, InfectedStateAsymptomatic).  
4. **Vaccination date + year FILTER + city** (4-hop).  

### Known failure modes (4)

| Failure | Cause in code path |
|---------|-------------------|
| **Address-specific COUNT** (MHC_02) | Address surface linking weak; LLM defaults to city Rabat filter instead of `hasAddress <address_uri>` |
| **Test + year mid-chain literal** (MHC_08) | `derive_next_anchor` sets `final_answer` from date literal before COUNT SPARQL; pipeline may exit without COUNT query |
| **Contact chain** (MHC_09) | Retrieved path / LLM uses wrong predicates; reference needs `?ss` super-spreader + `hasContactWith ?target` |
| **Infection year COUNT** (MHC_10) | Decomposition over-splits dates; path retrieval attaches to wrong manifestation instance; no SPARQL repair |

### Additional limitations

- No SPARQL correction pass on the **retrieval** branch (unlike non-COUNT multi-hop); PATH C only gets a single execute-time retry.
- Decomposition `ValueError` ends the run (no single-SQ fallback inside `pipeline_count.py`).
- Decomposition step count can exceed dataset `num_hops` (extra date SQs).
- `DecomposerCount` validation does not run SPARQL ASK on intermediate steps.
- CLASS→RESET priority 2 uses the **skipped class URI**, not a concrete instance — may weaken path retrieval for the next SQ.
- **MHC_08:** mid-chain `derive_next_anchor` can set `final_answer` from a date literal before COUNT SPARQL runs.
- Integer parse only — no float/boolean COUNT.

---

## Module reference (COUNT-specific)

| Module | File | Key symbols |
|--------|------|-------------|
| Orchestrator | `multi_hop/pipeline_count.py` | `MultiHopCountPipeline`, `_extract_type_constraints`, `run_diagnostic` |
| Class-anchor prompts | `multi_hop/pipeline_class_anchor.py` | `detect_class_anchor`, `build_class_anchor_prompt` |
| Chain selection | `multi_hop/chain_hop_selector.py` | `retrieval_subquestion_indices`, hop selection |
| Decomposer API | `query_decomposer_count.py` | `decompose_question_count` |
| Decomposer core | `System/kgqa_decomposer/decomposer_count.py` | `DecomposerCount.decompose_count`, `_validate_decomposition_structure` |
| COUNT prompts | `multi_hop/prompt_builder_multihop_count.py` | `build_prompt_multihop_count`, `build_system_prompt_multihop_count` |
| Eval | `multi_hop/eval_count_pipeline.py` | `main()` |
| Dataset | `data/multihop_count_test_dataset.json` | MHC_01–MHC_10 |

Shared entity modules: `entity_extraction/hybrid_extractor.py`, `literal_extractor.py`, `entity_linking/pipeline_orchestrator.py`, `entity_linking/cross_encoder_reranker.py`.

---

## Related documentation

- Non-COUNT multi-hop: [README_pipeline_multihop.md](./README_pipeline_multihop.md)
- Decomposers (COUNT vs non-COUNT): [multi_hop/README_DECOMPOSERS.md](./multi_hop/README_DECOMPOSERS.md)
- Single-hop COUNT: [README_pipeline_single_hop_count.md](./README_pipeline_single_hop_count.md)
