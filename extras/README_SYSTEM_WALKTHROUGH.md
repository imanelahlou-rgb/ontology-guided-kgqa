# KGQA System Walkthrough — End-to-End Processing of Four Reference Questions

This document traces the complete processing path of four canonical evaluation questions through the KGQA system located at `System/`. It is based on **static analysis** of source code, ontology (`Application/ontology/covid_inferred.ttl`), bundle definitions (`data/bundles.json`), and gold SPARQL from test datasets. Values marked **[RUNTIME VALUE]** are produced only when the pipeline is executed.

**Ontology file:** `Application/ontology/covid_inferred.ttl`  
**Bundle registry:** `data/bundles.json`  
**Entry points:** `System/test_pipeline_single_hop.py` (single-hop), `System/test_pipeline_multihop.py` / `System/multi_hop/pipeline.py` (multi-hop), `System/multi_hop/pipeline_count.py` (multi-hop COUNT)

**LLM prompts (system + user) for SPARQL generation:** [README_LLM_SPARQL_PROMPTS.md](README_LLM_SPARQL_PROMPTS.md)

---

## System Architecture Overview

```mermaid
flowchart TB
    Q[Natural language question] --> QTD[question_type_detector.py]
    QTD -->|single_hop / single_hop_count| SH[Single-hop pipeline]
    QTD -->|multi_hop| MH[MultiHopRetrievalPipeline]
    QTD -->|multi_hop_count| MHC[MultiHopCountPipeline]

    SH --> EE[entity_extraction/hybrid_extractor.py]
    EE --> EL[entity_linking/pipeline_orchestrator.py]
    EL --> SR[schema_retrieval/schema_retriever.py]
    SR --> TR[schema_retrieval/triple_retriever.py]
    TR --> PB[prompt_builder.py]
    PB --> SG[sparql_generator.py]

    MH --> EE
    MH --> BR[multi_hop/routing/bundle_router.py]
    MH --> QD[query_decomposer.py]
    MH --> PATH[bi-encoder + cross-encoder path ranking]
    PATH --> PBM[multi_hop/prompt_builder_multihop.py]
    PBM --> SG

    MHC --> EE
    MHC --> BR
    MHC --> QDC[query_decomposer_count.py]
    MHC --> PATH
    PATH --> PBMC[multi_hop/prompt_builder_multihop_count.py]
    PBMC --> SG
```

| Stage | Single-hop (Q1, Q2) | Multi-hop (Q3) | Multi-hop COUNT (Q4) |
|-------|---------------------|------------------|----------------------|
| Type detection | `detect_question_type()` | temporal reification → `multi_hop` | count + live in + year + vaccinated → `multi_hop_count` |
| Decomposition | N/A (1 implicit hop) | `decompose_question()` (GPT-4o) | `decompose_question_count()` → `DecomposerCount` |
| Bundle router | N/A | After decomposition; biases property ranking | Before decomposition; injected into COUNT decomposer prompt |
| Schema context | Chroma + anchor-structural fusion | Per-SQ property/path ranking | Same + type constraints |
| SPARQL prompt | `build_prompt_single_hop` / `_count` | `build_prompt_multihop` + few-shots | `build_prompt_multihop_count` + few-shots |
| Fallback on SPARQL failure | Yes (NL via OpenAI) | No | No |
| **Triple retriever** | Yes → in prompt (Q1); empty `triples` for Q2 COUNT | **No** — evidence is `retained_chain` | **No** — evidence is `retained_chain` |

Full triple lists and filter rules: **[Triple Retriever — Full Reference](#triple-retriever--full-reference)**.

---

## Question 1 — Single-hop without COUNT

**Input:** `What is the gender of Imane Idrissi?`

**Expected answer:** `Female` (object `person:female`, `rdfs:label "Female"@en`)  
**Pipeline:** `single_hop`  
**Gold entity (dictionary + TTL):** `covid:person_imane_idrissi_2`

### Ontology verification (`covid_inferred.ttl`)

| Item | Verified value |
|------|----------------|
| **Person URI** | `http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2` — `rdfs:label "Imane Idrissi"@en` |
| **Person types** | `covid:BreakThroughInfectionPerson`, `person:Person` |
| **Sex predicate** | `http://ontology.eil.utoronto.ca/icity/Person/hasSex` — `rdfs:label "has sex"@en`; comment: *Relates a person to their biological sex.* |
| **Sex value** | `http://ontology.eil.utoronto.ca/icity/Person/female` — `a person:Sex`; `rdfs:label "Female"@en` |
| **Authoritative triple** | `covid:person_imane_idrissi_2 person:hasSex person:female .` |
| **Not used** | No `schema:gender` in TTL; no `person:hasSex` on `person:person_imane_idrissi_3` for this walkthrough anchor |

**Bundle registry** (`data/bundles.json`, `person_identity`): `person:hasSex` with domain `person:Person`, range `named-individual` (`person:male`, `person:female`).

---

### Step 1 — Question Type Detection

| Check | Result |
|-------|--------|
| Linguistic classifier (`question_type_detector.py`) | No `_COUNT_PATTERN` match → not count |
| `_TEMPORAL_REIFICATION_PATTERN` | No match (asks for **gender**, not event **date**) |
| `_CHAINING_PATTERN` | No match (no `living in`, household, or address chain) |
| `_GLOBAL_COMPARISON_PATTERN` / `_TRAVERSAL_COMPARISON_PATTERN` | No match |
| **Final `question_type`** | `single_hop` |
| **Routing reason** | `qualifier_or_lookup` (default branch) |

The question is a **lookup** (`What is the gender …`) and remains single-hop: one direct attribute on a named person, with no COUNT, no temporal reification, and no multi-hop chaining.

### Why this is a true single-hop question

| Criterion | Q1 (gender) | Counter-example (old test-outcome wording) |
|-----------|-------------|---------------------------------------------|
| RDF edges from anchor | **1** — `person:hasSex` only | **2+** — `hasCovidTest` then `hasResult` on intermediate `CovidTest` |
| Intermediate instance | **None** — sex value is direct object of one edge | **Yes** — `covid_test_visit_*` event node |
| Query decomposition | **No** | **No** (but SPARQL still needed multiple patterns) |
| Event reification | **No** — not `beginOf` / `inXSDDate` | **Yes** — test modeled as `activity:Activity` |
| Property chaining | **No** — no `p1/p2` path | **Yes** — Person → Test → Outcome |

In RDF terms, answering the question requires exactly **one predicate traversal** from the anchor:

```turtle
covid:person_imane_idrissi_2 person:hasSex person:female .
```

The object `person:female` is the **value** of that edge (a `person:Sex` individual), not a second hop. A correct SPARQL query uses a single triple pattern in the `WHERE` clause.

---

### Step 2 — Entity Extraction

**Module:** `entity_extraction/hybrid_extractor.py` → `extract_spans_for_chroma_retrieval()`

| Span | Source (static) | Notes |
|------|-----------------|-------|
| `Imane Idrissi` | `rule:kg_dictionary` | Surface in `kg_dictionary.jsonl` → URI `covid:person_imane_idrissi_2` |
| `gender` | `rule_based` / dictionary alias | May resolve to property `person:hasSex` (aliases include *gender classification*, *has biological gender* in `kg_dict_step3_llm.jsonl`) |

**Literals (`literal_extractor.py`):**

| Detected | URI | Notes |
|----------|-----|-------|
| *(none)* | — | `LITERAL_SURFACE_MAP` has `male` / `female` only; question text contains neither |

**Constraint spans** (`dictionnaire/question_span_prep.build_preprocess_result()`):

| Constraint text (approx.) | Effect |
|---------------------------|--------|
| `gender` (if marked) | Guides schema toward `person:hasSex`; not a separate anchor |

After constraint removal, `question_cleaned` retains person-focused wording (e.g. `What is the gender of Imane Idrissi`); exact string **[RUNTIME VALUE]**.

**ERNIE NER:** Disabled by default (`enable_ernie=False`).

---

### Step 3 — Entity Linking

**Module:** `entity_linking/pipeline_orchestrator.py`

**Per span — Chroma retrieval (top-k = 5):**

| Span | Expected top candidate | Chroma score | Notes |
|------|------------------------|--------------|-------|
| `Imane Idrissi` | Dictionary direct fast-path | 1.0 (synthetic) | `kg_dictionary.jsonl` entry for `covid:person_imane_idrissi_2` |
| `gender` / `hasSex` | **[RUNTIME VALUE]** | **[RUNTIME VALUE]** | Property hint `http://ontology.eil.utoronto.ca/icity/Person/hasSex` |

**Cross-encoder thresholds:** instance -6.0; class -10.0; property -7.0.

**Top-1 for `Imane Idrissi` (expected):**

| Field | Value |
|-------|-------|
| URI | `http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2` |
| Label | `Imane Idrissi` |
| Type | `instance` |
| CE score | **[RUNTIME VALUE]** |

**KG validation:** URI and `person:hasSex` edge confirmed in `covid_inferred.ttl`.

**Anchor selection** (`anchor_selector.py`):

| Field | Expected value |
|-------|----------------|
| Selected anchor URI | `http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2` |
| Priority rule | Instance anchor; named person in question |
| `other_entities` | Likely `http://ontology.eil.utoronto.ca/icity/Person/hasSex`; possibly `person:female`, `person:male`, `person:Sex` — **[RUNTIME VALUE]** |

**Question category:** `A_lookup`.

---

### Step 4 — Bundle Routing & Decomposition

**Not applicable** — single-hop pipeline has no bundle router or query decomposer.

---

### Step 5 — Schema / Triple Retrieval

**Schema retrieval** (`schema_retrieval/schema_retriever.py`):

Hybrid fusion of:
1. **Anchor-structural** — outgoing predicates from `person_imane_idrissi_2`: `person:hasSex`, `covid:hasCovidTest`, `covid:hasBeenVaccinated`, `covid:hasState`, `rdf:type`
2. **Semantic** — bi-encoder + Chroma on full question → CE rerank → **top 5**
3. **Resolved entities** — `person:hasSex` boosted if linked from `gender` span

**Ontology predicate (verified):**

| Property | Domain / range (bundle + TTL usage) | Role in Q1 |
|----------|-------------------------------------|------------|
| `person:hasSex` | `person:Person` → `person:male` \| `person:female` | **Single hop:** Person → Sex individual |
| `covid:hasSexLiteral` | `person:Person` (datatype) | **Not** on `person_imane_idrissi_2`; not used for this question |

There is **no** `schema:gender` property in `covid_inferred.ttl`; natural-language *gender* maps to `person:hasSex`.

**Expected top-5 schema candidates (illustrative, whitelist-filtered):**

| URI | Type | Domain / range (if property) |
|-----|------|------------------------------|
| `http://ontology.eil.utoronto.ca/icity/Person/hasSex` | property | `person:Person` → `person:Sex` (male/female individuals) |
| `http://ontology.eil.utoronto.ca/icity/Person/female` | instance | `person:Sex` |
| `http://ontology.eil.utoronto.ca/icity/Person/male` | instance | `person:Sex` |
| `http://ontology.eil.utoronto.ca/icity/Person/Sex` | class | — |
| `http://ontology.eil.utoronto.ca/icity/COVID#hasCovidTest` | property | Structural neighbor on same anchor — lower rank than `hasSex` for this question |

Exact CE fusion ranks: **[RUNTIME VALUE]**.

**1-hop triples** (`schema_retrieval/triple_retriever.py`):

Executed on `covid_inferred.ttl` with anchor `person_imane_idrissi_2` and illustrative schema URIs from the table above.

| Stat | Value |
|------|-------|
| **Before filter** (1-hop BFS) | 8 triples |
| **After filter** (prompt JSON) | 7 triples |
| **Removed** | 1 — `rdf:type owl:NamedIndividual` (OWL meta-type) |

**Before filter — all 1-hop edges from anchor:**

```
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated> <http://ontology.eil.utoronto.ca/icity/COVID#vaccination_course_00016>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasCovidTest> <http://ontology.eil.utoronto.ca/icity/COVID#covid_test_visit_00021>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasState> <http://ontology.eil.utoronto.ca/icity/COVID#health_state_record_00024>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/Person/hasSex> <http://ontology.eil.utoronto.ca/icity/Person/female>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#BreakThroughInfectionPerson>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/Person/Person>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#NamedIndividual>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/2000/01/rdf-schema#label> <Imane Idrissi>
```

**After filter — passed to `build_prompt_single_hop` as `"<s> <p> <o>"` lines:**

Same list **without** the `owl:NamedIndividual` typing triple (7 lines). The decisive edge for gender is `person:hasSex → person:female`.

If runtime schema candidates differ, exact after-filter set may vary slightly — **[RUNTIME VALUE]** when CE top-5 changes.

---

### Step 6 — Retained Chain

**Not applicable** (single-hop).

---

### Step 7 — Type Constraints

**Not applicable**.

---

### Step 8 — Prefix Builder

**Module:** `prompt_builder.extract_prefixes()`

Minimum namespaces:

```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX person: <http://ontology.eil.utoronto.ca/icity/Person/>
```

Full alias set from schema + triples: **[RUNTIME VALUE]**.

---

### Step 9 — Prompt Construction

**Module:** `prompt_builder.build_prompt_single_hop()`

**Full verbatim system + user prompts:** [README_LLM_SPARQL_PROMPTS.md — Question 1](README_LLM_SPARQL_PROMPTS.md#question-1--what-is-the-gender-of-imane-idrissi)

**Summary:**

| Message | Contents |
|---------|----------|
| **System** | Role line + `_ONTOLOGY_OVERVIEW` + `_GENERATION_RULES_SHARED` + SELECT additional rules (no reification, no few-shots) |
| **User** | Preamble → `CONTEXT (JSON)` (prefixes, anchor, schema top-5, **7 filtered triples**) → `QUESTION` → 5 CRITICAL RULES |

**LLM call:** `generate_sparql(system, user)` — model `gpt-4o`, temperature `0.0`.

**Prompt size:** **[RUNTIME VALUE]**.

---

### Step 10 — SPARQL Generation & Execution

**Module:** `sparql_generator.run_sparql_pipeline()`

1. `generate_sparql()` — OpenAI `gpt-4o`, temperature 0
2. `execute_sparql()` on `covid_inferred.ttl`
3. On failure: `correct_sparql()` once
4. On continued failure: `fallback_llm_response()` (**available for `single_hop`**)

**Reference gold SPARQL** — exactly **one** predicate traversal from anchor:

```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX person: <http://ontology.eil.utoronto.ca/icity/Person/>
SELECT DISTINCT ?sex WHERE {
  covid:person_imane_idrissi_2 person:hasSex ?sex .
}
```

**Execution result (static KG):** `?sex` = `http://ontology.eil.utoronto.ca/icity/Person/female` → answer **Female**.

**Generated SPARQL at runtime:** **[RUNTIME VALUE]**

---

**Final Answer:** Female

**SPARQL:**
```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX person: <http://ontology.eil.utoronto.ca/icity/Person/>
SELECT DISTINCT ?sex WHERE {
  covid:person_imane_idrissi_2 person:hasSex ?sex .
}
```

---

## Question 2 — Single-hop with COUNT

**Input:** `How many Super Spreaders are recorded?`

**Expected answer:** 7  
**Pipeline:** `single_hop_count`  
**Gold class:** `covid:SuperSpreader`

---

### Step 1 — Question Type Detection

| Check | Result |
|-------|--------|
| `_COUNT_PATTERN` | Match (`How many`) |
| `_DIRECT_AGGREGATION_PATTERN` | Match (`how many … super spreaders`) |
| `_CHAINING_PATTERN` / `_LIVE_IN_PATTERN` | No match |
| **Final `question_type`** | `single_hop_count` |
| **Routing reason** | `direct_aggregation_or_logical_count` |

---

### Step 2 — Entity Extraction

| Span | Source | Notes |
|------|--------|-------|
| `Super Spreaders` | `rule_camelcase` → normalized `super spreaders` | CamelCase / multi-token class mention |
| `SuperSpreader` | `rule:kg_dictionary` or inferred_classes alias | Maps to OWL class |

**Literals:** None.

**Constraints:** None expected.

---

### Step 3 — Entity Linking

**Expected anchor (class-level COUNT):**

| Field | Value |
|-------|-------|
| URI | `http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader` |
| Label | `Super Spreader` / `SuperSpreader` |
| Type | `class` |
| Selection rule | Class anchor for direct aggregation; `AnchorSelector` type_class_bonus = 0.72 |

**Chroma / CE:** **[RUNTIME VALUE]**; dictionary or semantic path to inferred class.

**Other entities:** Empty or minimal.

**Question category:** `B_count`.

---

### Step 4 — Bundle Routing & Decomposition

**Not applicable.**

---

### Step 5 — Schema / Triple Retrieval

**Schema candidates (expected top properties/classes):**

| URI | Type |
|-----|------|
| `http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader` | class |
| `http://www.w3.org/1999/02/22-rdf-syntax-ns#type` | property |

**Triples — retriever vs prompt:**

| Stage | Behavior |
|-------|----------|
| `TripleRetriever.retrieve()` | **May still run** on class anchor `SuperSpreader` (1-hop includes incoming `?person rdf:type SuperSpreader`) |
| `build_prompt_single_hop_count()` | **Discards** triples — passes `triples: []` to JSON context |

Static run on `covid_inferred.ttl` (schema: `rdf:type` + `SuperSpreader` class): **13 before / 11 after** filter. See [Triple Retriever — Full Reference](#triple-retriever--full-reference) for the complete lists.

**COUNT template** (`select_count_template`):

```sparql
SELECT (COUNT(DISTINCT ?x) AS ?count)
WHERE {
    -- write minimum triple patterns here --
}
```

---

### Step 6–7 — Retained Chain / Type Constraints

**Not applicable.**

---

### Step 8 — Prefix Builder

```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
```

---

### Step 9 — Prompt Construction

**Module:** `build_prompt_single_hop_count()`

**Full verbatim prompts:** [README_LLM_SPARQL_PROMPTS.md — Question 2](README_LLM_SPARQL_PROMPTS.md#question-2--how-many-super-spreaders-are-recorded)

| Message | Contents |
|---------|----------|
| **System** | Role + ontology + generation rules + **7 COUNT additional rules** |
| **User** | JSON with `triples: []`, `count_template`, anchor `SuperSpreader`, **7 CRITICAL RULES** |

---

### Step 10 — SPARQL Generation & Execution

**Reference gold SPARQL** (`System/eval_set_3.jsonl`, `NL and SPARQL template/eval_set_1.jsonl`):

```sparql
SELECT (COUNT(DISTINCT ?e) AS ?count)
WHERE {
  ?e a <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> .
}
```

**Execution:** Count = **7** (dataset answer).  
**Fallback:** Not available for `single_hop_count`.

**Generated SPARQL:** **[RUNTIME VALUE]**

---

**Final Answer:** 7

**SPARQL:**
```sparql
SELECT (COUNT(DISTINCT ?e) AS ?count)
WHERE {
  ?e a <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> .
}
```

---

## Question 3 — Multi-hop without COUNT

**Input:** `On what date did Hana Idrissi receive her COVID-19 vaccination?`

**Expected answer:** `2021-03-19`  
**Pipeline:** `multi_hop`  
**Entry point:** `MultiHopRetrievalPipeline.run_diagnostic()` in `System/multi_hop/pipeline.py`  
**Gold anchor:** `http://ontology.eil.utoronto.ca/icity/COVID#person_hana_idrissi_2`  
**SPARQL prompt:** [README_LLM_SPARQL_PROMPTS.md — Question 3](README_LLM_SPARQL_PROMPTS.md#question-3--on-what-date-did-hana-idrissi-receive-her-covid-19-vaccination)

Multi-hop questions are **not** answered with `TripleRetriever` + a single anchor. The system **decomposes** the question, **ranks one property path per sub-question**, chains those paths into a `retained_chain`, then asks GPT-4o to emit **one** SPARQL `SELECT` that follows that chain (event reification: vaccination → `beginOf` → `inXSDDate`).

---

### End-to-end flow (Q3)

```mermaid
flowchart TB
    Q[Natural language question] --> QTD[question_type_detector → multi_hop]
    QTD --> EL[Entity linking — same as single-hop]
    EL --> DEC[query_decomposer.decompose_question — GPT-4o]
    DEC --> BR[bundle_router — bias property ranking only]
    BR --> LOOP[For each SQ i = 1..n]
    LOOP --> ANC[Select anchor for SQ]
    ANC --> PROP[1-hop candidates from ClassPropertyCache + whitelist]
    PROP --> BI[BiEncoderRanker top-5 properties]
    BI --> PATH[generate_paths — instantiate KG triples]
    PATH --> CE[CrossEncoderRanker — pick best path]
    CE --> CHAIN[Append hop to retained_chain]
    CHAIN --> NEXT[derive_next_anchor → tail becomes next SQ anchor]
    NEXT --> LOOP
    LOOP --> PROMPT[build_prompt_multihop — system + user]
    PROMPT --> LLM[generate_sparql — GPT-4o]
    LLM --> EXE[execute_sparql on covid_inferred.ttl]
```

| Phase | Module(s) | Output used for SPARQL |
|-------|-----------|-------------------------|
| Routing | `question_type_detector.py` | `multi_hop` (temporal + vaccination wording) |
| NL → sub-questions | `query_decomposer.py` | 3 normalized sub-questions |
| Thematic hints | `multi_hop/routing/bundle_router.py` | `vaccination`, `person_identity`, `core` |
| Path retrieval | `pipeline.py` + rankers + `path_generator.py` | `retained_chain` (3 hops) |
| SPARQL text | `prompt_builder_multihop.py` + `sparql_generator.py` | Executable query |

---

### Step 1 — Question Type Detection

| Check | Result |
|-------|--------|
| `_TEMPORAL_REIFICATION_PATTERN` | Match (`On what date` + `vaccination`) |
| **Final `question_type`** | `multi_hop` |
| **Routing reason** | `temporal_reification` |

---

### Step 2 — Entity Extraction & Linking

Same modules as single-hop (`hybrid_extractor.py`, `pipeline_orchestrator.py`).

| Span | Role | Source (static) |
|------|------|-----------------|
| `Hana Idrissi` | Person anchor for SQ1 | `rule:kg_dictionary` → `covid:person_hana_idrissi_2` |
| `COVID-19 vaccination` | Concept / property hint | Dictionary or rule span (not the graph anchor) |

**Literals:** None (no city/year surface in this question).

**Entity linking (SQ1 anchor):**

| Field | Value |
|-------|--------|
| URI | `http://ontology.eil.utoronto.ca/icity/COVID#person_hana_idrissi_2` |
| `node_type` | `instance` |
| Ontology check | Outgoing `covid:hasBeenVaccinated` to vaccination events |

Linked entities are passed to the decomposer as `{mention, uri, label}` lists. Properties linked globally may appear as `target_property_hints` during path ranking.

---

### Step 3 — Question Decomposition (GPT-4o)

**Module:** `System/query_decomposer.py` → `decompose_question(question, linked_entities)`

Unlike COUNT multi-hop, the **standard** decomposer prompt does **not** include `data/bundles.json`. Decomposition is driven by few-shots in the decomposer only.

**Expected output shape:**

```json
{
  "subquestions": [
    {"text": "...", "entities": ["Hana Idrissi"]},
    {"text": "...", "entities": []},
    {"text": "...", "entities": []}
  ],
  "decomposition": [ { "sub_question": "...", "expected_property_or_relation": "...", ... } ]
}
```

**Expected sub-questions (vaccination date pattern):**

| SQ | Normalized text (illustrative) | `entities` |
|----|-------------------------------|------------|
| 1 | What is the vaccination of Hana Idrissi? | `["Hana Idrissi"]` |
| 2 | When did this vaccination begin? | `[]` |
| 3 | What is the date of this calendar day? | `[]` |

Each SQ is passed through `normalize_subquestion()` before retrieval. Exact GPT wording: **[RUNTIME VALUE]**.

**Why three steps:** Natural language asks for a **date** of an **event** (vaccination). In the KG, the date is not a direct edge on the person; it is on the calendar-day node reached via `activity:beginOf` after `hasBeenVaccinated`.

---

### Step 4 — Bundle Routing (post-decomposition)

**Module:** `multi_hop/routing/bundle_router.py` → `Router` over `data/bundles.json`

Runs **after** decomposition, using `rdf:type` of linked entities (e.g. `person:Person`, `covid:BreakThroughInfectionPerson`) plus keyword/embedding match on the full question.

| Bundle (expected) | Properties injected as ranking hints (+0.2 score) |
|-------------------|--------------------------------------------------|
| `vaccination` | `covid:hasBeenVaccinated`, `activity:beginOf`, `time:inXSDDate` |
| `person_identity` | Demographics / person-related predicates |
| `core` | Always appended |

These hints are merged into `target_property_hints` inside `BiEncoderRanker.rank_properties()` for each SQ. They do **not** appear verbatim in the SPARQL prompt JSON unless a property URI is also in `retained_chain`.

---

### Step 5 — Per-sub-question path retrieval (builds `retained_chain`)

**Not** `TripleRetriever`. For each SQ `i = 1 … n` the pipeline runs the following loop (`pipeline.py`).

#### 5.1 Anchor selection (`_select_anchor_for_subquestion`)

| SQ | Anchor source |
|----|----------------|
| 1 | SQ1 `entities` → `person_hana_idrissi_2`, else best instance from EL on SQ1 text |
| 2+ | **Propagated** RDF node: tail of the previous hop (`derive_next_anchor`) |

Rules: reject property URIs as anchors; prefer propagated tail over re-linking when chain already started; SQ1 may use global backup candidates if SQ text is vague.

If anchor is an OWL **class**, `_resolve_class_to_instance_for_path_retrieval()` picks the lexicographically smallest instance of that class for path generation only.

#### 5.2 Candidate properties (`_retrieve_candidate_properties_with_stats`)

From `ClassPropertyCache` + ontology:

1. Collect outgoing/incoming properties of current anchor node.
2. Drop non-relevant predicates (labels, comments, OWL meta).
3. Filter with `kgqa_whitelist.is_allowed_property()`.

#### 5.3 Bi-encoder ranking (`BiEncoderRanker.rank_properties`)

- Input: normalized SQ text + candidate property list.
- Optional: `target_property_hints` (from EL + bundles), `bundle_context` (truncated bundle descriptions).
- Output: **top 5** properties with `bi_encoder_score`, `hint_bonus`, `final_property_score`.

**SQ1 expected rank-1:** `http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated`  
**SQ2 expected rank-1:** `http://ontology.eil.utoronto.ca/icity/Activity/beginOf`  
**SQ3 expected rank-1:** `http://www.w3.org/2006/time#inXSDDate`

#### 5.4 Path generation (`path_generator.generate_paths`)

For each of the top-5 properties, instantiate **one concrete KG edge** from the current anchor (real URI tails, not variables). Produces candidate `Path` objects: `(head, property_uri, tail, direction)`.

#### 5.5 Cross-encoder ranking (`CrossEncoderRanker.rank_paths`)

- **Query string:** `"{full_question} | {subquestion_text}"` (e.g. `On what date… | When did this vaccination begin?`).
- **Passages:** verbalized paths (`path_verbalizer.verbalize_chain`) including prior chain context.
- **Scores:** CE logits + bi-encoder scores; best index = hop winner.
- **Stored:** `top3_candidates` per hop (rank 1–3 property_uri, tail, CE score) for the SPARQL prompt.

#### 5.6 Chain extension

Append winner to `retained_chain` as `(head, property_uri, tail, direction)` with anonymous tails:

| Hop | Head (prompt) | Property | Tail (prompt) |
|-----|---------------|----------|-----------------|
| 1 | `covid:person_hana_idrissi_2` | `covid:hasBeenVaccinated` | `?hop1_tail` |
| 2 | `?hop1_tail` | `activity:beginOf` | `?hop2_tail` |
| 3 | `?hop2_tail` | `time:inXSDDate` | `?answer` |

`derive_next_anchor()` sets the RDF tail of hop *i* as the anchor for SQ *i+1* (unless mid-chain literal answer ends retrieval early).

**Class SQ skip:** If decomposition marks an SQ as class-only (`_extract_type_constraints`), that SQ is **skipped** in retrieval (not applicable to Q3 with a named person).

---

### Step 6 — Assemble prompt inputs from `retained_chain`

`pipeline.py` converts internal tuples to JSON for `build_prompt_multihop()`:

| JSON field | Q3 value |
|------------|----------|
| `anchor_entity.uri` | `person_hana_idrissi_2` |
| `anchor_entity.node_type` | `instance` |
| `n_hops` | `3` |
| `tail_node_type` | `literal` (final hop binds XSD date) |
| `retained_chain[]` | 3 hops with `property_uri`, `top3_candidates` per hop |
| `prefixes` | From `extract_prefixes_from_chain()` — covid, activity, time |

**Not included:** `type_constraints`, `count_sq`, flat `triples` list, `TripleRetriever` output.

---

### Step 7 — Type constraints

**Not used** for this question (no “Which persons…” class SQ). `type_constraints` may still be computed empty in the trace.

---

### Step 8 — Prefix extraction

`extract_prefixes_from_chain(retained_chain)` scans hop head/property URIs and builds namespace map (see Step 6 table).

---

### Step 9 — Prompt construction → SPARQL generation

**Module:** `build_prompt_multihop()` then `generate_sparql()`.

| Message | Role in SPARQL construction |
|---------|---------------------------|
| **System** | Ontology + **reification patterns** (event date = `beginOf` → `inXSDDate`) + **few-shots** (`vaccination_date`) + rules: chain all hops, use `?hopN_tail`, project `?answer` for `tail_node_type: literal` |
| **User — JSON** | Authoritative URIs: anchor + each hop `property_uri` + optional `top3_candidates` |
| **User — CHAIN WALKTHROUGH** | Human-readable hop list mirroring JSON |
| **User — CRITICAL RULES** | Fixed subject = anchor URI (instance); chain exactly `n_hops`; SPARQL-only output |

Full prompt text: [README_LLM_SPARQL_PROMPTS.md — Question 3](README_LLM_SPARQL_PROMPTS.md#question-3--on-what-date-did-hana-idrissi-receive-her-covid-19-vaccination).

**How the LLM turns the chain into SPARQL:**

1. First triple subject = **exact** `context.anchor_entity.uri` (Hana).
2. Hop 1 predicate = `covid:hasBeenVaccinated` → variable `?hop1_tail`.
3. Hop 2 = `?hop1_tail activity:beginOf ?hop2_tail`.
4. Hop 3 = `?hop2_tail time:inXSDDate ?answer`.
5. `SELECT ?answer` (or `SELECT DISTINCT ?answer` per rules).

No `FILTER` unless superlative ordering is required.

---

### Step 10 — Execution

**Module:** `run_sparql_pipeline_multihop()` → `execute_sparql()` on `covid_inferred.ttl`.

| Item | Value |
|------|--------|
| Correction pass | `correct_sparql()` once on failure |
| NL fallback | **No** (unlike `single_hop`) |
| Gold reference | `data/test_multihop_pipeline.json` T01 |
| Expected binding | `?answer` → `2021-03-19` |

**Final answer:** `2021-03-19`

**Gold SPARQL:**
```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX time: <http://www.w3.org/2006/time#>
SELECT ?answer WHERE {
  covid:person_hana_idrissi_2 covid:hasBeenVaccinated ?hop1_tail .
  ?hop1_tail activity:beginOf ?hop2_tail .
  ?hop2_tail time:inXSDDate ?answer .
}
```

---

## Question 4 — Multi-hop with COUNT

**Input:** `How many persons living in Rabat were vaccinated in 2021?`

**Expected answer:** `48`  
**Pipeline:** `multi_hop_count`  
**Entry point:** `MultiHopCountPipeline.run_diagnostic()` in `System/multi_hop/pipeline_count.py`  
**Gold dataset:** `data/multihop_count_test_dataset.json` **MHC_07** / few-shot **FS_C07** in `data/few_shot_multihop_count_dataset.json`  
**SPARQL prompt:** [README_LLM_SPARQL_PROMPTS.md — Question 4](README_LLM_SPARQL_PROMPTS.md#question-4--how-many-persons-living-in-rabat-were-vaccinated-in-2021)

COUNT multi-hop uses the **same per-SQ retrieval loop** as Q3, but differs in four ways:

1. **Decomposer** — `query_decomposer_count.decompose_question_count()` injects **`data/bundles.json`** into the GPT prompt (Q3 does not).
2. **Retrieval loop** — runs only on **SQ1 … SQ(n−1)**; the final **COUNT** sub-question is never ranked.
3. **SPARQL subject** — counted entity is always **`?target`** (class-anchored Person), not a named person URI.
4. **Prompt** — `build_prompt_multihop_count()` adds **TYPE CONSTRAINTS**, **COUNT rules**, **year FILTER** instruction, and **city filter** from `literal_extractor`.

There is **no** `TripleRetriever` flat triple list in the LLM prompt; evidence is `retained_chain` + `type_constraints` + literals.

---

### End-to-end flow (Q4)

```mermaid
flowchart TB
    Q[NL question] --> QTD[question_type_detector → multi_hop_count]
    QTD --> EL[Entity linking + literal_extractor]
    EL --> DEC[decompose_question_count — bundles IN prompt]
    DEC --> BR[bundle_router — vaccination + address + household]
    BR --> LOOP[For SQ i = 1 .. n-1 only]
    LOOP --> CLASS{Class SQ?}
    CLASS -->|yes| SKIP[Skip retrieval — type_constraints only]
    CLASS -->|no| RET[Anchor + bi-encoder + paths + CE]
    SKIP --> LOOP
    RET --> CHAIN[retained_chain hop]
    CHAIN --> LOOP
    LOOP --> PROMPT[build_prompt_multihop_count]
    PROMPT --> LLM[generate_sparql — COUNT DISTINCT ?target]
    LLM --> EXE[execute_sparql → integer ?count]
```

| Phase | Module(s) | SPARQL construction role |
|-------|-----------|---------------------------|
| Routing | `question_type_detector.py` | `count_with_vaccination_year_and_location_filter` |
| Literals | `literal_extractor` | `covid:Rabat` URI; year `2021` → FILTER only |
| Decomposition | `query_decomposer_count.py` | 2 intermediate SQs + 1 COUNT terminal |
| Path retrieval | `pipeline_count.py` | Up to 6 property hops across 2 intermediate SQs |
| Class filter | `_extract_type_constraints` | `?target a person:Person` |
| SPARQL | `prompt_builder_multihop_count.py` | Merge chains + FILTER year + city triple |

---

### Step 1 — Question Type Detection

| Check | Result |
|-------|--------|
| `_COUNT_PATTERN` | Match |
| `_YEAR_PATTERN` + `vaccinated` + `_LIVE_IN_PATTERN` | Match (`living in` + `in 2021` + vaccinated) |
| **Final `question_type`** | `multi_hop_count` |
| **Routing reason** | `count_with_vaccination_year_and_location_filter` |

---

### Step 2 — Entity extraction, literals, and linking

**Modules:** `hybrid_extractor.py`, `literal_extractor`, `pipeline_orchestrator.py`

| Span | Role | Static handling |
|------|------|-----------------|
| `persons` | Class scope (Person) | Not linked to a named instance |
| `Rabat` | City literal | `literal_extractor` → `http://ontology.eil.utoronto.ca/icity/COVID#Rabat` |
| `2021` | Temporal constraint | Surface in SQ1 `entities`; **not** a graph URI — becomes `FILTER` in SPARQL |
| `vaccinated` | Property / bundle keyword | Biases `vaccination` bundle |

**`extracted_literals` passed to SPARQL prompt:**

| Surface | URI | Used in SPARQL as |
|---------|-----|-------------------|
| Rabat | `covid:Rabat` | Object of `icontact:hasCity` (via `append_city_filter_prompt_parts`) |

**Entity linking:** No named person anchor. Global EL may return empty instance list; COUNT pipeline uses **class-anchored** `?target` with `person:Person` type constraint. `validate_sq1_anchor` rules for COUNT differ from Q3 (class OK).

---

### Step 3 — COUNT question decomposition (GPT-4o, bundles in prompt)

**Module:** `System/query_decomposer_count.py` → `decompose_question_count()`

Unlike Q3, the COUNT decomposer prompt is built with **`build_prompt_count()`**, which embeds selected **bundle descriptions** from `data/bundles.json` so GPT aligns sub-questions with ontology themes (`vaccination`, `address`, `household_membership`).

**Gold decomposition (MHC_07):**

| SQ | `question_type` | Text | `entities` | Retrieval? |
|----|-----------------|------|------------|------------|
| 1 | `intermediate` | Which persons were vaccinated in 2021? | `["2021"]` | Yes (often **class SQ** → skipped; see Step 7) |
| 2 | `intermediate` | Which of these persons live in Rabat? | `["Rabat"]` | Yes |
| 3 | `count` | COUNT how many distinct persons remain. | `[]` | **No** — terminal only |

`count_sq` stored for prompt = text of SQ3 (e.g. `COUNT how many distinct persons remain.`).

**Semantic split:** SQ1 encodes **vaccination + year** (three property hops + FILTER). SQ2 encodes **residence in Rabat** (household → address → city). SQ3 is NL phrasing of aggregation; the engine never retrieves a property for it.

---

### Step 4 — Bundle routing (decomposer + ranking)

**Post-EL router** (`bundle_router.py`) on entity types + keywords (`living in`, `Rabat`, `vaccinated`, `2021`):

| Bundle | Expected properties (ranking hints) |
|--------|-------------------------------------|
| `vaccination` | `covid:hasBeenVaccinated`, `activity:beginOf`, `time:inXSDDate` |
| `address` | `icontact:hasAddress`, `icontact:hasCity` |
| `household_membership` | `icity-household:isMemberOfHousehold` |
| `core` | Always appended |

**Rule C2** (Person + “living in” / city): forces `address` + `household_membership` bundles.

Hints feed `BiEncoderRanker` (+0.2 on hinted properties), same mechanism as Q3 Step 4.

---

### Step 5 — Per-SQ path retrieval (SQ1–SQ2 only)

**Loop bound:** `subquestions_for_retrieval = subquestions[:-1]` — SQ3 never enters the loop (`pipeline_count.py` lines 864–895).

#### SQ1 — “Which persons were vaccinated in 2021?”

Often detected as **class sub-question** (`Which persons…`):

- Retrieval for that SQ index may be **skipped** (`[CLASS CONSTRAINT] SQ%d skipped`).
- Path evidence for vaccination still appears in `retained_chain` from **SQ2 anchor propagation** or from **next non-class SQ** starting at `?target` with `hasBeenVaccinated`.

When retrieval runs, expected **three-hop vaccination chain** (same reification as Q3):

| Hop | Property | Tail variable |
|-----|----------|---------------|
| 1 | `covid:hasBeenVaccinated` | `?hop1_tail` |
| 2 | `activity:beginOf` | `?hop2_tail` |
| 3 | `time:inXSDDate` | `?date` (literal XSD date) |

**Year `2021`:** Not a KG edge. Bi-encoder may still rank `inXSDDate` highly because of SQ text; the **LLM** adds `FILTER(SUBSTR(STR(?date), 1, 4) = "2021")` per user prompt rule 9.

#### SQ2 — “Which of these persons live in Rabat?”

Anchor after SQ1 chain: **`?target`** (Person instance used for path generation) or propagated household node.

Expected **address chain** (3 property hops):

| Hop | Property | Tail |
|-----|----------|------|
| 4 | `icity-household:isMemberOfHousehold` | `?hop4_tail` |
| 5 | `icontact:hasAddress` | `?hop5_tail` |
| 6 | `icontact:hasCity` | `covid:Rabat` (URI object) |

**Cross-encoder query format:** `"{full_question} | {sq_text}"` for each intermediate SQ.

**`top3_candidates`:** Stored per hop in prompt JSON — **[RUNTIME VALUE]**.

Note: `TripleRetriever` is instantiated in `MultiHopCountPipeline` but is **not** the primary evidence path for multi-hop COUNT SPARQL generation (same as Q3).

---

### Step 6 — `retained_chain` + prompt JSON assembly

Internal hops are serialized for `build_prompt_multihop_count()`:

| JSON field | Q4 value |
|------------|----------|
| `anchor_entity.node_type` | `class` (Person) or synthetic `?target` |
| `anchor_entity.uri` | `http://ontology.eil.utoronto.ca/icity/Person/Person` |
| `n_hops` | Length of `retained_chain` (often **4–6** property steps; gold SPARQL uses **6** triple patterns) |
| `tail_node_type` | `"integer"` (COUNT answer) |
| `type_constraints` | Person class on `?target` |
| `count_sq` | SQ3 text |
| `extracted_literals` | Rabat URI for city filter block |

**Logical vs gold SPARQL shape:** Retrieval may verbalize **6** hops (vaccination 3 + address 3). Gold MHC_07 SPARQL uses **two branches from the same `?target`**: vaccination reification triples **and** household/city triples, plus one **FILTER** — not a single linear 6-hop path. The LLM is instructed by **COMBINATION RULE** to apply type constraint first, then **all** chain hops from `?target`, and add year/city constraints as specified.

---

### Step 7 — Type constraints and CLASS→RESET

**Module:** `pipeline_count._extract_type_constraints()`

For SQ1 “Which persons…”:

| Field | Expected |
|-------|----------|
| `class_uri` | `http://ontology.eil.utoronto.ca/icity/Person/Person` |
| `class_label` | `Person` |
| `constraint_kind` | `class` |
| `sq_index` | `1` |

**Skipped retrieval:** `i in class_sq_indices` → no bi-encoder/CE for that SQ; trace records `anchor: null`.

**CLASS→RESET** (`pipeline_count.py`): When a class SQ is skipped, the next SQ may re-anchor using:

- An entity mention from the SQ text, or
- Lexicographically smallest **instance** of the class for path generation only, while SPARQL still uses **`?target`** + `?target a person:Person`.

**Prompt TYPE CONSTRAINTS block:**

```text
?target a <http://ontology.eil.utoronto.ca/icity/Person/Person> .
```

---

### Step 8 — Prefix extraction

`extract_prefixes_from_chain(retained_chain)` → at minimum:

```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX ihouse: <http://ontology.eil.utoronto.ca/icity/Household/>
PREFIX icontact: <http://ontology.eil.utoronto.ca/icontact.owl#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX time: <http://www.w3.org/2006/time#>
```

---

### Step 9 — Prompt construction → how SPARQL is assembled

**Module:** `build_prompt_multihop_count()` → `generate_sparql()`

Full prompts: [README_LLM_SPARQL_PROMPTS.md — Question 4](README_LLM_SPARQL_PROMPTS.md#question-4--how-many-persons-living-in-rabat-were-vaccinated-in-2021).

| User prompt block | Effect on final SPARQL |
|-------------------|------------------------|
| **CONTEXT JSON** | `retained_chain`, `n_hops`, `type_constraints`, `count_sq`, `tail_node_type: integer` |
| **TYPE CONSTRAINTS** | `?target a person:Person` |
| **CHAIN WALKTHROUGH** | Mandatory predicates per hop from retrieval |
| **CRITICAL RULES 1–11** | `SELECT (COUNT(DISTINCT ?target) AS ?count)`; chain all hops; year FILTER if question mentions year |
| **COMBINATION RULE** | Type constraint + every hop from same `?target` |
| **City filter** (`append_city_filter_prompt_parts`) | Ensures `?h4 icontact:hasCity covid:Rabat` when Rabat literal present |

**System prompt** adds `_MULTI_HOP_COUNT_RULES`, few-shot `count_vaccinated_by_year_city` (FS_C07), and reification patterns (vaccination date chain).

**LLM assembly checklist (gold MHC_07):**

1. `SELECT (COUNT(DISTINCT ?target) AS ?count) WHERE { ... }`
2. Optional / implied: `?target a person:Person` (from type constraints)
3. Vaccination branch: `?target covid:hasBeenVaccinated ?h1 .` → `beginOf` → `inXSDDate ?date`
4. Parallel address branch: `?target ihouse:isMemberOfHousehold ?h3 .` → `hasAddress` → `hasCity covid:Rabat`
5. `FILTER(SUBSTR(STR(?date), 1, 4) = "2021")` from question year (not from `retained_chain` tail)
6. No `ORDER BY` / `LIMIT`; NL fallback **disabled**

---

### Step 10 — Execution

**Module:** `run_sparql_pipeline_multihop_count()` → `execute_sparql()` on `covid_inferred.ttl`.

| Item | Value |
|------|--------|
| Gold reference | MHC_07 |
| Expected binding | `?count` → `48` |
| Correction | `correct_sparql()` once on parse/execution failure |

**Final answer:** `48`

**Gold SPARQL:**
```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX ihouse: <http://ontology.eil.utoronto.ca/icity/Household/>
PREFIX icontact: <http://ontology.eil.utoronto.ca/icontact.owl#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX time: <http://www.w3.org/2006/time#>
SELECT (COUNT(DISTINCT ?target) AS ?count) WHERE {
  ?target covid:hasBeenVaccinated ?h1 .
  ?h1 activity:beginOf ?h2 .
  ?h2 time:inXSDDate ?date .
  ?target ihouse:isMemberOfHousehold ?h3 .
  ?h3 icontact:hasAddress ?h4 .
  ?h4 icontact:hasCity covid:Rabat .
  FILTER(SUBSTR(STR(?date), 1, 4) = "2021")
}
```

---

### Q3 vs Q4 — SPARQL construction comparison

| Aspect | Q3 (Hana vaccination date) | Q4 (Rabat 2021 COUNT) |
|--------|----------------------------|------------------------|
| Pipeline | `multi_hop` | `multi_hop_count` |
| Decomposer | `decompose_question` (no bundles in prompt) | `decompose_question_count` (bundles in prompt) |
| Anchor | Named instance URI | Class `Person` → `?target` |
| Retrieval SQs | All 3 SQs | SQ1–2 only; COUNT SQ skipped |
| SELECT | `SELECT ?answer` | `SELECT (COUNT(DISTINCT ?target) AS ?count)` |
| Extra constraints | None | Type constraint + year FILTER + city triple |
| Chain topology | Single linear 3-hop | Two branches from `?target` in gold SPARQL |

---

## Triple Retriever — Full Reference

**Module:** `System/schema_retrieval/triple_retriever.py`  
**Class:** `TripleRetriever`  
**Used by:** `test_pipeline_single_hop.py` → `run_triples_retriever()` → `build_prompt_single_hop()`  
**Not used for:** Multi-hop (Q3, Q4) — path evidence is the **`retained_chain`**, built by property ranking per sub-question, not 1-hop BFS from a single anchor.

Reproduce dumps: `python System/scripts/dump_triple_retriever.py` → `triple_retriever_dump.txt`

---

### How it works (pipeline)

```mermaid
flowchart LR
    A[Anchor URI from EL] --> B["_one_hop_bfs(anchors)"]
    S[Schema top-5 properties + classes] --> C["_filter(triples, anchors, schema)"]
    B --> C
    C --> F["filtered_triples"]
    F --> G["Format: &lt;s&gt; &lt;p&gt; &lt;o&gt;"]
    G --> P[Prompt JSON field triples]
```

| Step | Method | Description |
|------|--------|-------------|
| 1 | `_one_hop_bfs` | For each anchor URI, collect all triples where anchor is **subject** or **object** (undirected 1-hop, no BFS depth > 1) |
| 2 | `_filter` | Deterministic rules: keep schema-relevant edges; drop annotations, OWL meta, blank nodes, vague literals |
| 3 | `retrieve` | Returns `{ filtered_triples, retrieval_stats, question, anchor_entities }` |
| 4 | Harness | `run_triples_retriever()` wraps each triple as `"<s> <p> <o>"` for the prompt |

**Inputs to `retrieve()`:**

```python
triple_retriever.retrieve(
    question=question,
    anchor_entities=[anchor_uri],           # single URI from anchor_selector
    schema_candidates={
        "properties": [uri, ...],           # from top-5 SchemaCandidate item_type=="property"
        "classes": [uri, ...],              # from top-5 item_type=="class"
    },
)
```

---

### Filter rules (`_filter`)

| Rule | Effect |
|------|--------|
| Always keep | `rdfs:label`, `rdfs:domain`, `rdfs:range`, `rdfs:subClassOf`, `rdfs:subPropertyOf` |
| Always keep | Predicate URI ∈ `schema_candidates["properties"]` |
| `rdf:type` | Keep if object is **not** OWL meta (`owl:Class`, `owl:NamedIndividual`, …) |
| Annotation preds | Drop `rdfs:comment`, `skos:*`, `dcterms:*`, `prov:*`, … except non-redundant `foaf:name` |
| OWL preds | Drop predicates starting with `owl:` or `http://www.w3.org/2002/07/owl#` |
| Blank nodes | Drop if subject or object starts with `_:` |
| Context gate | Drop unless `{s, p, o}` intersects `anchors ∪ schema_props ∪ schema_classes` |
| Long / vague literals | Drop literals > 300 chars or in `{unknown, n/a, none, …}` |

Logs: `logs/triple_retriever_logs.jsonl` (append per call).

---

### Usage by reference question

| Question | Pipeline | Triple retriever | In LLM prompt? |
|----------|----------|------------------|----------------|
| Q1 Gender of Imane Idrissi | `single_hop` | Yes — instance anchor | **Yes** — 7 filtered triples |
| Q2 Super Spreaders COUNT | `single_hop_count` | Yes — class anchor (incoming types) | **No** — forced `triples: []` |
| Q3 Vaccination date | `multi_hop` | No | **No** — `retained_chain` |
| Q4 Rabat vaccinated 2021 COUNT | `multi_hop_count` | No | **No** — `retained_chain` |

---

### Q1 — Complete triple retriever output

**Question:** `What is the gender of Imane Idrissi?`  
**Anchor:** `http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2`  
**Stats:** before **8** → after **7** (removed `rdf:type → owl:NamedIndividual`)

<details>
<summary>Before filter (8 triples)</summary>

```
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated> <http://ontology.eil.utoronto.ca/icity/COVID#vaccination_course_00016>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasCovidTest> <http://ontology.eil.utoronto.ca/icity/COVID#covid_test_visit_00021>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasState> <http://ontology.eil.utoronto.ca/icity/COVID#health_state_record_00024>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/Person/hasSex> <http://ontology.eil.utoronto.ca/icity/Person/female>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#BreakThroughInfectionPerson>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/Person/Person>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#NamedIndividual>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/2000/01/rdf-schema#label> <Imane Idrissi>
```

</details>

<details>
<summary>After filter — prompt input (7 triples)</summary>

```
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated> <http://ontology.eil.utoronto.ca/icity/COVID#vaccination_course_00016>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasCovidTest> <http://ontology.eil.utoronto.ca/icity/COVID#covid_test_visit_00021>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/COVID#hasState> <http://ontology.eil.utoronto.ca/icity/COVID#health_state_record_00024>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/Person/hasSex> <http://ontology.eil.utoronto.ca/icity/Person/female>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#BreakThroughInfectionPerson>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/Person/Person>
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://www.w3.org/2000/01/rdf-schema#label> <Imane Idrissi>
```

</details>

---

### Q2 — Complete triple retriever output (not in COUNT prompt)

**Question:** `How many Super Spreaders are recorded?`  
**Anchor:** `http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader` (OWL **class**)  
**Stats:** before **13** → after **11**  
**Prompt:** `build_prompt_single_hop_count` sets `"triples": []` regardless.

For a **class** anchor, BFS includes **incoming** `?instance rdf:type SuperSpreader` (seven person instances in the KG) plus class axioms (`rdfs:label`, `subClassOf`, list head for `owl:equivalentClass`).

<details>
<summary>Before filter (13 triples)</summary>

```
<http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#Class>
<http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> <http://www.w3.org/2000/01/rdf-schema#comment> <A super-spreader is a person who has been in contact with at least 5 people who subsequently developed Covid – within 14 days of contact, and do not live in the same household.>
<http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> <http://www.w3.org/2000/01/rdf-schema#label> <Super Spreader>
<http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> <http://www.w3.org/2000/01/rdf-schema#subClassOf> <http://ontology.eil.utoronto.ca/icity/COVID#CovidOntologyThing>
<http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> <http://www.w3.org/2002/07/owl#equivalentClass> <n7facdc2a5ce645c98326e05a8c799dd8b23>
<http://ontology.eil.utoronto.ca/icity/Person/person_imane_bensaid_3> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_mehdi_mouline_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_nadia_rais_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_nora_amrani_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_reda_amrani_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_reda_benjelloun_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_soukaina_berrada_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<n7facdc2a5ce645c98326e05a8c799dd8b6> <http://www.w3.org/1999/02/22-rdf-syntax-ns#first> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
```

</details>

<details>
<summary>After filter (11 triples) — still discarded at prompt</summary>

```
<http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#Class>
<http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> <http://www.w3.org/2000/01/rdf-schema#label> <Super Spreader>
<http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> <http://www.w3.org/2000/01/rdf-schema#subClassOf> <http://ontology.eil.utoronto.ca/icity/COVID#CovidOntologyThing>
<http://ontology.eil.utoronto.ca/icity/Person/person_imane_bensaid_3> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_mehdi_mouline_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_nadia_rais_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_nora_amrani_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_reda_amrani_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_reda_benjelloun_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<http://ontology.eil.utoronto.ca/icity/Person/person_soukaina_berrada_2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
<n7facdc2a5ce645c98326e05a8c799dd8b6> <http://www.w3.org/1999/02/22-rdf-syntax-ns#first> <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader>
```

</details>

Removed by filter: `rdfs:comment` (annotation), `owl:equivalentClass` blank-node restriction (OWL predicate).

---

### Q3 & Q4 — What replaces triple retrieval

Multi-hop pipelines do **not** call `TripleRetriever`. Evidence for the SPARQL prompt is:

| Artifact | Source module | Content |
|----------|---------------|---------|
| `retained_chain` | `multi_hop/pipeline.py` or `pipeline_count.py` | Ranked hops: `head`, `property_uri`, `tail`, `direction`, `top3_candidates` |
| `CHAIN WALKTHROUGH` | `prompt_builder_multihop(_count).py` | Text serialization of the chain |
| Property whitelist | `kgqa_whitelist.py` + bundles | Filters candidate predicates per sub-question |

See **Step 5** under Question 3 and Question 4 in this document for per-hop property URIs (equivalent to “multi-hop triples”).

---

### Related documentation

| Document | Content |
|----------|---------|
| `System/README_pipeline_single_hop.md` §3.6 | Interface summary |
| `System/README_SINGLE_HOP_PIPELINE.md` §6 | A vs B triple usage |
| `System/README_SINGLE_HOP_PROMPT_BUILDER.md` | How `triples` land in JSON |
| `System/schema_retrieval/tests/test_triple_retriever.py` | Unit tests for filter rules |

---

## Module Reference Index

| Module | Path | Role |
|--------|------|------|
| Question type detector | `System/question_type_detector.py` | Routes to single/multi hop pipelines |
| Hybrid extractor | `System/entity_extraction/hybrid_extractor.py` | Spans + literals for linking |
| Literal extractor | `System/entity_extraction/literal_extractor.py` | City, sex, symptom, outcome literals |
| EL orchestrator | `System/entity_linking/pipeline_orchestrator.py` | Chroma → CE → anchor |
| Cross-encoder reranker | `System/entity_linking/cross_encoder_reranker.py` | Top-1 entity per span |
| Schema retriever | `System/schema_retrieval/schema_retriever.py` | Hybrid schema context (single-hop) |
| Triple retriever | `System/schema_retrieval/triple_retriever.py` | 1-hop triples around anchor |
| Prompt builder | `System/prompt_builder.py` | Single-hop prompts |
| SPARQL generator | `System/sparql_generator.py` | LLM SPARQL + execute + correct/fallback |
| Multi-hop pipeline | `System/multi_hop/pipeline.py` | Decomposition + path ranking + SPARQL |
| Multi-hop COUNT | `System/multi_hop/pipeline_count.py` | COUNT decomposition + constraints |
| Bundle router | `System/multi_hop/routing/bundle_router.py` | Adapter to `kgqa_decomposer` router |
| Query decomposer | `System/query_decomposer.py` | NL sub-questions (multi-hop) |
| COUNT decomposer | `System/query_decomposer_count.py` | Bundle-aware COUNT decomposition |
| Decomposer COUNT impl | `System/kgqa_decomposer/decomposer_count.py` | Structured COUNT steps |

---

## Notes on Runtime vs Static Documentation

- **Chroma distances, cross-encoder logits, and LLM outputs** are not reproducible without running the pipeline; they are marked **[RUNTIME VALUE]**.
- **Gold SPARQL** blocks above come from project test datasets and ontology-verified predicates (`person_imane_idrissi_2` + `person:hasSex` for Q1, `person_hana_idrissi_2` for Q3, `SuperSpreader` for Q2, `covid:Rabat` + year 2021 for Q4).
- All entity URIs cited appear in `Application/ontology/covid_inferred.ttl` or standard namespace prefixes used therein.
