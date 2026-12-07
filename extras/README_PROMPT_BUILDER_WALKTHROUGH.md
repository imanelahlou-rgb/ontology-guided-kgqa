# Prompt Builder Walkthrough — Four Reference Questions

> **LLM prompts only:** see **[README_LLM_SPARQL_PROMPTS.md](README_LLM_SPARQL_PROMPTS.md)** (one section, four questions).

This document reconstructs how the **Prompt Builder** prepares the final GPT-4o prompt for each of the four canonical questions documented in [README_SYSTEM_WALKTHROUGH.md](README_SYSTEM_WALKTHROUGH.md). Content is derived from that walkthrough and from the implementation in:

- `System/prompt_builder.py` — single-hop builders
- `System/multi_hop/prompt_builder_multihop.py` — multi-hop SELECT
- `System/multi_hop/prompt_builder_multihop_count.py` — multi-hop COUNT

Values shown below are taken from the README and code unless marked **[RUNTIME VALUE]** or **[NOT SPECIFIED]**.

---

## Overview: How Prompts Reach GPT-4o

| Stage | Module | Output |
|-------|--------|--------|
| Prompt assembly | Prompt Builder (per pipeline) | `{"system": "...", "user": "..."}` |
| SPARQL generation | `sparql_generator.generate_sparql()` | Raw SPARQL string |
| Model | OpenAI `gpt-4o`, `temperature=0` | [NOT SPECIFIED in README; fixed in code] |

Single-hop prompts serialize context as **JSON inside the user message**. Multi-hop prompts add a **CHAIN WALKTHROUGH** (text) plus the same JSON block. COUNT multi-hop adds **TYPE CONSTRAINTS** and optional **city-filter** instructions when a city literal is present.

---

## Example 1 — Single-hop without COUNT

**Question:** `What is the gender of Imane Idrissi?`

**True single-hop (ontology):** one edge `covid:person_imane_idrissi_2 person:hasSex person:female .` — see [README_SYSTEM_WALKTHROUGH.md](README_SYSTEM_WALKTHROUGH.md) subsection *Why this is a true single-hop question*.

### 1. Pipeline used

`single_hop`

### 2. Prompt Builder module used

- Dispatcher: `build_prompt()` in `prompt_builder.py` (when `question_type == "single_hop"`)
- Builder: `build_prompt_single_hop()`

### 3. Inputs received by the Prompt Builder

| Input | Value (from README / `covid_inferred.ttl`) |
|-------|---------------------------------------------|
| **Original question** | `What is the gender of Imane Idrissi?` |
| **Anchor entity** | URI: `http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2`, Label: `Imane Idrissi`, Type: instance |
| **Other entities** | Likely `http://ontology.eil.utoronto.ca/icity/Person/hasSex`; possibly `person:female` — **[RUNTIME VALUE]** |
| **Schema candidates (top 5)** | See table below |
| **Triples (1-hop)** | See triple list below |
| **Retained chain** | Not used (single-hop) |
| **Extracted literals** | None (`gender` not in `LITERAL_SURFACE_MAP`; no `male`/`female` in question text) |
| **Type constraints** | Not used |
| **Prefixes** | `covid`, `person` — full map **[RUNTIME VALUE]** |
| **Few-shot examples** | None |

**Schema candidates (illustrative, from README Step 5):**

| URI | Type | Domain / range |
|-----|------|----------------|
| `http://ontology.eil.utoronto.ca/icity/Person/hasSex` | property | `person:Person` → `person:Sex` (male/female) |
| `http://ontology.eil.utoronto.ca/icity/Person/female` | instance | `person:Sex` |
| `http://ontology.eil.utoronto.ca/icity/Person/male` | instance | `person:Sex` |
| `http://ontology.eil.utoronto.ca/icity/Person/Sex` | class | — |
| `http://ontology.eil.utoronto.ca/icity/COVID#hasCovidTest` | property | Structural neighbor on anchor |

**Triples passed to prompt (decisive 1-hop edge from TTL):**

```text
<http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2> <http://ontology.eil.utoronto.ca/icity/Person/hasSex> <http://ontology.eil.utoronto.ca/icity/Person/female>
```

Additional anchor triples (vaccination, test, state) may appear in the full `triples` list — **[RUNTIME VALUE]**.

### 4. System prompt structure

Built by `build_prompt_single_hop()`. Sections included:

| Section | Included? | Source constant / rule |
|---------|-----------|-------------------------|
| Role line | Yes | SPARQL generator for COVID-19 ontology; one SELECT for single-hop |
| Ontology overview | Yes | `_ONTOLOGY_OVERVIEW` |
| Reification patterns | **No** | Removed from single-hop |
| Generation rules (shared) | Yes | `_GENERATION_RULES_SHARED` |
| Additional SELECT rules | Yes | `SELECT DISTINCT ?var`; use `prefixes` from JSON |
| COUNT rules | No | — |
| Multi-hop rules | No | — |
| Few-shot examples | No | — |

**Role line (paraphrased from code):** Generate exactly one valid SPARQL **SELECT** that retrieves a value (date, label, sex, etc.) for a single-hop question.

### 5. Reconstructed user prompt / JSON context

```json
{
  "prefixes": {
    "covid": "http://ontology.eil.utoronto.ca/icity/COVID#",
    "person": "http://ontology.eil.utoronto.ca/icity/Person/"
  },
  "anchor_entity": {
    "uri": "http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2",
    "label": "Imane Idrissi"
  },
  "other_entities": "[RUNTIME VALUE]",
  "schema_candidates": [
    {
      "uri": "http://ontology.eil.utoronto.ca/icity/Person/hasSex",
      "label": "has sex",
      "type": "property",
      "domain": "http://ontology.eil.utoronto.ca/icity/Person/Person",
      "range": "http://ontology.eil.utoronto.ca/icity/Person/Sex"
    }
  ],
  "triples": "[RUNTIME VALUE — includes person:hasSex → person:female]"
}
```

**User message wrapper:** CRITICAL RULES require exact anchor URI and only context URIs; no city filter.

### 6. How this prompt guides GPT-4o

1. **Ontology overview** includes Person and demographic attributes.
2. **Anchor URI** fixes `person_imane_idrissi_2` as the subject.
3. **Schema candidates** rank `person:hasSex` first for *gender* questions (bundle `person_identity` keywords include `gender`, `sex`).
4. **1-hop triple** shows the direct `hasSex` → `female` edge — model should emit **one** triple pattern, not `hasCovidTest` chains.
5. **SELECT rules** bind `?sex` (or similar) to the sex individual; answer label **Female**.

No intermediate `CovidTest` or reification path is required or valid for this question type.

### 7. Final expected SPARQL query

From README (one predicate traversal):

```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX person: <http://ontology.eil.utoronto.ca/icity/Person/>
SELECT DISTINCT ?sex WHERE {
  covid:person_imane_idrissi_2 person:hasSex ?sex .
}
```

**Expected answer (README):** `Female` (`person:female`)

---

## Example 2 — Single-hop with COUNT

**Question:** `How many Super Spreaders are recorded?`

### 1. Pipeline used

`single_hop_count`

### 2. Prompt Builder module used

- Dispatcher: `build_prompt()` when `question_type == "single_hop_count"`
- Builder: `build_prompt_single_hop_count()`

### 3. Inputs received by the Prompt Builder

| Input | Value |
|-------|--------|
| **Original question** | `How many Super Spreaders are recorded?` |
| **Anchor entity** | URI: `http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader`, Label: `Super Spreader` / `SuperSpreader`, **Type: class** |
| **Other entities** | Empty or minimal — **[RUNTIME VALUE]** |
| **Schema candidates (top 5)** | `SuperSpreader` (class), `rdf:type` (property) — labels/comments **[RUNTIME VALUE]** |
| **Triples** | **Empty list** — code sets `triples=[]` in `_build_context_json()` for COUNT |
| **Retained chain** | Not used |
| **Extracted literals** | None |
| **Type constraints** | Not used |
| **Prefixes** | At minimum `covid` — **[RUNTIME VALUE]** |
| **COUNT template** | See below |
| **Few-shot examples** | None |

**COUNT template** (`select_count_template()` output, from README):

```sparql
SELECT (COUNT(DISTINCT ?x) AS ?count)
WHERE {
    -- write minimum triple patterns here --
}
```

### 4. System prompt structure

| Section | Included? |
|---------|-----------|
| Role line | Yes — generate SPARQL **COUNT** for single-hop counting |
| Ontology overview | Yes — `_ONTOLOGY_OVERVIEW` |
| Reification patterns | **No** |
| Generation rules (shared) | Yes — `_GENERATION_RULES_SHARED` |
| COUNT additional rules | Yes — strict template; `COUNT(DISTINCT ?x)`; class vs instance anchor handling |
| Multi-hop rules | No |
| Few-shot examples | No |

**COUNT anchor rules (from code):**

- If anchor is a **CLASS** → start with `?x rdf:type <CLASS_URI> .`
- If anchor is an **INSTANCE** → anchor as subject of first pattern
- Use **minimum** triple patterns; if class alone suffices, only `rdf:type`

### 5. Reconstructed user prompt / JSON context

```json
{
  "prefixes": {
    "covid": "http://ontology.eil.utoronto.ca/icity/COVID#"
  },
  "anchor_entity": {
    "uri": "http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader",
    "label": "Super Spreader"
  },
  "other_entities": [],
  "schema_candidates": "[RUNTIME VALUE]",
  "triples": [],
  "count_template": "SELECT (COUNT(DISTINCT ?x) AS ?count)\nWHERE {\n    -- write minimum triple patterns here --\n}"
}
```

**CRITICAL RULES (user message, from code):** emphasize exact anchor URI, only context URIs, exact COUNT form, minimum patterns, prefixes, no markdown.

### 6. How this prompt guides GPT-4o

1. Class anchor `SuperSpreader` + question “how many” → model should use `?x a covid:SuperSpreader` only (per rule 6: minimum patterns).
2. `count_template` fixes the SELECT head as `(COUNT(DISTINCT ?x) AS ?count)`.
3. No triples in context prevent inventing extra edges.
4. No reification block avoids multi-hop date/address patterns.

### 7. Final expected SPARQL query

From README:

```sparql
SELECT (COUNT(DISTINCT ?e) AS ?count)
WHERE {
  ?e a <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> .
}
```

**Expected answer:** `7`

---

## Example 3 — Multi-hop without COUNT

**Question:** `On what date did Hana Idrissi receive her COVID-19 vaccination?`

### 1. Pipeline used

`multi_hop`

### 2. Prompt Builder module used

`build_prompt_multihop()` in `multi_hop/prompt_builder_multihop.py`

(Not routed through `build_prompt()` in `prompt_builder.py`, which raises for `multi_hop_count` only.)

### 3. Inputs received by the Prompt Builder

| Input | Value |
|-------|--------|
| **Original question** | `On what date did Hana Idrissi receive her COVID-19 vaccination?` |
| **Anchor entity** | URI: `http://ontology.eil.utoronto.ca/icity/COVID#person_hana_idrissi_2`, Label: `Hana Idrissi`, `node_type`: **instance** (from `classify_node` on chain head) |
| **Other entities / entities list** | Linked entities passed into `build_prompt_multihop(entities=...)` — full list **[RUNTIME VALUE]** |
| **Schema candidates** | Not a separate JSON field in multi-hop prompt; property metadata may appear in **SCHEMA DESCRIPTIONS** from chain — **[RUNTIME VALUE]** |
| **Triples** | Not passed as 1-hop list; path encoded in **retained_chain** |
| **Retained chain** | 3 hops — see table |
| **Extracted literals** | None |
| **Type constraints** | None |
| **Prefixes** | `covid`, `activity`, `time` (from README) |
| **Few-shot examples** | Yes — up to 2 from `data/few_shot_multihop_dataset.json`; strategy `vaccination_date` pattern match or similarity fallback — exact entries **[RUNTIME VALUE]** |

**Retained chain (from README Step 6):**

| Hop | Head | Property URI | Tail (variable) | Direction | Verbalization (example) |
|-----|------|--------------|-----------------|-----------|-------------------------|
| 1 | `http://ontology.eil.utoronto.ca/icity/COVID#person_hana_idrissi_2` | `http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated` | `?hop1_tail` | outgoing | Person → Vaccination |
| 2 | `?hop1_tail` | `http://ontology.eil.utoronto.ca/icity/Activity/beginOf` | `?hop2_tail` | outgoing | Vaccination → Instant |
| 3 | `?hop2_tail` | `http://www.w3.org/2006/time#inXSDDate` | `?answer` | outgoing | Instant → XSD date |

**Per-hop `top3_candidates`:** Present in JSON when produced by pipeline — contents **[RUNTIME VALUE]**

**Derived prompt fields:**

| Field | Value |
|-------|--------|
| `n_hops` | `3` |
| `tail_node_type` | `literal` (date via `inXSDDate`) — **[RUNTIME VALUE]** if not logged |

### 4. System prompt structure

Built by `build_system_prompt_multihop()`.

| Section | Included? |
|---------|-----------|
| Role line | Yes — one SELECT chaining all traversal steps |
| Ontology overview | Yes — `_ONTOLOGY_OVERVIEW` |
| Reification patterns | Yes — `_REIFICATION_PATTERNS` (event dates, address, health state, …) |
| Generation rules (shared) | Yes — `_GENERATION_RULES_SHARED` |
| Few-shot examples | Yes — `FEW-SHOT EXAMPLES` block (0–2 entries) when `select_few_shots()` returns matches |
| Multi-hop specific rules | Yes — `_MULTI_HOP_SPECIFIC_RULES` |

**Reification patterns relevant to this question (from code):**

```text
1. Date of an event (test, vaccination, contact):
   ?event activity:beginOf/time:inXSDDate ?date
```

**Few-shot selection logic:** `PROPERTY_PATTERNS["vaccination_date"]` → `hasBeenVaccinated`, `beginOf`, `inXSDDate` matched against chain property URIs → type `vaccination_date` in dataset.

### 5. Reconstructed user prompt / JSON context

**JSON context** (`_build_context_json_multihop()`):

```json
{
  "prefixes": {
    "covid": "http://ontology.eil.utoronto.ca/icity/COVID#",
    "activity": "http://ontology.eil.utoronto.ca/icity/Activity/",
    "time": "http://www.w3.org/2006/time#"
  },
  "anchor_entity": {
    "uri": "http://ontology.eil.utoronto.ca/icity/COVID#person_hana_idrissi_2",
    "label": "Hana Idrissi",
    "node_type": "instance"
  },
  "n_hops": 3,
  "tail_node_type": "literal",
  "retained_chain": [
    {
      "hop": 1,
      "head": "http://ontology.eil.utoronto.ca/icity/COVID#person_hana_idrissi_2",
      "property_uri": "http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated",
      "tail": "?hop1_tail",
      "direction": "outgoing",
      "verbalization": "[RUNTIME VALUE]",
      "top3_candidates": "[RUNTIME VALUE]"
    },
    {
      "hop": 2,
      "head": "?hop1_tail",
      "property_uri": "http://ontology.eil.utoronto.ca/icity/Activity/beginOf",
      "tail": "?hop2_tail",
      "direction": "outgoing",
      "verbalization": "[RUNTIME VALUE]",
      "top3_candidates": "[RUNTIME VALUE]"
    },
    {
      "hop": 3,
      "head": "?hop2_tail",
      "property_uri": "http://www.w3.org/2006/time#inXSDDate",
      "tail": "?answer",
      "direction": "outgoing",
      "verbalization": "[RUNTIME VALUE]",
      "top3_candidates": "[RUNTIME VALUE]"
    }
  ]
}
```

**CHAIN WALKTHROUGH (text section, from `_build_chain_for_prompt()`):** repeats each hop’s head URI, property URI, tail, direction, optional `top3_candidates` with CE scores.

**SCHEMA DESCRIPTIONS:** **[RUNTIME VALUE]** — only if property label/comment/domain/range available on hops.

**User CRITICAL RULES:** use exact anchor URI as first subject (instance); chain all 3 hops; anonymous variables; project `?answer` as literal; emit PREFIXes; SPARQL only.

### 6. How this prompt guides GPT-4o

1. **Reification + few-shots** teach the `hasBeenVaccinated` → `beginOf` → `inXSDDate` chain.
2. **retained_chain** supplies allowed predicate URIs per hop; `top3_candidates` allow swapping rank-1 if incoherent.
3. **`n_hops` and tail_node_type** tell the model to bind the final XSD date to `?answer`.
4. **Instance anchor** → first triple subject is the fixed person URI (not `?subject a Class`).
5. Bundles (`vaccination`, etc.) influenced property ranking **before** prompt build but are **not** injected into the decomposer prompt for standard multi-hop (README Step 4).

### 7. Final expected SPARQL query

From README (`data/test_multihop_pipeline.json` T01):

```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX time: <http://www.w3.org/2006/time#>
SELECT ?answer WHERE {
  <http://ontology.eil.utoronto.ca/icity/COVID#person_hana_idrissi_2> covid:hasBeenVaccinated ?hop1_tail .
  ?hop1_tail activity:beginOf ?hop2_tail .
  ?hop2_tail time:inXSDDate ?answer .
}
```

**Expected answer:** `2021-03-19`

---

## Example 4 — Multi-hop with COUNT

**Question:** `How many persons living in Rabat were vaccinated in 2021?`

### 1. Pipeline used

`multi_hop_count`

### 2. Prompt Builder module used

`build_prompt_multihop_count()` in `multi_hop/prompt_builder_multihop_count.py`

### 3. Inputs received by the Prompt Builder

| Input | Value |
|-------|--------|
| **Original question** | `How many persons living in Rabat were vaccinated in 2021?` |
| **Anchor entity** | `http://ontology.eil.utoronto.ca/icity/Person/Person` or none with `?target` — **[RUNTIME VALUE]**; README: class-anchored COUNT |
| **Other entities / entities list** | **[RUNTIME VALUE]** |
| **Schema candidates** | Encoded via chain + bundles (not separate JSON list) |
| **Triples** | Not used as flat 1-hop list |
| **Retained chain** | README: 4 logical hops in SPARQL (vaccination date + address); table lists up to 6 property steps — exact serialized hops **[RUNTIME VALUE]** |
| **Extracted literals** | `Rabat` → `http://ontology.eil.utoronto.ca/icity/COVID#Rabat` |
| **Type constraints** | `class_uri`: `http://ontology.eil.utoronto.ca/icity/Person/Person`; `constraint_kind`: class filter on `?target`; `sq_index`: **[RUNTIME VALUE]** |
| **Prefixes** | `covid`, `ihouse`, `icontact`, `activity`, `time` (README); code also documents `person` in `_SPARQL_HARD_RULES_COUNT` |
| **Few-shot examples** | Yes — from `data/few_shot_multihop_count_dataset.json`; pattern `count_vaccinated_by_year_city` — exact entries **[RUNTIME VALUE]** |
| **count_sq** | Terminal sub-question text e.g. `COUNT how many distinct persons remain.` — **[RUNTIME VALUE]** |

**Reference retained chain (logical, from README Step 6):**

| Step | Property | Notes |
|------|----------|--------|
| 1 | `covid:hasBeenVaccinated` | `?target` → vaccination |
| 2 | `activity:beginOf` | → instant |
| 3 | `time:inXSDDate` | → date; FILTER year `2021` |
| 4 | `icity-household:isMemberOfHousehold` | → household |
| 5 | `icontact:hasAddress` | → address |
| 6 | `icontact:hasCity` | → `covid:Rabat` |

**Decomposition reference (MHC_07, not injected into SPARQL prompt JSON but used upstream):**

| SQ | Text |
|----|------|
| 1 | Which persons were vaccinated in 2021? |
| 2 | Which of these persons live in Rabat? |
| 3 | COUNT how many distinct persons remain. |

### 4. System prompt structure

Built by `build_system_prompt_multihop_count()`.

| Section | Included? |
|---------|-----------|
| Role line | Yes — one SPARQL **COUNT** at end of multi-hop traversal |
| Ontology overview | Yes |
| Reification patterns | Yes — `_REIFICATION_PATTERNS` |
| Generation rules (shared) | Yes |
| Few-shot examples | Yes — from `FEW_SHOT_DB_COUNT` (`count_vaccinated_by_year_city`) |
| Multi-hop COUNT rules | Yes — `_MULTI_HOP_COUNT_RULES` |
| SPARQL hard rules (COUNT) | Yes — `_SPARQL_HARD_RULES_COUNT` (prefixes, city chain, health state, type constraints) |

**Additional hard rules in `_SPARQL_HARD_RULES_COUNT` (summary):**

- Mandated PREFIX set for covid / ihouse / icontact / activity / time / person
- City filter: 3-hop `isMemberOfHousehold` → `hasAddress` → `hasCity`
- `SELECT (COUNT(DISTINCT ?target) AS ?count)` only
- Year filter: `FILTER(SUBSTR(STR(?date), 1, 4) = "YYYY")` when required

### 5. Reconstructed user prompt / JSON context

**JSON context** (`_build_context_json_multihop()` with `tail_node_type="integer"`, optional `count_sq`):

```json
{
  "prefixes": {
    "covid": "http://ontology.eil.utoronto.ca/icity/COVID#",
    "ihouse": "http://ontology.eil.utoronto.ca/icity/Household/",
    "icontact": "http://ontology.eil.utoronto.ca/icontact.owl#",
    "activity": "http://ontology.eil.utoronto.ca/icity/Activity/",
    "time": "http://www.w3.org/2006/time#"
  },
  "anchor_entity": {
    "uri": "[RUNTIME VALUE — e.g. http://ontology.eil.utoronto.ca/icity/Person/Person]",
    "label": "[RUNTIME VALUE]",
    "node_type": "class"
  },
  "n_hops": "[RUNTIME VALUE — len(retained_chain)]",
  "tail_node_type": "integer",
  "retained_chain": "[RUNTIME VALUE — hop objects with property_uri, top3_candidates]",
  "type_constraints": [
    {
      "class_uri": "http://ontology.eil.utoronto.ca/icity/Person/Person",
      "class_label": "[RUNTIME VALUE]",
      "sq_index": "[RUNTIME VALUE]",
      "sq_text": "[RUNTIME VALUE]"
    }
  ],
  "count_sq": "[RUNTIME VALUE]"
}
```

**TYPE CONSTRAINTS (text, user message):**

```text
  - CLASS constraint: use
      ?target a <http://ontology.eil.utoronto.ca/icity/Person/Person> .
```

**CHAIN WALKTHROUGH:** same format as Example 3.

**City filter (appended via `append_city_filter_prompt_parts` when Rabat literal present):**

From `prompt_builder.CITY_FILTER_PATTERN` with `<city_uri>` replaced by `http://ontology.eil.utoronto.ca/icity/COVID#Rabat`:

```text
CITY FILTER — when the question filters by city, you MUST use this exact 3-hop chain:
  ?target <ihouse:isMemberOfHousehold> ?h1 .
  ?h1 <icontact:hasAddress> ?h2 .
  ?h2 <icontact:hasCity> <http://ontology.eil.utoronto.ca/icity/COVID#Rabat> .
```

**User COUNT CRITICAL RULES:** `?target` only; `SELECT (COUNT(DISTINCT ?target) AS ?count)`; combine type constraints + all chain hops; year FILTER for 2021; no ORDER BY/LIMIT.

### 6. How this prompt guides GPT-4o

1. **Type constraint** scopes `?target` to `person:Person`.
2. **Retained chain** adds vaccination date path and household–address–city path.
3. **Hard rules** enforce Rabat via household (never direct `hasCity` on person).
4. **Few-shots** (`count_vaccinated_by_year_city`) mirror MHC_07 structure.
5. **COUNT rules** forbid `SELECT DISTINCT ?answer`; counted variable must be `?target`.
6. Year **2021** → `FILTER(SUBSTR(STR(?date), 1, 4) = "2021")` on vaccination date variable.
7. Bundles (`vaccination`, `address`, `household_membership`) were injected in **DecomposerCount** upstream; SPARQL builder consumes the resulting chain, not raw bundle JSON.

### 7. Final expected SPARQL query

From README (`data/multihop_count_test_dataset.json` MHC_07):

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

**Expected answer:** `48`

---

## Cross-Example Comparison

| Aspect | Q1 Single-hop | Q2 Single-hop COUNT | Q3 Multi-hop | Q4 Multi-hop COUNT |
|--------|---------------|---------------------|--------------|-------------------|
| Builder function | `build_prompt_single_hop` | `build_prompt_single_hop_count` | `build_prompt_multihop` | `build_prompt_multihop_count` |
| Reification in system prompt | No | No | Yes | Yes |
| Few-shots in system prompt | No | No | Yes (≤2) | Yes (≤2) |
| JSON `triples` field | Yes | Empty `[]` | No (chain instead) | No |
| `retained_chain` in JSON | No | No | Yes | Yes |
| `type_constraints` in user prompt | No | No | No | Yes |
| City filter in user prompt | No | No | No | Yes (Rabat) |
| SPARQL shape enforced | `SELECT DISTINCT ?sex` — one `person:hasSex` triple | `COUNT(DISTINCT ?x)` | `SELECT ?answer` chain | `COUNT(DISTINCT ?target)` |
| NL fallback on SPARQL fail | Yes (single-hop only) | No | No | No |

---

## Shared Constants Reference

The following blocks are imported from `prompt_builder.py` into multi-hop builders:

- **`_ONTOLOGY_OVERVIEW`** — domain description and top-level classes (Person, CovidTest, Vaccination, SuperSpreader, Household, Address, …).
- **`_GENERATION_RULES_SHARED`** — use only provided URIs/prefixes; property paths allowed; SPARQL-only output.
- **`_REIFICATION_PATTERNS`** — seven reification recipes (dates, age, address, health state, …).

Multi-hop-only: **`_MULTI_HOP_SPECIFIC_RULES`** or **`_MULTI_HOP_COUNT_RULES`** plus optional **`_SPARQL_HARD_RULES_COUNT`**.

---

*Static analysis aligned with README_SYSTEM_WALKTHROUGH.md and System prompt builder source. Runtime-only fields (exact few-shot rows, CE scores, full `other_entities`, complete prefix maps) are marked **[RUNTIME VALUE]**.*
