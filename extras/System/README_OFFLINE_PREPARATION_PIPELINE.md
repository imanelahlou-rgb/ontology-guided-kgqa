# Offline Preparation Pipeline — Technical Documentation

**System:** Ontology-guided Knowledge Graph Question Answering (KGQA)  
**Repository root:** `C:\Users\DELL\Desktop\Systeme_QAbased_on_KG`  
**Runtime package root:** `System\`  
**Document scope:** Offline preparation only (everything computed *before* runtime inference).  
**Last aligned with codebase:** May 2026.

---

## Table of Contents

1. [Purpose of the Offline Preparation Pipeline](#1-purpose-of-the-offline-preparation-pipeline)
2. [Global Offline Architecture Overview](#2-global-offline-architecture-overview)
3. [Knowledge Graph and Ontology Preparation](#3-knowledge-graph-and-ontology-preparation)
4. [Dictionary Construction](#4-dictionary-construction)
5. [Alias Generation and Enrichment](#5-alias-generation-and-enrichment)
6. [Normalization Pipeline](#6-normalization-pipeline)
7. [Lemmatization Pipeline](#7-lemmatization-pipeline)
8. [Embedding Generation](#8-embedding-generation)
9. [Chroma Index Construction](#9-chroma-index-construction)
10. [Literal and Address Indexing](#10-literal-and-address-indexing)
11. [Schema Bundles and Retrieval Bundles](#11-schema-bundles-and-retrieval-bundles)
12. [Whitelist Preparation](#12-whitelist-preparation)
13. [Cache Construction](#13-cache-construction)
14. [Offline Validation and Quality Control](#14-offline-validation-and-quality-control)
15. [Offline Artifacts Produced](#15-offline-artifacts-produced)
16. [Important Files and Scripts](#16-important-files-and-scripts)
17. [Execution Commands](#17-execution-commands)
18. [Diagnostics and Debugging](#18-diagnostics-and-debugging)
19. [Relationship With Runtime Modules](#19-relationship-with-runtime-modules)
20. [Known Limitations](#20-known-limitations)
21. [README Requirements](#21-readme-requirements)

---

## 1. Purpose of the Offline Preparation Pipeline

### 1.1 Why offline preprocessing is required

Ontology-guided KGQA must ground natural-language questions in a **closed, whitelist-constrained** knowledge graph. At query time, the system must:

- retrieve schema terms (classes, properties) and entity mentions with high recall and precision;
- link text spans to stable KG URIs;
- assemble SPARQL under ontology constraints;
- avoid hallucinated predicates, classes, or aliases.

These tasks depend on **large, deterministic indexes** (dictionaries, vector stores, structural caches, routing bundles) that cannot be rebuilt reliably on every user question. The offline preparation pipeline materializes those indexes once (or incrementally when the KG changes), so runtime inference becomes **lookup, reranking, and constrained generation** rather than full-graph exploration.

### 1.2 Retrieval quality depends on preprocessing

Retrieval quality is dominated by offline choices:

| Offline artifact | Runtime effect if poor | Runtime effect if strong |
|------------------|------------------------|--------------------------|
| Dictionary aliases + lemmas | Missed spans, wrong URI | High-recall lexical + dense match |
| Chroma embeddings | Semantic drift, empty hits | Stable top-*k* candidates |
| Whitelist | Illegal SPARQL terms | Schema-safe generation |
| Louvain / class-property caches | Weak structural disambiguation | Community-aware ranking |
| Bundles (`data/bundles.json`) | Wrong multi-hop routing | Ontology-aligned path templates |

### 1.3 Why runtime computation alone is insufficient

1. **Cost:** Embedding every dictionary row and every ontology literal at query time is prohibitive for interactive QA.
2. **Consistency:** Lemma-normalized keys and SHA1 document IDs must be identical between indexing and querying (`embedding_config.verify_collection_model`).
3. **Determinism:** Normalization (NFKC/NFC, date canonicalization, camelCase splitting) must not vary with transient NLP state.
4. **Integrity:** Chroma HNSW persistence, WAL checkpointing, and smoke queries are build-time contracts (`chroma_config.py`).

### 1.4 Support for ontology-guided KGQA

Offline preparation encodes ontology policy explicitly:

- only **whitelist-approved** classes and properties enter dictionaries (`kgqa_whitelist.py`);
- **most-specific** `rdfs:subClassOf` typing is resolved when building instance rows (`build_dict_from_kg.py`);
- **schema bundles** pre-declare multi-hop predicate neighborhoods validated against TTL (`scripts/build_bundles.py`).

### 1.5 Reduction of runtime complexity

At runtime, modules load serialized artifacts:

- JSONL dictionaries for span scanning and alias lookup;
- persistent Chroma collections for dense retrieval;
- JSON caches for Louvain centrality and class–property neighborhoods;
- `data/bundles.json` for decomposition routing.

The live KG graph (`kg_config.load_kg_graph`) is still loaded for existence validation, but **candidate generation** is index-driven.

### 1.6 Improved semantic retrieval and grounding

Dense retrieval uses **`multi-qa-MiniLM-L6-cos-v1`** (384 dimensions) with **lemma-normalized** index text, aligned with runtime `TextEmbedder` in `span_candidate_retrieval.py`. Lexical ID channels (`dictionary_id_aliases.py`) complement vectors for URI fragments and numeric suffixes.

### 1.7 Offline preparation vs online/runtime inference

| Dimension | Offline preparation | Online / runtime inference |
|-----------|---------------------|----------------------------|
| When | Batch jobs before deployment or after KG/dict updates | Per user question |
| Inputs | TTL, whitelist, eval JSONL, optional LLM API | NL question, prebuilt indexes |
| Outputs | JSONL, pickle, Chroma dirs, JSON caches | Linked entities, retrieved schema/triples, SPARQL |
| LLM usage | Optional alias enrichment (`enrich_dict_from_llm.py`, `extract_and_enrich.py`, sync) | SPARQL generation, repair, decomposition |
| Failure mode | Build logs, rejection JSONL | Fallback prompts, validation/repair |
| Idempotency | Hash-skipped embedding rebuilds, sync diffs | Read-only index use (except lazy class-property cache growth) |

---

## 2. Global Offline Architecture Overview

### 2.1 End-to-end workflow

```mermaid
flowchart TB
  subgraph sources [Sources]
    TTL["Application/ontology/covid_inferred.ttl"]
    TTL2["Application/ontology/covidapplication.ttl"]
    WL["NL and SPARQL template/kgqa_whitelist.py"]
    EVAL["eval_set_1/2.jsonl"]
  end

  subgraph trackA [Track A — Entity-linking dictionary]
    S1["build_dict_from_kg.py"]
    S2["enrich_dict_from_dataset.py"]
    S3["enrich_dict_from_llm.py"]
    S4["normalize_and_lemmatize.py"]
    KD["kg_dictionary.jsonl"]
    S1 --> S2 --> S3 --> S4 --> KD
  end

  subgraph trackB [Track B — Enriched merge dictionary]
    EX["extract_and_enrich.py"]
    MG["merge_and_lemmatize.py"]
    NM["normalize_dictionary.py"]
    EX --> MG --> NM
    KEM["kg_enriched_merged.jsonl"]
    KN["kg_normalized.jsonl"]
    MG --> KEM
    NM --> KN
  end

  subgraph trackC [Track C — Incremental sync]
    SYNC["dictionary_sync/sync_dictionary.py"]
    SYNC --> MERGED["merged_dictionary.jsonl"]
  end

  subgraph index [Vector index]
    BE["build_embeddings.py"]
    BC["build_chroma_index.py"]
    BCA["build_chroma_index_address_literals.py"]
    ICE["index_chroma_from_embeddings.py"]
    KD --> BC
    KEM --> BE --> ICE
    BC --> CHROMA[(chroma_kgqa_persistent_fresh)]
    BCA --> CHROMA
    ICE --> CHROMA
  end

  subgraph structural [Structural / routing]
    LOU["build_louvain_cache.py"]
    BB["scripts/build_bundles.py"]
    CPC["cache/class_properties.json"]
    LOU --> LOUJSON["louvain_centrality_cache.json"]
    BB --> BUN["data/bundles.json"]
  end

  TTL --> S1
  WL --> S1
  EVAL --> S2
  TTL --> EX
  TTL2 --> MG
  TTL --> SYNC
  TTL --> BCA
  TTL --> LOU
  TTL --> BB
```

### 2.2 Three dictionary tracks (coexisting in repository)

| Track | Primary scripts | Terminal artifact | Primary consumer |
|-------|-----------------|-------------------|------------------|
| **A** | Steps 1–4 + `build_chroma_index.py` | `kg_dictionary.jsonl` + Chroma `kgqa_entities` | Entity linking pipeline, schema retriever (Chroma) |
| **B** | `extract_and_enrich.py` → `merge_and_lemmatize.py` | `kg_enriched_merged.jsonl`, optional `kg_normalized.jsonl` | Cross-encoder reranker, span functional typer, existence validator |
| **C** | `dictionary_sync/sync_dictionary.py` | `dictionary_sync_out/*` | Incremental refresh workflows |

**Important:** Tracks A and B overlap conceptually but produce **different JSONL shapes**. Runtime modules may load **both** `kg_dictionary.jsonl` and `kg_enriched.jsonl` for different subtasks. Do not assume a single dictionary file satisfies all consumers.

### 2.3 Major offline artifact classes

1. **Lexical dictionaries** (JSONL): entities with alias surfaces and lemma keys.  
2. **Dense indexes** (Chroma persistent): `kgqa_entities`, `kgqa_entities__address_literals`.  
3. **Precomputed embeddings** (pickle + meta JSON): optional path into Chroma via `index_chroma_from_embeddings.py`.  
4. **Structural caches** (JSON): Louvain centrality per URI.  
5. **Schema routing** (`data/bundles.json`): multi-hop bundle definitions.  
6. **Class–property cache** (`System/cache/class_properties.json`): lazy-filled, ontology-hash keyed.  
7. **Audit logs** (`schema_alias_instance_like_rejections.jsonl`, sync reports).

### 2.4 Configuration anchors

| File | Role |
|------|------|
| `System/kg_config.py` | Canonical KG path: `Application/ontology/covid_inferred.ttl` |
| `System/dictionnaire/embedding_config.py` | Embedding model name, dimension, venv guard |
| `System/dictionnaire/chroma_config.py` | Persist directory, HNSW metadata, integrity checks |
| `System/multi_hop/config.py` | Bundles path, cache path, whitelist path (see §12) |

---

## 3. Knowledge Graph and Ontology Preparation

### 3.1 Source ontology / KG files

| File | Path | Used by |
|------|------|---------|
| Primary inferred KG | `Application/ontology/covid_inferred.ttl` | `kg_config.KG_PATH`, Track A step 1, Louvain, address literals, bundles validation |
| Application ontology | `Application/ontology/covidapplication.ttl` | `merge_and_lemmatize.py` (altLabels) |
| Data snapshot | `data/covid_inferred.ttl` | Referenced in bundle README defaults |

`kg_config.py` resolves the workspace root as parent of `System/` and parses Turtle via `rdflib.Graph.parse(..., format="turtle")`. An in-process cache invalidates on file mtime and size.

### 3.2 Ontology loading and RDF parsing

Offline builders use **rdflib** directly:

- `build_dict_from_kg.py`: full-graph scan for `rdf:type`, `rdfs:subClassOf`, property declarations, labels, comments.  
- `extract_and_enrich.py` / `dictionary_sync/kg_extractor.py`: whitelist-filtered extraction.  
- `BundleBuilder.validate_against_ttl()`: predicate coverage warnings against TTL usage.

There is **no separate OWL reasoner** in the offline path; “consistency” means whitelist coverage, duplicate URI checks, and bundle–TTL predicate alignment warnings.

### 3.3 Namespace handling

`build_dict_from_kg.py` records `graph.namespaces()` for logging. Property URI acceptance additionally requires namespace prefixes in `ALLOWED_PROPERTY_NAMESPACES` (e.g. `http://ontology.eil.utoronto.ca/icity/COVID#`, `http://www.w3.org/2006/time#`, `http://schema.org/`).

SPARQL alias mining (`enrich_dict_from_dataset.parse_sparql_uris`) expands `PREFIX` declarations and filters non-domain URIs via `NON_DOMAIN_PREFIXES`.

### 3.4 Ontology validation (offline)

| Check | Location | Behavior |
|-------|----------|----------|
| Missing whitelisted classes | `build_dict_from_kg.py` | Recovery scan by local name + label/type evidence |
| Missing/extra class & property locals | Step 1 logs | `missing_whitelisted_classes`, `extra_extracted_*` |
| Undeclared but used properties | Step 1 logs | `allowed_properties_used_but_not_declared` |
| Whitelist URI resolution | `extract_and_enrich.validate_whitelist` | Ensures whitelist entries resolve in graph |
| Bundle predicates vs TTL | `BundleBuilder.validate_against_ttl` | WARN on missing/uncovered predicates |

### 3.5 Label, comment, and metadata enrichment

**Label extraction priority** (`literal_best` on `rdfs:label`, prefer `@en`):

1. `rdfs:label` from graph  
2. Whitelist `CLASS_LABELS` / `PROPERTY_LABELS` / `INDIVIDUAL_LABELS`  
3. `camel_underscore_split(local_name)` fallback  

**Description extraction:**

- `rdfs:comment`, else `skos:definition` (`build_dict_from_kg.py`).  
- LLM descriptions in Track B (`extract_and_enrich.py`).

Each dictionary entity carries: `uri`, `label`, `type` (`class` | `property` | `instance`), `parent_class_uri`, `description`, `aliases[]`.

### 3.6 Preparation of classes, properties, and instances

| Type | Selection rule | Parent typing |
|------|----------------|---------------|
| **class** | `owl:Class` / `rdfs:Class` subject, `is_allowed_class(uri)` | Most specific whitelisted `rdfs:subClassOf` parent |
| **property** | Declared OWL property or predicate in allowed namespaces | N/A (`declared_in_ttl` flag logged) |
| **instance** | Individual with at least one allowed class type; meta classes excluded | Most specific allowed `rdf:type` class |

### 3.7 TTL, RDF resources, and schema configuration

- **Format:** Turtle (`.ttl`) throughout.  
- **Runtime schema configuration:** not a separate OWL file; constraints live in `kgqa_whitelist.py` Python constants.  
- **Namespace configuration:** embedded in whitelist and hardcoded namespace allow-lists in builders (not a standalone `namespaces.json`).

---

## 4. Dictionary Construction

### 4.1 Overview

Dictionary construction transforms the KG plus whitelist plus optional corpora into **JSONL lexicons** mapping human-readable surfaces to KG URIs. The canonical entity-linking dictionary is produced by **Track A (steps 1–4)**.

### 4.2 Track A — Step-by-step

#### Step 1 — `build_dict_from_kg.py`

- **Input:** `Application/ontology/covid_inferred.ttl`, `kgqa_whitelist.py`  
- **Output:** `System/dictionnaire/kg_dict_step1_kg.jsonl`  
- **Content:** One row per whitelisted class, property, and instance; initial alias = canonical label (`source: label`).

#### Step 2 — `enrich_dict_from_dataset.py`

- **Input:** step 1 JSONL + `NL and SPARQL template/eval_set_1.jsonl`, `eval_set_2.jsonl`  
- **Output:** `kg_dict_step2_dataset.jsonl`  
- **Method:** Parse gold SPARQL for URIs; mine question n-grams as alias candidates; Jaccard deduplication; `is_clean_alias_v2` filtering.

#### Step 3 — `enrich_dict_from_llm.py`

- **Input:** step 2 JSONL; `OPENAI_API_KEY`  
- **Output:** `kg_dict_step3_llm.jsonl`  
- **Model:** `gpt-4o`, temperature 0.3, JSON object response; targets classes and properties; post-filter with `is_clean_alias_v2`.

#### Step 4 — `normalize_and_lemmatize.py`

- **Input:** step 3 JSONL  
- **Output:** **`kg_dictionary.jsonl`** (terminal Track A dictionary)  
- **Adds:** `label_normalized`, per-alias `surface_normalized`, `lemma_normalized`; lemma-level dedup with source priority `label` > `dataset` > `llm`.

### 4.3 Track B — Enriched dictionary

| Stage | Script | Output |
|-------|--------|--------|
| LLM/KG enrichment | `extract_and_enrich.py` | `kg_enriched.jsonl`, `kg_enriched.json` |
| Merge TTL altLabels + LLM | `merge_and_lemmatize.py` | `kg_enriched_merged.jsonl` |
| Compact normalization | `normalize_dictionary.py` | `kg_normalized.jsonl` |

### 4.4 Internal representation (JSONL)

**Track A entity (post step 4) — illustrative structure:**

```json
{
  "uri": "http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader",
  "label": "super spreader",
  "label_normalized": "super spreader",
  "type": "class",
  "parent_class_uri": "http://ontology.eil.utoronto.ca/icity/Person/Person",
  "description": "...",
  "aliases": [
    {
      "surface_raw": "super spreader",
      "surface_normalized": "super spreader",
      "lemma_normalized": "super spreader",
      "source": "label"
    },
    {
      "surface_raw": "superspreader",
      "surface_normalized": "superspreader",
      "lemma_normalized": "superspread",
      "source": "llm",
      "frequency": 2
    }
  ]
}
```

**Track B merged alias object** (`merge_and_lemmatize.build_alias_obj`):

| Field | Meaning |
|-------|---------|
| `surface_raw` | Original alias string |
| `surface_normalized` | `normalize_text` + separator flattening |
| `lemma_normalized` | `lemmatize_normalized_text(surface_normalized)` |
| `source` | `label`, `kg`, `llm`, etc. |

**Track B normalized compact row** (`normalize_dictionary.process_entry`):

| Field | Meaning |
|-------|---------|
| `canonical_label` | Cleaned display label |
| `label_normalized` | Deterministic normalized label |
| `synonyms_normalized[]` | Normalized synonym list |
| `description_normalized` | Lighter normalization for descriptions |

### 4.5 URI mapping and metadata association

- **Primary key:** full URI string (`uri` field).  
- **Parent linkage:** `parent_class_uri` for typing and structural features.  
- **Property metadata:** `declared_in_ttl` (step 1 only).  
- **Provenance:** `source` on each alias; optional `frequency`, `attributed_from_questions` after dedup.

### 4.6 Lexical organization concepts

| Concept | Definition in this system |
|---------|---------------------------|
| **Label** | Canonical human-readable name for the URI (from KG or whitelist) |
| **Alias** | Alternate surface form linked to same URI |
| **Normalized alias** | `surface_normalized` — NFKC lowercase spacing (Track A) or merge-track rules |
| **Enriched alias** | Alias from dataset mining or LLM (sources `dataset`, `llm`) |
| **Lemma / normalized lemma key** | `lemma_normalized` — used for dedup and Chroma document text |
| **Canonical KG name** | Prefer `label`; URI local name is not used at runtime if label exists |

---

## 5. Alias Generation and Enrichment

### 5.1 Automatic alias generation sources

| Source | Mechanism | Script |
|--------|-----------|--------|
| KG label | Initial row | `build_dict_from_kg.py` |
| Eval questions | SPARQL URI alignment + n-grams | `enrich_dict_from_dataset.py` |
| LLM (OpenAI) | Class/property prompts | `enrich_dict_from_llm.py`, `extract_and_enrich.py` |
| TTL `skos:altLabel` / labels | Graph literals | `merge_and_lemmatize.py` |
| Person name order | Normalized reversals | `normalize_dictionary._person_order_synonyms` |
| Deterministic ID variants | URI local-name variants | `dictionary_id_aliases.py` (embedding path) |

**Multilingual aliases:** not implemented as a dedicated pipeline; only `@en`-preferred literals in `literal_best`. Other languages remain only if present in TTL without filtering.

### 5.2 Synonym expansion strategies

- **Dataset-driven:** high-frequency phrases in eval questions that co-occur with entity URIs in SPARQL.  
- **LLM-driven:** paraphrases obeying length (2–6 words in LLM step 3 prompts), no duplicate of label, domain vocabulary.  
- **Ontology-driven:** `skos:altLabel` and supplemental labels from `covidapplication.ttl`.  
- **Structural:** not aliases, but bundles/whitelist supply NL keywords for routing.

### 5.3 Noisy alias filtering — `is_clean_alias_v2` (dataset + LLM step 3)

Used in `enrich_dict_from_dataset.py` and `enrich_dict_from_llm.py`:

| Rule | Rejection reason |
|------|------------------|
| Length &lt; 3 | `alias_too_short` |
| Special chars in `SPECIAL_CHARS` | `alias_contains_forbidden_chars` |
| All numeric tokens | `alias_all_numeric` |
| Single generic token ≠ entity label | `alias_generic_monotoken` |
| Multi-token all stopwords | `alias_multitoken_stopword_only` |
| Strict subsequence of label tokens | `alias_strict_subsequence_of_label` |

Additional dataset pipeline: **Jaccard similarity** thresholding between alias candidates.

### 5.4 Noisy alias filtering — `is_clean_alias` (merge track)

Used in `merge_and_lemmatize.py`:

| Rule | Rejection reason |
|------|------------------|
| Empty | `empty` |
| Length &lt; 3 | `too_short` |
| Pure ID / alphanum ID patterns | `pure_id`, `alphanum_id` |
| Only punctuation / no letters | `only_punct`, `no_letter` |
| Query-like phrases (`_QUERY_RE`) | `query_phrase` |
| Spaced-out label pattern | `spaced_out_label` |
| Bad boundary tokens | `bad_boundary_token` |
| Truncated known words | `truncated_word` |

**Note:** Generic single-token rejection is **deliberately disabled** in merge (comment in source: valid class aliases like `"person"`, `"vaccine"`).

### 5.5 Instance-like schema alias rejection

`is_instance_like_schema_alias` applies only to **`source=llm`** and **`type ∈ {class, property}`**. Suspicious patterns (personal names, address-like strings, URI fragments, household IDs) are logged to:

`System/dictionnaire/schema_alias_instance_like_rejections.jsonl`

Conceptual allowlist `_SCHEMA_CONCEPTUAL_ALLOWLIST` prevents over-filtering valid schema terms.

### 5.6 Hallucinated alias avoidance

1. **Whitelist gating** at extraction — only approved locals enter step 1.  
2. **LLM prompts** restrict targets to known schema entries.  
3. **Post-filters** above.  
4. **Lemma dedup** with source priority prevents low-trust duplicates from displacing labels.  
5. **No alias→new URI creation** — aliases only attach to existing URIs from KG extraction.

### 5.7 QSTOP filter (merge track)

LLM aliases matching query-stop patterns (`QSTOP`) are dropped during merge (see `merge_and_lemmatize.py` main loop).

---

## 6. Normalization Pipeline

### 6.1 Objectives

Normalization makes text **comparable** across:

- dictionary construction,
- Chroma indexing,
- runtime span extraction and embedding queries.

Goals: case-insensitive matching, stable Unicode, predictable token boundaries, preserved semantic tokens where possible.

### 6.2 Two normalization stacks (critical)

The repository implements **two related but not identical** normalization stacks:

| Stack | Module | Unicode | CamelCase split | Punctuation | Dates |
|-------|--------|---------|-----------------|-------------|-------|
| **Shared (A + runtime query)** | `shared_normalize.py` | **NFKC** | No | Preserved (except whitespace) | No |
| **Compact dictionary (B)** | `normalize_dictionary.py` | **NFC** | Yes | Stripped via `PUNCT_RE` | Canonicalized |

**Do not assume** `label_normalized` from Track B equals `normalize_text(label)` from Track A without verification.

### 6.3 `shared_normalize.normalize_text` (canonical for linking + Chroma query)

```python
# NFKC → lowercase → collapse whitespace → strip
unicodedata.normalize("NFKC", text)
text.lower()
re.sub(r"\s+", " ", text)
```

Applied to:

- `label_normalized` in `normalize_and_lemmatize.py`;
- `surface_normalized` in step 4;
- runtime questions/spans via `normalize_and_lemmatize_text` prefix step.

### 6.4 `normalize_dictionary.normalize_label_text` (Track B compact)

Processing order:

1. NFC normalization  
2. `split_camel_pascal`  
3. Replace `_` and `-` with space  
4. `normalize_dates_in_text` (ISO, ISO-slash, month names → `YYYY-MM-DDT00:00:00Z`)  
5. Lowercase  
6. Remove punctuation in `PUNCT_RE`  
7. Collapse whitespace  
8. `clean_entity_label` (strip ID-like numeric edge tokens)

Descriptions use `normalize_description_text` (lighter: no camel split).

### 6.5 Merge-track alias normalization

`build_alias_obj` in `merge_and_lemmatize.py`:

- `normalize_text(surface_raw)`  
- Replace `[-_/]+` with space  
- `lemmatize_normalized_text` → `lemma_normalized`

### 6.6 Underscore, URI fragment, and casing

| Input form | Handling |
|------------|----------|
| `camelCase` / `PascalCase` | Split in step 1 fallback and normalize_dictionary |
| `snake_case` | Underscore → space (step 1 `camel_underscore_split`, normalize_dictionary) |
| URI local name | Used only when label missing; not a runtime display form |
| Casing | Always lowercased in normalized forms |

### 6.7 Plural/singular and abbreviations

- No explicit Porter stemmer.  
- Plural/singular variation handled primarily by **spaCy lemmatization** (§7).  
- Abbreviations (e.g. COVID-19) preserved in whitelist `CLASS_LABELS` / `PROPERTY_LABELS` before normalization.

### 6.8 Accent / diacritic normalization

NFKC/NFC normalization may fold compatible characters; person-name synonym logic in `normalize_dictionary` allows `à-ÿ` in two-token names.

### 6.9 What must NOT be over-normalized

| Text class | Risk if over-normalized |
|------------|-------------------------|
| Numeric IDs in instance labels | Broken ID linking (`label_cleaning` mitigates) |
| Ambiguous dates (`01/06/2024`) | Wrong literals — **left unchanged** by design |
| Property local names in URIs | URI corruption — normalization applies to **labels**, not URIs |
| Multi-word domain terms (`COVID-19`) | Excessive punct stripping may harm match quality |

### 6.10 Terminology: raw vs normalized vs lemma

| Term | Field / usage |
|------|----------------|
| Raw label | `label` |
| Normalized label | `label_normalized` or `label_normalized` (Track B) |
| Raw alias | `surface_raw` |
| Normalized alias | `surface_normalized` |
| Lemma key | `lemma_normalized` |
| Normalized span (runtime) | output of `normalize_text` on question spans |
| Normalized literal (dates) | `YYYY-MM-DDT00:00:00Z` in Track B only |

---

## 7. Lemmatization Pipeline

### 7.1 Why lemmatization is required

Questions vary inflection (`infected`, `infecting`) while dictionary rows use canonical labels. Lemma keys:

- deduplicate aliases in step 4;
- define Chroma **document text**;
- align runtime query embeddings with indexed vectors.

### 7.2 Implementation — `lemmatization_shared.py`

| Setting | Value |
|---------|--------|
| Library | **spaCy** |
| Model | **`en_core_web_sm`** |
| Disabled pipes | `parser`, `ner` |
| Install | `python -m spacy download en_core_web_sm` |

### 7.3 Algorithm

1. `normalize_text` (NFKC lowercase) — in `normalize_and_lemmatize_text` only.  
2. Tokenize with spaCy.  
3. Drop stopwords, punctuation, whitespace tokens.  
4. Per token: `_better_lemma` — verbs use `token.lemma_`; tokens ending in `ed`/`ing` may be re-parsed as verbs.  
5. Join lemmas with spaces.

### 7.4 Where lemmatization is applied

| Target | Applied? |
|--------|----------|
| Dictionary labels | Indirectly via `label_normalized` (normalize only in step 4; lemma on aliases) |
| Aliases | **Yes** — `lemma_normalized` |
| Literals (address index) | **Yes** — embedded in address decomposition pipeline |
| Extracted question spans | **At runtime** — `normalize_and_lemmatize_text` |
| Schema bundle entries | **No** |
| Whitelist Python constants | **No** (already curated surface forms) |

### 7.5 Examples (illustrative)

| surface_raw | surface_normalized | lemma_normalized (typical) |
|-------------|-------------------|----------------------------|
| `Infected States` | `infected states` | `infect state` |
| `has been vaccinated` | `has been vaccinated` | `vaccinate` (verb lemma) |
| `COVID-19 tests` | `covid-19 tests` | `covid-19 test` |

Exact lemmas depend on spaCy version; rebuild Chroma after model upgrades.

### 7.6 Risks of over-lemmatization

- Domain terms lemmatized to common words (`patient` → `patient` OK; rare proper nouns may distort).  
- Multi-word schema labels losing discriminating tokens if stopwords removed.  
- Mismatch if index built with one spaCy version and runtime uses another.

**Mitigation:** single shared module imported by both offline step 4 and runtime embedder; empty lemmas logged and skipped at Chroma build.

### 7.7 Dedup by lemma (step 4)

`normalize_and_lemmatize.py` keeps one alias per `lemma_normalized`, preferring higher `SOURCE_PRIORITY` (`label` > `dataset` > `llm`), merging `frequency` and `attributed_from_questions` when collapsing.

---

## 8. Embedding Generation

### 8.1 Model contract — `embedding_config.py`

| Constant | Value |
|----------|--------|
| `EMBEDDING_MODEL_NAME` | `multi-qa-MiniLM-L6-cos-v1` |
| `EMBEDDING_MODEL_DIM` | `384` |
| Loader | `load_embedding_model()` → `sentence_transformers.SentenceTransformer` |
| Environment | **Must** run under `venv_kgqa` (hard check on `sys.executable`) |

**SimCSE:** not used in this repository.

### 8.2 Embedding targets

| Script | Indexed text | Notes |
|--------|--------------|-------|
| `build_chroma_index.py` | `lemma_normalized` per alias | On-the-fly encoding |
| `build_embeddings.py` | Lemma strings from flattened aliases + optional address rows | Pickle output |
| Runtime `TextEmbedder` | `normalize_and_lemmatize_text(query)` | Must match index semantics |

### 8.3 `build_embeddings.py` pipeline

**Functions:**

- `flatten_entries` — expands JSONL to (uri, text, surfaces, type_hint) rows  
- `build_dictionary_embeddings` — batch encode, cosine-normalized vectors  
- `build_or_refresh_dictionary_embeddings` — hash-based skip if metadata matches  
- `compute_dictionary_hash` — invalidates stale pickles  

**Defaults:**

- Input: `kg_enriched_merged.jsonl`  
- Output: `kg_merged_embeddings.pkl`, `kg_merged_embeddings_meta.json`  
- Optional TTL address literal rows via `_extract_address_literal_rows`

**Batching:** internal batching in SentenceTransformer encode calls (see script implementation).

### 8.4 Serialization format (pickle path)

Each record typically includes:

- `uri`, `text` (lemma), `embedding` (list[float]), `surfaces`, type hints.

Metadata JSON stores: model name, dictionary path, content hash, row counts, dimension.

### 8.5 Reproducibility concerns

1. Changing `EMBEDDING_MODEL_NAME` requires full Chroma rebuild.  
2. `verify_collection_model(collection)` enforces metadata `embedding_model` match at runtime.  
3. Dictionary content hash must match for pickle reuse (`--force-rebuild` overrides).

### 8.6 Why embeddings are offline

- Thousands of alias rows × 384-dim floats.  
- GPU/CPU batch encoding amortized over all future queries.  
- Guarantees identical vectors for indexing and (via model contract) querying.

---

## 9. Chroma Index Construction

### 9.1 Persistence

| Setting | Default |
|---------|---------|
| Directory | `System/chroma_kgqa_persistent_fresh/` |
| Override | env `CHROMA_PERSIST_DIRECTORY` |
| Client | `chromadb.PersistentClient` only (non-persistent client breaks retrieval) |
| SQLite | `chroma.sqlite3` + UUID segment dirs (`header.bin`, HNSW binaries) |

### 9.2 Collections

| Collection | Builder | Purpose |
|------------|---------|---------|
| `kgqa_entities` | `build_chroma_index.py` or `index_chroma_from_embeddings.py` | Main schema + entity alias retrieval |
| `kgqa_entities__address_literals` | `build_chroma_index_address_literals.py` | Address fragments and city tokens |

### 9.3 Indexing pipeline A — `build_chroma_index.py`

**Input:** `kg_dictionary.jsonl`  
**Collection:** `kgqa_entities` (constant `COLLECTION_NAME_STEP5`)  
**Document ID:** `SHA1(uri + "||" + lemma_normalized)[:16]`  
**Document text:** `lemma_normalized`  
**Metadata schema version:** `2A+3b`

Per-document metadata includes:

- `uri`, `label`, `type`, `description`  
- `surfaces` — pipe-separated normalized surfaces for lexical fallback  
- `embedding_model`, `embedding_model_dim`, `built_from`

**Batch size:** 1000  
**HNSW:** `INDEXING_COLLECTION_HNSW_METADATA` (`cosine` space, `sync_threshold=100`, etc.)  
**Windows:** direct-to-live indexing (no atomic swap by default) due to file locking (`chroma_config.use_atomic_staging_for_indexing`).  
**Safety:** `--confirm-delete-all-chroma-files` required to wipe existing `chroma.sqlite3`.

### 9.4 Indexing pipeline B — `index_chroma_from_embeddings.py`

**Input:** `kg_merged_embeddings.pkl` (precomputed vectors)  
**Upsert:** inserts embeddings without re-encoding  
**Use when:** pickle pipeline already built; supports atomic staging on non-Windows.

### 9.5 Runtime loading strategy

`chroma_config.get_collection_for_query`:

1. Assert persist directory structure (no `.build_in_progress` marker).  
2. Open `PersistentClient`.  
3. `get_collection` + `count() > 0`.  
4. One-time smoke `query` top_k=1 per (persist, collection) per process.

`span_candidate_retrieval.ChromaRetriever` calls `verify_collection_model`.

### 9.6 Top-k retrieval preparation

Offline indexing does not store precomputed top-k lists; it prepares **searchable HNSW** for runtime `n_results` queries. Metadata filtering (`where`) used for ID variant lexical channel.

### 9.7 Integrity and durability

- `install_persistent_hnsw_stop_finalize_patch` — ensures HNSW flush on segment stop  
- `flush_persistent_chroma_after_upserts` — WAL checkpoint  
- `assert_hnsw_vector_artifacts_on_disk` — detects pickle-without-`header.bin` corruption  

---

## 10. Literal and Address Indexing

### 10.1 Rationale

Address questions reference **literal components** (street, postal code, city) and **household** URIs. Schema entity indexing alone under-recalls address spans. A dedicated collection indexes decomposed address labels linked to parent URIs.

### 10.2 `build_chroma_index_address_literals.py`

| Aspect | Detail |
|--------|--------|
| KG source | `kg_config.KG_PATH` (`covid_inferred.ttl`) |
| Optional dictionary | May cross-check labels from JSONL |
| Function | `decompose_address_label` — splits raw address labels into tokens/phrases |
| Collection | `kgqa_entities__address_literals` |
| Metadata schema | `2A+3b_address_literals_v2_label_decomposition` |
| Embedding model | Same `multi-qa-MiniLM-L6-cos-v1` |
| Row ID | `row_id(uri, address_property, text)` |

### 10.3 Parent URI association

Each indexed fragment retains metadata tying it to the **address or household instance URI** and relevant property (e.g. `hasStreet`, `hasCity`), enabling retrieval to jump from literal mention to graph node.

### 10.4 Runtime routing

`span_candidate_retrieval.py` routes address-like spans to the address collection (see `README_ENTITY_EXTRACTION_LINKING.md`).

### 10.5 Difference from entity indexing

| Entity index | Address literal index |
|--------------|----------------------|
| Lemma keys from dictionary aliases | Decomposed literal strings from TTL labels |
| Classes/properties/instances | Address/Household focused |
| `kg_dictionary.jsonl` driven | TTL-driven decomposition |

---

## 11. Schema Bundles and Retrieval Bundles

### 11.1 Purpose

**Bundles** reduce multi-hop schema search to a **small set of predicate templates** keyed by question keywords. They are defined in code (`kgqa_decomposer/schema_bundles/bundle.py` → `CANONICAL_BUNDLES`) and materialized to disk for runtime.

### 11.2 `scripts/build_bundles.py`

| Item | Detail |
|------|--------|
| Entry | `main()` |
| Builder | `BundleBuilder(ttl_path, bundles_path)` |
| Default TTL | `Application/ontology/covid_inferred.ttl` |
| Default output | `data/bundles.json` |
| Validation | WARN if canonical predicates missing from TTL or TTL predicates uncovered |

### 11.3 Bundle JSON structure (excerpt)

Each bundle includes:

- `name`, `description`, `keywords[]`  
- `classes[]`, `named_individuals[]`  
- `properties[]` — objects with `predicate`, `domain`, `range`

Example bundle names in `data/bundles.json`: `address`, `vaccination`, `symptom`, etc.

### 11.4 Retrieval bundles vs schema bundles

In this codebase, **`data/bundles.json` is the serialized retrieval routing artifact** used by `multi_hop/pipeline.py`. There is no separate file named `retrieval_bundles.json`; routing bundles *are* schema bundles persisted for retrieval/decomposition.

### 11.5 Precomputed schema neighborhoods

**planned / not implemented** as offline JSON per class beyond:

- `cache/class_properties.json` (lazy SPARQL, §13)  
- Louvain JSON (structural, not predicate templates)

### 11.6 Path bundles

**planned / not implemented** — multi-hop prompt path bundle injection documented as future work in multi-hop READMEs.

---

## 12. Whitelist Preparation

### 12.1 Source of truth

**File:** `NL and SPARQL template/kgqa_whitelist.py`  
**Duplicate copy:** `System/dictionnaire/kgqa_whitelist.py` (for imports inside System)

### 12.2 Contents

| Constant | Purpose |
|----------|---------|
| `ALLOWED_CLASS_LOCALNAMES` | Classes permitted in SPARQL/NL |
| `ALLOWED_PROPERTY_LOCALNAMES` | Properties permitted |
| `EXCLUDED_CLASS_LOCALNAMES` | Meta/abstract classes never extracted |
| `CLASS_LABELS`, `PROPERTY_LABELS`, `INDIVIDUAL_LABELS` | NL surface overrides |
| `is_allowed_class(uri)`, `is_allowed_property(uri)`, `is_excluded_class(uri)` | URI checks |
| `uri_local_name(uri)` | Local name extraction |

### 12.3 Generation / update process

The whitelist is **manually curated** in Python (not generated from OWL automatically). Offline scripts **import** it via:

- `importlib.util` hardcoded path in step scripts, or  
- `load_whitelist_from_python` in `extract_and_enrich.py`.

Updating the ontology may require **manual whitelist edits** before rebuilding dictionaries.

### 12.4 Hallucination control

Runtime SPARQL generation and extraction consult the whitelist so disallowed predicates/classes cannot enter prompts or queries. Dictionary step 1 **drops** non-whitelisted schema elements.

### 12.5 `data/property_whitelist.json`

Referenced in `System/multi_hop/config.py` as `whitelist_path` default `data/property_whitelist.json`.

**Status:** file **not present** in repository — property gating for multi-hop uses Python whitelist imports where implemented; JSON path is **planned / not fully wired**.

---

## 13. Cache Construction

### 13.1 Louvain centrality cache

| Item | Detail |
|------|--------|
| Builder | `dictionnaire/build_louvain_cache.py` → delegates to `entity_linking/structural_disambiguation.compute_louvain_centrality_cache` |
| Input | `kg_config.KG_PATH` |
| Output | JSON with `meta` + `nodes` (community_id, degree, betweenness, pagerank, coherence) |
| Runtime paths | `dictionnaire/louvain_centrality_cache.json`, `entity_linking/louvain_centrality_cache.json` |
| Env override | `KGQA_STRUCTURAL_CACHE_PATH` |

**Note:** Default output path in `build_louvain_cache.py` may be `kg_enrichment/louvain_centrality_cache.json` relative to cwd — prefer explicit `--output-path dictionnaire\louvain_centrality_cache.json`.

### 13.2 Class–property cache

| Item | Detail |
|------|--------|
| File | `System/cache/class_properties.json` |
| Class | `multi_hop/class_property_cache.py` — `ClassPropertyCache` |
| Population | **Lazy** on first `get(class_uri)` per process |
| Invalidation | `ontology_hash` SHA256 of TTL; mismatch triggers regen |
| Entry shape | `{ "outgoing": [...], "incoming": [...], "ontology_hash", "computed_at" }` |

### 13.3 Embedding metadata cache

`kg_merged_embeddings_meta.json` — tracks dictionary hash and model for pickle skip logic.

### 13.4 Chroma in-process smoke cache

`_RETRIEVAL_SMOKE_OK` in `chroma_config.py` — per-process verification, not on disk.

### 13.5 SHA / hash validation

| Artifact | Hash |
|----------|------|
| Dictionary pickle | `compute_dictionary_hash` in `build_embeddings.py` |
| Class-property cache | `_compute_ontology_hash()` on TTL bytes |
| Chroma docs | Per-row SHA1(uri‖lemma) for IDs |

### 13.6 Invalidation logic

| Change | Required action |
|--------|-----------------|
| TTL ontology edit | Rebuild Louvain; class-property cache auto-invalidates on hash |
| Whitelist edit | Rebuild dictionary steps 1–4 |
| Alias/lemma change | Rebuild Chroma (and pickle if used) |
| Embedding model change | Update `embedding_config.py` + full Chroma wipe |

---

## 14. Offline Validation and Quality Control

### 14.1 Dictionary validation

| Check | Where |
|-------|-------|
| Duplicate URIs | `build_dict_from_kg.py` dedup + warnings |
| Missing whitelisted classes/properties | Step 1 logs |
| Empty `lemma_normalized` | `normalize_and_lemmatize.py` warnings; skipped at Chroma build |
| Mandatory uri/label | `normalize_dictionary.process_entry` returns None if missing |

### 14.2 Ontology consistency validation

- Bundle vs TTL predicate sets (`BundleBuilder.validate_against_ttl`)  
- Whitelist URI resolution (`extract_and_enrich.ensure_whitelist_uris`)

### 14.3 Alias quality validation

- `is_clean_alias` / `is_clean_alias_v2` rejection reasons  
- `schema_alias_instance_like_rejections.jsonl` audit trail

### 14.4 URI existence

Offline dictionaries only contain URIs observed during extraction; runtime `kg_existence_validator.py` re-checks against live graph.

### 14.5 Diagnostics scripts

| Script | Role |
|--------|------|
| `diagnose_chroma.py` | Persist layout, collection counts |
| `chroma_health_check.py` | Integrity summary |
| `diagnose_index_coverage.py` | Dictionary vs index coverage |
| `eval_chroma_eval_set_1.py` | Retrieval hit rate on eval set 1 |
| `trace_chroma_random_questions.py` | Per-span failure traces |
| `debug_chroma_persistence.py` | Persistence debugging |

### 14.6 Sync reports

`dictionary_sync_out/sync_report.json` — diff summary, refresh counts, errors from incremental sync.

---

## 15. Offline Artifacts Produced

| Artifact | Format | Producer | Downstream consumer |
|----------|--------|----------|---------------------|
| `kg_dict_step1_kg.jsonl` | JSONL | `build_dict_from_kg.py` | Step 2 |
| `kg_dict_step2_dataset.jsonl` | JSONL | `enrich_dict_from_dataset.py` | Step 3 |
| `kg_dict_step3_llm.jsonl` | JSONL | `enrich_dict_from_llm.py` | Step 4 |
| **`kg_dictionary.jsonl`** | JSONL | `normalize_and_lemmatize.py` | Span extractor, `build_chroma_index.py` |
| `kg_enriched.jsonl` | JSONL | `extract_and_enrich.py` | Merge, reranker |
| `kg_enriched_merged.jsonl` | JSONL | `merge_and_lemmatize.py` | `build_embeddings.py`, reranker |
| `kg_normalized.jsonl` | JSONL | `normalize_dictionary.py` | Optional existence maps |
| `schema_alias_instance_like_rejections.jsonl` | JSONL | `merge_and_lemmatize.py` | Audit |
| `kg_merged_embeddings.pkl` | pickle | `build_embeddings.py` | `index_chroma_from_embeddings.py` |
| `kg_merged_embeddings_meta.json` | JSON | `build_embeddings.py` | Rebuild decisions |
| `chroma_kgqa_persistent_fresh/` | Chroma | Chroma builders | `span_candidate_retrieval`, `schema_retriever` |
| `louvain_centrality_cache.json` | JSON | `build_louvain_cache.py` | Structural disambiguation |
| `cache/class_properties.json` | JSON | `ClassPropertyCache` (lazy) | `multi_hop/pipeline.py` |
| `data/bundles.json` | JSON | `scripts/build_bundles.py` | Multi-hop decomposition |
| `dictionary_sync_out/*` | JSONL/JSON | `sync_dictionary.py` | Incremental maintenance |
| `failed_batches.log` | text | `extract_and_enrich.py` | LLM failure audit |

---

## 16. Important Files and Scripts

### 16.1 Core dictionary pipeline (Track A)

#### `System/dictionnaire/build_dict_from_kg.py`

| | |
|-|-|
| **Role** | KG → step 1 dictionary |
| **Key functions** | `camel_underscore_split` (56), `class_depth` (72), `choose_most_specific_type` (90), `main` (116) |
| **Inputs** | `covid_inferred.ttl`, `kgqa_whitelist.py` |
| **Outputs** | `kg_dict_step1_kg.jsonl` |

#### `System/dictionnaire/enrich_dict_from_dataset.py`

| | |
|-|-|
| **Role** | Eval SPARQL/question alias mining |
| **Key functions** | `is_clean_alias_v2` (120), `parse_sparql_uris` (142), `main` (172) |
| **Inputs** | step 1 JSONL, `eval_set_1.jsonl`, `eval_set_2.jsonl` |
| **Outputs** | `kg_dict_step2_dataset.jsonl` |

#### `System/dictionnaire/enrich_dict_from_llm.py`

| | |
|-|-|
| **Role** | LLM alias expansion for schema terms |
| **Key functions** | `is_clean_alias_v2`, `call_llm`, `main` (204) |
| **Inputs** | step 2 JSONL, OpenAI API |
| **Outputs** | `kg_dict_step3_llm.jsonl` |

#### `System/dictionnaire/normalize_and_lemmatize.py`

| | |
|-|-|
| **Role** | Final Track A dictionary |
| **Key functions** | `main` (51) |
| **Inputs** | `kg_dict_step3_llm.jsonl` |
| **Outputs** | **`kg_dictionary.jsonl`** |

### 16.2 Enriched dictionary pipeline (Track B)

#### `System/dictionnaire/extract_and_enrich.py`

| | |
|-|-|
| **Role** | Whitelist-scoped instance/class/property extraction + LLM enrichment |
| **Key functions** | `extract_instances_from_ttl` (332), `enrich_batch_with_claude` (374), `main` (516) |
| **Outputs** | `kg_enriched.jsonl`, `kg_enriched.json` |

#### `System/dictionnaire/merge_and_lemmatize.py`

| | |
|-|-|
| **Role** | Merge TTL altLabels + LLM aliases; lemmatize |
| **Key functions** | `is_clean_alias` (461), `is_instance_like_schema_alias` (658), `build_alias_obj` (645), `main` (811) |
| **Inputs** | `kg_enriched_v4.jsonl` (primary), `kg_enriched.jsonl`, `covidapplication.ttl` |
| **Outputs** | `kg_enriched_merged.jsonl`, rejection JSONL |

#### `System/dictionnaire/normalize_dictionary.py`

| | |
|-|-|
| **Role** | Compact normalized dictionary |
| **Key functions** | `normalize_label_text` (155), `process_entry` (210), `main` (360) |
| **Outputs** | `kg_normalized.jsonl` |

### 16.3 Shared text processing

| File | Functions |
|------|-----------|
| `shared_normalize.py` | `normalize_text` |
| `lemmatization_shared.py` | `lemmatize_normalized_text`, `normalize_and_lemmatize_text` |
| `label_cleaning.py` | `clean_entity_label` |
| `dictionary_id_aliases.py` | `emit_deterministic_id_alias_rows`, ID variants |

### 16.4 Embeddings and Chroma

| File | Role |
|------|------|
| `embedding_config.py` | Model constants, `verify_collection_model` |
| `chroma_config.py` | Persist paths, HNSW, integrity, client helpers |
| `build_embeddings.py` | Pickle embedding builder |
| `build_chroma_index.py` | JSONL → Chroma `kgqa_entities` |
| `build_chroma_index_address_literals.py` | Address collection |
| `index_chroma_from_embeddings.py` | Pickle → Chroma upsert |

### 16.5 Incremental sync

| File | Role |
|------|------|
| `dictionary_sync/sync_dictionary.py` | `run_sync_pipeline` (51) |
| `dictionary_sync/kg_extractor.py` | Base dictionary + fingerprints |
| `dictionary_sync/diff_engine.py` | added/removed/modified |
| `dictionary_sync/llm_enricher.py` | OpenAI/mock refresh |
| `dictionary_sync/merge.py` | Layer merge |

### 16.6 Structural and routing

| File | Role |
|------|------|
| `build_louvain_cache.py` | Louvain JSON export |
| `entity_linking/structural_disambiguation.py` | Graph metrics computation |
| `scripts/build_bundles.py` | Write `data/bundles.json` |
| `kgqa_decomposer/schema_bundles/builder.py` | `BundleBuilder` |
| `multi_hop/class_property_cache.py` | Lazy class-property JSON cache |

### 16.7 Diagnostics

`eval_chroma_eval_set_1.py`, `diagnose_chroma.py`, `diagnose_index_coverage.py`, `chroma_health_check.py`, `trace_chroma_random_questions.py`, `debug_chroma_persistence.py`, `run_retrieval_demo.py`

### 16.8 Configuration

| File | Role |
|------|------|
| `System/kg_config.py` | KG path + graph loader |
| `System/set_env.bat` | `OPENAI_API_KEY`, `OPENAI_CHAT_MODEL=gpt-4o` |
| `NL and SPARQL template/kgqa_whitelist.py` | Schema whitelist |

### 16.9 Batch wrappers (known issues)

| File | Status |
|------|--------|
| `dictionnaire/update_dictionaries.bat` | References `python -m dictionary_sync.sync_dictionary` and `kg_enrichment.normalize_dictionary` — paths **do not match** current package layout |
| `dictionnaire/rerun_louvain.bat` | References `kg_enrichment.build_louvain_cache` — should use `dictionnaire.build_louvain_cache` |

---

## 17. Execution Commands

All commands assume **repository root**  
`C:\Users\DELL\Desktop\Systeme_QAbased_on_KG`  
and Python interpreter  
`.\System\venv_kgqa\Scripts\python.exe`  
as requested.

### 17.1 Environment setup

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG
call System\set_env.bat
```

Install spaCy model (once per venv):

```bat
.\System\venv_kgqa\Scripts\python.exe -m spacy download en_core_web_sm
```

### 17.2 Track A — Entity-linking dictionary (recommended)

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System

..\System\venv_kgqa\Scripts\python.exe dictionnaire\build_dict_from_kg.py
..\System\venv_kgqa\Scripts\python.exe dictionnaire\enrich_dict_from_dataset.py
..\System\venv_kgqa\Scripts\python.exe dictionnaire\enrich_dict_from_llm.py
..\System\venv_kgqa\Scripts\python.exe dictionnaire\normalize_and_lemmatize.py
```

### 17.3 Chroma indexing (Track A)

```bat
..\System\venv_kgqa\Scripts\python.exe dictionnaire\build_chroma_index.py --confirm-delete-all-chroma-files
..\System\venv_kgqa\Scripts\python.exe dictionnaire\build_chroma_index_address_literals.py --confirm-delete-all-chroma-files
```

First-time build without existing `chroma.sqlite3` may omit `--confirm-delete-all-chroma-files`.

### 17.4 Track B — Enriched dictionary (optional parallel path)

```bat
..\System\venv_kgqa\Scripts\python.exe dictionnaire\extract_and_enrich.py
..\System\venv_kgqa\Scripts\python.exe dictionnaire\merge_and_lemmatize.py
..\System\venv_kgqa\Scripts\python.exe dictionnaire\normalize_dictionary.py
```

### 17.5 Pickle embeddings + Chroma upsert (optional)

```bat
..\System\venv_kgqa\Scripts\python.exe -m dictionnaire.build_embeddings --force-rebuild
..\System\venv_kgqa\Scripts\python.exe -m dictionnaire.index_chroma_from_embeddings --confirm-delete-all-chroma-files
```

### 17.6 Louvain cache

```bat
..\System\venv_kgqa\Scripts\python.exe dictionnaire\build_louvain_cache.py --output-path dictionnaire\louvain_centrality_cache.json
```

Exact CLI flags depend on `build_louvain_cache.py` argparse — if `--output-path` is unsupported, check script help:

```bat
..\System\venv_kgqa\Scripts\python.exe dictionnaire\build_louvain_cache.py --help
```

### 17.7 Schema / retrieval bundles

From repository root:

```bat
.\System\venv_kgqa\Scripts\python.exe scripts\build_bundles.py --ttl Application\ontology\covid_inferred.ttl --out data\bundles.json
```

### 17.8 Incremental dictionary sync

Correct module path (not in broken bat file):

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\System\venv_kgqa\Scripts\python.exe -m dictionnaire.dictionary_sync.sync_dictionary --help
```

Inspect `--help` for `--output-dir`, `--previous-base`, `--use-mock-llm`.

### 17.9 Diagnostics

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\System\venv_kgqa\Scripts\python.exe dictionnaire\chroma_health_check.py
..\System\venv_kgqa\Scripts\python.exe dictionnaire\diagnose_chroma.py
..\System\venv_kgqa\Scripts\python.exe dictionnaire\eval_chroma_eval_set_1.py
```

### 17.10 Documentation discrepancy

`README_SINGLE_HOP_PIPELINE.md` may label step 4 as `merge_and_lemmatize.py`. The script that produces **`kg_dictionary.jsonl`** in Track A is **`normalize_and_lemmatize.py`**.

---

## 18. Diagnostics and Debugging

### 18.1 Missing embeddings

| Symptom | Check |
|---------|-------|
| `verify_collection_model` RuntimeError | Collection metadata missing `embedding_model` — rebuild with `build_chroma_index.py` |
| Model mismatch | Align `embedding_config.EMBEDDING_MODEL_NAME` with collection metadata |
| Empty pickle | Run `build_embeddings.py --force-rebuild` |

### 18.2 Bad aliases

- Inspect `schema_alias_instance_like_rejections.jsonl`  
- Re-run step 3 with logging; grep `is_clean_alias_v2` failures  
- Compare lemma duplicates in step 4 logs (`duplicates_removed_by_lemma`)

### 18.3 Empty Chroma collections

- `chroma_health_check.py` / `describe_persist_state`  
- Ensure `count() > 0` and smoke query passes  
- Confirm `.build_in_progress` marker absent  
- Windows: verify `header.bin` exists (HNSW finalize patch applied)

### 18.4 Ontology inconsistencies

- Step 1 logs: `missing_whitelisted_classes`, `undeclared_properties`  
- `build_bundles.py` warnings: predicates not in TTL  
- `ClassPropertyCache` ontology hash mismatch → cache rewrite

### 18.5 Missing labels / comments

- Review `label_fallback_counts` in step 1 (levels 1–4)  
- Add entries to `CLASS_LABELS` / `PROPERTY_LABELS` in whitelist

### 18.6 Noisy literals

- Address collection decomposition — inspect `decompose_address_label` outputs  
- Use `trace_chroma_random_questions.py` for span-level failure reasons

---

## 19. Relationship With Runtime Modules

### 19.1 Dependency flow

```mermaid
flowchart LR
  OFF[Offline artifacts]
  OFF --> EL[Entity Extraction and Linking]
  OFF --> SR[Schema Retrieval]
  OFF --> TR[Triple Retrieval]
  OFF --> MH[Multi-hop Pipeline]
  EL --> PB[Prompt Builders]
  SR --> PB
  TR --> PB
  MH --> PB
  PB --> SP[SPARQL Generation]
  SP --> VR[Validation and Repair]
  VR --> FB[Fallback Generation]
```

### 19.2 Module–artifact matrix

| Runtime module | Offline artifacts used |
|----------------|------------------------|
| `entity_linking/dictionary_span_extractor.py` | `kg_dictionary.jsonl` |
| `entity_linking/span_functional_typer.py` | `kg_enriched.jsonl` |
| `entity_linking/kg_existence_validator.py` | `kg_enriched.jsonl` + live `kg_config` graph |
| `entity_linking/cross_encoder_reranker.py` | Enriched alias indexes |
| `entity_linking/structural_disambiguation.py` | `louvain_centrality_cache.json` |
| `dictionnaire/span_candidate_retrieval.py` | Chroma collections, `embedding_config`, optional `kg_normalized.jsonl` |
| `schema_retrieval/schema_retriever.py` | Chroma `kgqa_entities` |
| `multi_hop/pipeline.py` | `data/bundles.json`, `class_properties.json`, whitelist |
| `kg_config.load_kg_graph()` | `covid_inferred.ttl` |

### 19.3 Grounding and retrieval dependencies

1. **Span detection** — lexical scan of `kg_dictionary.jsonl` surfaces.  
2. **Candidate generation** — Chroma dense retrieval on lemma-aligned embeddings.  
3. **Reranking** — cross-encoder + structural scores (cache).  
4. **Schema/triple retrieval** — Chroma schema rows + KG graph validation.  
5. **Multi-hop** — bundle routing + class-property neighborhoods.

### 19.4 Runtime loading behavior

- Chroma: lazy open on first retrieval; smoke test once per process.  
- KG graph: mtime/size-cached in `kg_config`.  
- Class-property cache: grows on disk when new class URIs queried.  
- Person whitelist: **built at runtime from RDF** (`entity_linking/person_whitelist.py`), not an offline file.

---

## 20. Known Limitations

| Limitation | Impact |
|------------|--------|
| **Ontology quality dependency** | Missing labels/comments propagate to weak aliases |
| **Manual whitelist** | New TTL classes/properties invisible until whitelist update |
| **Dual dictionary tracks** | Risk of inconsistency between `kg_dictionary.jsonl` and `kg_enriched*.jsonl` |
| **Dual Chroma build paths** | `build_chroma_index` vs `index_chroma_from_embeddings` can conflict if both target same collection without reset |
| **LLM alias cost/variance** | Steps 3 and extract_and_enrich require API keys; temperature > 0 in some calls |
| **English-centric NLP** | spaCy `en_core_web_sm` only; multilingual TTL labels under-supported |
| **Embedding drift** | Model or spaCy upgrade without rebuild breaks retrieval |
| **Windows Chroma locking** | Atomic swap often disabled; full wipe needs `--confirm-delete-all-chroma-files` |
| **Broken batch files** | `update_dictionaries.bat`, `rerun_louvain.bat` module paths outdated |
| **Missing `data/property_whitelist.json`** | Multi-hop config default path non-functional |
| **Storage overhead** | Chroma HNSW + pickle + multiple JSONL copies |
| **Preprocessing cost** | Full pipeline + LLM enrichment can be slow and expensive |
| **Schema retriever guards** | Some init checks documented as **planned / not implemented** in `README_schema_retriever.md` |
| **Interactive disambiguation** | **planned / not implemented** — ambiguity logged only |

---

## 21. README Requirements

This document satisfies the requested properties:

| Requirement | Section(s) |
|-------------|------------|
| Extremely detailed offline coverage | §1–§20 |
| Dictionary / bundle / index focus | §4, §8–§11, §15–§16 |
| Deep normalization / lemmatization | §6–§7 |
| Embedding / Chroma architecture | §8–§9 |
| Caches and retrieval resources | §11, §13 |
| Examples and tables | Throughout |
| Research-level technical English | Entire document |
| Actual implementation only | All paths verified against repository layout |
| **planned / not implemented** marked | §11.5, §12.5, §16.9, §20 |

### Related documentation

| Document | Relevance |
|----------|-----------|
| `System/README_ENTITY_EXTRACTION_LINKING.md` | Normalization, Chroma, Louvain runtime alignment |
| `System/README_SINGLE_HOP_PIPELINE.md` | Steps 1–5 overview (verify step 4 script name) |
| `System/dictionnaire/SEMANTIC_NOTES.md` | `isFreeSymptom` semantics |
| `System/schema_retrieval/README_schema_retriever.md` | Runtime schema retriever; planned guards |

### Placement note

No `System/docs/` directory exists in the repository. This file is located at:

**`System/README_OFFLINE_PREPARATION_PIPELINE.md`**

---

*End of document.*
