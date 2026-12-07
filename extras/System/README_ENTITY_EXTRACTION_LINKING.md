# Entity Extraction and Entity Linking

**Module documentation for the KGQA system**  
**Location:** `C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\README_ENTITY_EXTRACTION_LINKING.md`

This document describes only the **Entity Extraction + Entity Linking** stage that runs **before** schema retrieval, triple retrieval, prompt construction, and SPARQL generation. It is written for researchers and developers who need to understand normalization, candidate retrieval, reranking, validation, and anchor selection without reading the entire codebase first.

---

## Table of contents

1. [Purpose of the module](#1-purpose-of-the-module)  
2. [Input and output](#2-input-and-output)  
3. [Full pipeline overview](#3-full-pipeline-overview)  
4. [Normalization](#4-normalization)  
5. [Lemmatization](#5-lemmatization)  
6. [Entity and span extraction](#6-entity-and-span-extraction)  
7. [Span fusion and consolidation](#7-span-fusion-and-consolidation)  
8. [Chroma retrieval](#8-chroma-retrieval)  
9. [Cross-encoder reranking](#9-cross-encoder-reranking)  
10. [KG dictionary validation and typing](#10-kg-dictionary-validation-and-typing)  
11. [Anchor entity selection](#11-anchor-entity-selection)  
12. [Ambiguity handling](#12-ambiguity-handling)  
13. [Special cases](#13-special-cases)  
14. [Configuration and important files](#14-configuration-and-important-files)  
15. [Execution commands](#15-execution-commands)  
16. [Diagnostic outputs](#16-diagnostic-outputs)  
17. [Known limitations](#17-known-limitations)  
18. [Relationship with downstream modules](#18-relationship-with-downstream-modules)  
19. [Worked examples](#19-worked-examples)  
20. [Document conventions](#20-document-conventions)

---

## 1. Purpose of the module

### Role in KGQA

Knowledge Graph Question Answering (KGQA) must map a **natural language question** to **grounded ontology resources** (URIs for persons, classes, properties, and filter literals) before any SPARQL is generated. The Entity Extraction and Entity Linking module performs that grounding.

Without this module, a language model would guess URIs from text alone, which leads to:

- **Hallucinated predicates and classes** not present in the active KG.
- **Wrong entity types** (treating a property as a person anchor).
- **Fragile matching** on surface form variation (*"Mehdi Mouline"* vs *"mehdi mouline"* vs lemmatized forms).

This module reduces those risks by:

1. **Extracting** mention spans from the question (rules, dictionary surfaces, optional NER).
2. **Retrieving** dictionary/KG candidates with dense search (Chroma) plus lexical ID channels.
3. **Reranking** candidates with a cross-encoder trained for relevance.
4. **Validating** survivors against the active RDF graph and dictionary types.
5. **Selecting** one **anchor entity** (instance or class) and collecting **property hints** and **literal constraints** for downstream stages.

### Consumers

| Downstream module | What it uses from linking |
|-------------------|---------------------------|
| Schema retrieval | Anchor URI, resolved entities, property hints |
| Triple retrieval | Anchor URI(s) |
| Prompt construction | Anchor, other entities, literals (city filter) |
| Multi-hop pipelines | Per-sub-question re-linking; global `final_entities` |
| SPARQL generation | Grounded URIs in JSON context |

The orchestrator entry point is **`EntityLinkingPipelineOrchestrator.run()`** in `entity_linking/pipeline_orchestrator.py`.

There are **no** modules named `entity_extractor.py` or `entity_linker.py`; extraction lives under `entity_extraction/` (primarily `hybrid_extractor.py`), linking under `entity_linking/`.

---

## 2. Input and output

### Input

| Field | Description |
|-------|-------------|
| **Natural language question** | Raw user string, e.g. `"What is the birth date of Adam Alaoui?"` |
| **Optional `kg_graph`** | `rdflib.Graph` passed into the orchestrator constructor or `run()` for property-hint structural tie-break during reranking |

### Intermediate representations

| Artifact | Where produced | Meaning |
|----------|----------------|---------|
| `PreprocessResult` | `dictionnaire/question_span_prep.py` → `build_preprocess_result()` | Tokens, constraint spans, exclusion char ranges |
| `CandidateSpan` | Hybrid extraction / span prep | Char-aligned mention with `extraction_pattern` |
| `SpanCandidates` | `dictionnaire/span_candidate_retrieval.py` | Per-span Chroma candidates + trace |
| Rerank payload | `entity_linking/cross_encoder_reranker.py` | Per-span CE scores, margins, validation trace |
| Typed span record | `entity_linking/span_functional_typer.py` | `instance` / `class` / `property` / `literal` routing |

### Final output (`EntityLinkingPipelineOrchestrator.run()`)

The orchestrator returns a **single JSON-serializable dict** (not SPARQL). Principal keys:

| Key | Content |
|-----|---------|
| `question_original` | Raw question |
| `question_normalized` | `normalize_text(question)` |
| `question_cleaned` | Normalized text with constraint ranges removed |
| `constraints_and_literals` | `items[]` (dates, numbers, literal URIs) + `exclusion_ranges` |
| `raw_spans` / `merged_spans` | Mention surfaces from hybrid extraction |
| `functional_typing` | Per-span functional type and `direct_match` if alias hit |
| `candidate_generation` | Chroma candidates per span |
| `cross_encoder_reranking` | Per-span rerank summary |
| `kg_validation_and_typing` | Selected candidate per span with KG/dictionary status |
| `structural_disambiguation` | Whether Louvain/centrality tie-break ran |
| `final_entities` | Deduplicated linked entities with URIs and scores |
| `target_property_hints` | Properties promoted as hints (not anchors) |
| `anchor_entity` | Single chosen anchor + selection trace |
| `span_transforms` | Per-mention `raw_span`, `normalized_span`, `lemmatized_span` |
| `property_hints_from_typing` | Property URIs from functional-typer `direct_match` (pre-Chroma) |
| `filter_values` | Dictionary `filter_value` rows (`surface`, `uri`, `property`, `filter_role`) — excluded from anchor pool |
| `linking_diagnostics` | Compact bundle: spans, property hints, all linked URIs, anchor-eligible subset |
| `rejected_property_anchors` | Properties considered but rejected as anchors |
| `persistent_ambiguity` | Ambiguous spans with top alternative URIs |
| `status` | `success`, `partial_success`, or `failure` |
| `warnings` / `errors` | Non-fatal and fatal issues |

**Log-only (not in return dict):** `question_category` — `A_lookup`, `A_boolean`, or `B_count` from `_detect_question_category()` (COUNT pattern overlaps `anchor_selector.is_count_question()`).

### Selected anchor entity (shape)

When selection succeeds, `anchor_entity` includes:

- `uri`, `label`, `mention` (surface)
- `functional_type` (`instance` or `class`)
- `anchor_score` (from cross-encoder `final_score`)
- `reason` (e.g. `best_instance_by_final_score`, `count_question_force_class`)
- `selection_trace` (counts, rejected candidates)

**Properties are never selected as anchors**; they appear in `target_property_hints` or `rejected_property_anchors`.

---

## 3. Full pipeline overview

```mermaid
flowchart TB
  Q[Raw question] --> N[Normalize + tokenize]
  N --> C[Detect constraint spans]
  C --> CL[Question cleaned]
  CL --> EX[Hybrid span extraction]
  EX --> FT[Functional typing]
  FT --> CH{Route per span}
  CH -->|instance| CR[Chroma instance +\nlexical ID channel]
  CH -->|class| CR2[Chroma metadata type=class]
  CH -->|property| CR3[Chroma metadata type=property]
  CH -->|named_individual| CR4[Chroma type=named_individual]
  CH -->|filter_value| CR5[Chroma type=filter_value]
  CH -->|direct alias| DIR[direct_alias_lookup\nscore 1.0]
  CH -->|literal| LIT[Filter-only span]
  CH -->|rule:kg_dictionary non-instance| DF[Dictionary direct\nskip Chroma+CE]
  CR --> CE[Cross-encoder rerank]
  CR2 --> CE
  CR3 --> CE
  DIR --> CE
  DF --> KG[KG validation + typing]
  CE --> KG
  KG --> SD[Structural disambiguation]
  SD --> FE[final_entities]
  FE --> AN[AnchorSelector.select_anchor]
  AN --> OUT[Orchestrator result]
```

### Step-by-step (orchestrator order)

| Step | Function / module | Description |
|------|-------------------|-------------|
| 1–2 | `build_preprocess_result`, `_remove_ranges` | Normalize question; detect constraint spans; build `question_cleaned` |
| 3–6 | `extract_mentions_hybrid`, `extract_spans_for_chroma_retrieval` | Rule + optional ERNIE mentions; dictionary surfaces; literals |
| 6b | `SpanFunctionalTyper.type_spans` | Assign functional type; direct alias lookup from `kg_enriched.jsonl` |
| 7 | `retrieve_candidates_for_spans` (split by type) | Instance (+ lexical ID), class, property, `named_individual`, `filter_value`; dictionary-direct and direct-alias bypasses |
| 7b | `apply_person_whitelist_singleton_candidates` | When `kg_graph` provided, singleton person URI injection on non–dictionary-direct spans |
| 8–9 | `rerank_span_candidates` / `_dictionary_direct_rerank_output` | CE rerank except `dictionary_direct` and `literal`; KG validation + typing |
| 10 | `apply_structural_disambiguation_to_spans` | Optional graph-centrality tie-break |
| 11 | `collect_final_useful_entities` | Top validated candidate per span (or `emit_all_kg_validated_for_span` after property-hint tie-break) |
| 11b | Split `filter_values` vs `final_entities` | `filter_value` operational type → `filter_values`, not anchor candidates |
| 12 | `AnchorSelector.select_anchor` | One anchor + property hints on `anchor_entities` only |
| 13–14 | Ambiguity scan | `persistent_ambiguity` from `ambiguity_flag` on structural spans |

Logging stages (INFO): `[orchestrator]`, `[span_extraction]`, `[functional_typing]`, `[chroma_retrieval]`, `[cross_encoder]`, `[kg_validation]`, `[structural_disambiguation]`, `[final_selection]`, `[anchor_selection]`.

---

## 4. Normalization

Normalization is the **shared deterministic contract** between span extraction, dictionary lookup, and Chroma indexing. Implementations must stay aligned or retrieval scores become meaningless.

### Implementation

**File:** `dictionnaire/shared_normalize.py`  
**Function:** `normalize_text(text: str) -> str`

```15:20:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\dictionnaire\shared_normalize.py
def normalize_text(text: str) -> str:
    """NFKC Unicode normalize, lowercase, collapse internal whitespace, strip ends."""
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = normalized.lower().strip()
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized
```

### Why normalization is needed

- Dictionary aliases and Chroma documents are indexed in **normalized** form.
- Matching must be **case-insensitive** and **whitespace-stable**.
- Unicode compatibility decomposition (NFKC) aligns visually similar characters before comparison.

### What is normalized

| Target | Normalized? |
|--------|-------------|
| Full question (for matching keys) | Yes (`question_normalized`) |
| Span surfaces for lookup keys | Yes (`normalized_text` on spans) |
| Dictionary alias keys in functional typer | Yes |
| Chroma query embedding input | Via `normalize_and_lemmatize_text` (normalize then lemma) |

### Conventions applied

| Aspect | Behavior in code |
|--------|------------------|
| **Casing** | Lowercase after NFKC |
| **Whitespace** | Internal runs collapsed to single space; strip ends |
| **Punctuation** | Not stripped globally; remains inside tokens unless part of constraint detection |
| **Accents / diacritics** | Only what NFKC compatibility mapping provides; **no separate accent-stripping pass** |
| **Underscores in text** | Preserved as characters inside tokens (`TOKEN_RE` allows `\w` including `_`) |
| **URI fragments** | Not used in `normalize_text`; URIs are compared as full strings elsewhere |

### Question variants (critical distinction)

| Variant | Definition | Used for |
|---------|------------|----------|
| **Raw question** | User input unchanged | CamelCase class detection (`_extract_camelcase_mentions`), orchestrator storage |
| **Normalized question** | `normalize_text(question)` | Metadata, some CE context |
| **Cleaned question** | Normalized text **minus** constraint char ranges | Chroma query string, CE primary question context |
| **Normalized span** | `normalize_text(span.text)` | Dedup keys, dictionary lookup |
| **Normalized KG label/alias** | Same `normalize_text` on dictionary rows | Alias index in `SpanFunctionalTyper`, `kg_dictionary.jsonl` keys |

**Rule extraction on original casing:** The orchestrator calls `extract_mentions_hybrid(question, …)` with the **original** question so patterns like `SeniorPerson` (CamelCase) still fire in `hybrid_extractor._extract_camelcase_mentions`.

### Question cleaning vs semantic content

**Constraint detection** (`question_span_prep.detect_constraint_spans`) marks spans such as:

- ISO dates, slash dates, month-name dates  
- Isolated years (`2021`)  
- Comparator expressions (`after 2020`, `greater than 5`)  
- Bare numbers (when not part of an identifier mention)

Those ranges are stored in `exclusion_char_ranges` and **removed** from the string used as the Chroma **query** (`question_cleaned`). This separates **filter literals** from **entity mention** search.

**Intent / function words** are handled partly in span prep (`STOPWORDS`, `QUESTION_WORDS`, `FUNCTIONAL_BOUNDARY_TOKENS`) when generating n-gram candidate spans—not by deleting them from the full question globally.

### What should NOT be normalized aggressively

| Case | Reason |
|------|--------|
| **Original question for CamelCase** | `covid:InfectedState` style mentions need capital letters |
| **URIs** | Never lowercased or lemmatized for graph lookup |
| **Display surfaces in outputs** | `label` fields keep dictionary labels; only keys are normalized |
| **Over-stemming in indexing** | Dictionary build uses **lemmatized** Chroma documents but keeps `surfaces` metadata for traceability |

---

## 5. Lemmatization

### Why lemmatization is used

Natural language mentions vary (*"vaccinated"*, *"vaccination"*, *"vaccinate"*). Lemmatization maps inflected forms to a canonical lemma space so that:

- Chroma **query embeddings** align with **indexed lemma_normalized** documents.
- Dictionary alias rows merged by lemma (see `build_chroma_index.py`) stay consistent.

### Library and model

**File:** `dictionnaire/lemmatization_shared.py`

- **Library:** [spaCy](https://spacy.io/)  
- **Model:** `en_core_web_sm` with **parser and NER disabled** (tokenization + lemmatization only)  
- **Install:** `python -m spacy download en_core_web_sm`

```14:20:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\dictionnaire\lemmatization_shared.py
try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except OSError as exc:
    raise OSError(
        "spaCy model 'en_core_web_sm' is not installed. "
        "Install with: py -3.12 -m spacy download en_core_web_sm"
    ) from exc
```

### Where lemmatization is applied

| Location | Function | Input |
|----------|----------|-------|
| Chroma query embedding | `TextEmbedder.embed_text` | `normalize_and_lemmatize_text(text)` |
| Hybrid mentions | `extract_mentions_hybrid` | `lemmatized_text` on each mention dict |
| Span retrieval payload | `SpanCandidates.lemmatized_span` | From span pipeline |
| Dictionary build (offline) | `merge_and_lemmatize.py`, `build_chroma_index.py` | Alias `lemma_normalized` fields in `kg_dictionary.jsonl` |

### Dictionary labels and aliases

During **offline** dictionary merge (`merge_and_lemmatize.py`):

- Surfaces are **normalized** with `normalize_text`.
- Lemmas are computed with `lemmatize_normalized_text` (spaCy).
- LLM-generated aliases pass **quality filters**; question stopwords (`QSTOP` set) can reject noisy aliases.

Runtime linking reads **pre-lemmatized** `lemma_normalized` from `kg_dictionary.jsonl` when building the Chroma index; it does not re-lemmatize the entire dictionary at query time.

### Algorithm details (`lemmatize_normalized_text`)

1. Run spaCy on normalized text.  
2. Drop stop words, punctuation, and space tokens.  
3. Per token, use `_better_lemma`: verbs use `token.lemma_`; for tokens ending in `ed`/`ing`, a secondary pass may re-lemmatize as verb.

```38:47:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\dictionnaire\lemmatization_shared.py
def lemmatize_normalized_text(text: str) -> str:
    doc = nlp(text or "")
    lemmas: list[str] = []
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue
        lemma = _better_lemma(token).strip()
        if lemma:
            lemmas.append(lemma)
    return " ".join(lemmas)
```

`normalize_and_lemmatize_text` = `normalize_text` then `lemmatize_normalized_text`.

### Risks of over-lemmatization

| Risk | Mitigation in project |
|------|------------------------|
| Distinct ontology tokens collapsed | Direct **alias exact match** bypasses CE; class exact alias can skip CE |
| Named entities lemmatized oddly | Person names often matched via **dictionary surfaces** / whitelist before lemma channel |
| Cross-lingual text | Default spaCy English model; multilingual NER config exists but ERNIE path is off by default |

### Illustrative before/after

| Surface (normalized) | Lemmatized (approx.) |
|----------------------|----------------------|
| `how many persons live in casablanca` | `person live casablanca` (stopwords removed) |
| `vaccinated persons` | `vaccinate person` |
| `senior persons` | `senior person` |

*(Exact lemma strings depend on spaCy tokenization.)*

---

## 6. Entity and span extraction

Extraction is **hybrid**: rule-first, optional NER, dictionary surfaces, literals.

### Primary entry points

| Function | File |
|----------|------|
| `extract_mentions_hybrid()` | `entity_extraction/hybrid_extractor.py` |
| `extract_spans_for_chroma_retrieval()` | Same (adds dictionary + literals + `CandidateSpan` list) |
| `SpanExtractor.extract_with_trace()` | `entity_extraction/span_extractor.py` → wraps `KGSpanExtractor` |

### Rule-based extraction

1. **`KGSpanExtractor`** (`System/kg_span_extractor.py`, invoked from `entity_extraction/span_extractor.py`) — ontology/rule vocabulary from the KG domain; date surfaces via `english_date_match_to_iso`.  
2. **CamelCase class mentions** — `_extract_camelcase_mentions()` regex `([A-Z][a-z]+(?:[A-Z][a-z]+)+)`.  
3. **Does-pattern subjects** — `_extract_does_pattern_mentions()` for *"Does X have/exhibit …"*.  
4. **Dictionary surfaces** — `scan_dictionary_surfaces()` in `entity_linking/dictionary_span_extractor.py` on `dictionnaire/kg_dictionary.jsonl`.  
5. **Person regex fallback** — `scan_regex_person_surfaces()` only if dictionary found no anchor surfaces.

### ERNIE / NER path (implemented, **disabled by default**)

| Setting | Default |
|---------|---------|
| `ENABLE_ERNIE_EXTRACTION` | `false` (`entity_extraction/config.py`) |
| Model | `Davlan/bert-base-multilingual-cased-ner-hrl` |
| Class | `ErnieMentionExtractor` in `entity_extraction/ernie_extractor.py` |

When enabled, ERNIE spans are **trimmed** where they overlap rule-based spans (`_subtract_overlaps`). The orchestrator calls hybrid extraction with **`enable_ernie=False`**.

### Span preparation (upstream n-grams)

`dictionnaire/question_span_prep.py` can generate broad candidate spans and filter noise. The hybrid path primarily relies on `KGSpanExtractor` output; legacy n-gram filtering is noted as disabled in hybrid debug trace (*"legacy n-gram span filtering disabled"*).

### Overlapping spans

- ERNIE vs rule: rule wins; ERNIE is trimmed or dropped.  
- Hybrid dedup: by **normalized_text** key; longest surface form kept.  
- Orchestrator rule spans: deduped by normalized text, highest `score` kept.

### Intent words (not KG entities)

**In span retrieval** (`dictionnaire/span_candidate_retrieval.py`):

```69:77:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\dictionnaire\span_candidate_retrieval.py
SPARQL_INTENT_OPERATORS: dict[str, str] = {
    "earliest": "MIN",
    "latest": "MAX",
    "smallest": "MIN",
    "largest": "MAX",
    "maximum": "MAX",
    "count": "COUNT",
    "how many": "COUNT",
}
```

Spans matching these intent operators are treated as **query intent**, not sent to Chroma as entity mentions (see `_detect_sparql_operator` usage in the same file).

**In question prep:** `QUESTION_WORDS`, `GENERIC_NOISE_SINGLE_TOKENS`, and `FUNCTIONAL_BOUNDARY_TOKENS` reduce bogus n-grams.

**In anchor selection:** `is_count_question()` detects COUNT intent separately (`anchor_selector.py`).

---

## 7. Span fusion and consolidation

### Why duplicates appear

The same referent may be found by:

- Rule extractor and dictionary scan  
- Multiple overlapping n-grams  
- ERNIE + rule (after trimming)

### Merge strategy (`extract_mentions_hybrid`)

1. Merge rule + ERNIE into `combined_spans`.  
2. Dedupe by **`normalize_text(normalized_text)`** key.  
3. For each group, keep the span with the **longest** `text` (tie-breaker on span length).  
4. Provenance: `source` field `rule_based` or `ernie`; `extraction_pattern` tags (`rule:…`, `ernie:…`, `hybrid:…`).

### Orchestrator consolidation

- Orchestrator keeps **rule-based** spans only (`_is_rule_based_span`), then `_dedupe_rule_based_spans` by normalized key — **highest `score` wins** (not longest surface).  
- `merged_spans` = deduped rule mention dicts from `hybrid_payload.final_mentions` (`source == rule_based`).  
- `extract_spans_for_chroma_retrieval()` still runs dictionary surfaces, literals, and optional `kg_whitelist` person injection before rule filtering.

### Dictionary + hybrid merge (`extract_spans_for_chroma_retrieval`)

Order: **dictionary/regex person spans first**, then hybrid spans; dedupe by normalized key.

---

## 8. Chroma retrieval

**Module:** `dictionnaire/span_candidate_retrieval.py`  
**Classes:** `ChromaRetriever`, `TextEmbedder`, `retrieve_candidates_for_spans()`

### What is indexed

Built by `dictionnaire/build_chroma_index.py` from **`kg_dictionary.jsonl`**:

| Indexed document text | Metadata |
|----------------------|----------|
| `lemma_normalized` (embedding input) | `uri`, `label`, `type`, `surfaces` (pipe-separated normalized surfaces), `description` |

Collection name: **`kgqa_entities`**  
Schema metadata: `schema_version = "2A+3b"`, `embedding_model` from `embedding_config.py`

**Secondary collection:** `kgqa_entities__address_literals` via `build_chroma_index_address_literals.py` for address-heavy queries (routing in retriever when span looks like address).

### Embedding model

**File:** `dictionnaire/embedding_config.py`

- **Model:** `multi-qa-MiniLM-L6-cos-v1` (384 dimensions)  
- **Must match** index metadata (`verify_collection_model()` on retriever init)

### Query formation

1. Embed `normalize_and_lemmatize_text(span_or_query)`.  
2. Dense query against Chroma with optional **`where` filter** on `type` for class/property spans.  
3. **Lexical ID channel** (`use_lexical_id_channel=True` for instances): `$contains` on document text for numeric ID variants (`dictionary_id_aliases.id_display_variants`).

### Top-k

- Default **`top_k=5`** per span (`EntityLinkingPipelineOrchestrator.__init__`, overridable).

### Per-type retrieval routing (orchestrator)

| Functional type | Chroma | Notes |
|-----------------|--------|-------|
| `instance` | Default collection + **lexical ID channel** | `rule:kg_dictionary` with non-instance URI → **dictionary_direct** (skip Chroma+CE) |
| `class` | `metadata_type_filter="class"` | Classes without `direct_match` |
| `property` | `metadata_type_filter="property"` | |
| `named_individual` | `metadata_type_filter="named_individual"` | |
| `filter_value` | `metadata_type_filter="filter_value"` | Same span list as named_individual candidates in current code |
| `direct_match` (any) | Skipped | Synthetic candidate score 1.0, routing `direct_alias_lookup` |
| `literal` | Skipped | Empty candidates, `literal_constraint` |

Dictionary path constant: `entity_linking/dictionary_paths.py` → `KG_DICTIONARY_JSONL` → `dictionnaire/kg_dictionary.jsonl`.

### Scores

- Chroma returns distance; converted to similarity-style **`score`** on `RetrievedCandidate` (higher = better after transformation in retriever).  
- Poor scores: if all merged scores &lt; `_SCORE_ALL_POOR_THRESHOLD` (0.08), diagnostics note weak dense retrieval.

### No-result cases

- Empty span list → no retrieval.  
- Literal-only functional type → empty candidates, routing `literal_constraint`.  
- Direct alias match → Chroma skipped.  
- Dictionary fast path for `rule:kg_dictionary` non-instance types → synthetic candidate score 1.0.

### Homonym heuristics

Environment-tunable: `HOMONYM_SUFFIX_BOOST`, `HOMONYM_SUFFIX_PENALTY` applied during merge of dense + lexical hits.

---

## 9. Cross-encoder reranking

**File:** `entity_linking/cross_encoder_reranker.py`  
**Function:** `rerank_span_candidates()`

### Why bi-encoder alone is insufficient

Chroma embedding similarity can rank a **plausible but wrong** URI highly when labels are textually similar. The cross-encoder scores **(question context, candidate description)** jointly.

### Model and config

- Default model: **`cross-encoder/ms-marco-MiniLM-L-6-v2`** (`entity_linking/config.py`, env `KGQA_CROSS_ENCODER_MODEL_NAME`)  
- Combine mode default: **`cross_encoder_only`** (Chroma weight 0.0)  
- Batch size, max length, device configurable via env vars

### Input pair format

```170:173:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\entity_linking\cross_encoder_reranker.py
def _build_query_context(question: str, normalized_question: str | None, span_text: str) -> str:
    chosen_question = (normalized_question or "").strip() or question.strip()
    return f"Question: {chosen_question} | Span: {span_text.strip()}"
```

Candidate side:

```175:183:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\entity_linking\cross_encoder_reranker.py
def _build_candidate_context(candidate: CandidateForRerank) -> str:
    parts = [f"Candidate: {candidate.label or '<missing_label>'}"]
    if candidate.types:
        parts.append(f"Type: {', '.join(candidate.types)}")
    ...
```

### Scoring and margin

1. URI-deduplicate candidates (keep best Chroma score per URI).  
2. CE predict → `final_score` (CE-only by default).  
3. **Generic instance filter** may demote URI fragments like `Manifestation_*` unless mentioned in question.  
4. **Post-rerank decision** (`_post_rerank_span_decision`):  
   - Top-1 must exceed **type-specific CE threshold** from `entity_linking/config.py` (`CE_THRESHOLDS`: instance **-6.0**, class **-10.0**, property **-7.0**; direct class/property **-8.0**; ID-variant URI-local **-9.0**).  
   - Margin top1−top2 must be ≥ **`ambiguity_margin_threshold`** (default **0.04**).  
5. Status: `validated`, `ambiguous`, or `rejected`.  
6. **`dictionary_direct`** spans use `_dictionary_direct_rerank_output()` — CE skipped, KG validation still applied.

### Property-hint structural tie-break

When status is `ambiguous` and `rdflib_graph` + `validated_property_hint_uris` are provided, `resolve_ambiguous_anchor_with_property_hint()` may validate a candidate that **connects to hinted properties** in the KG.

### Strong vs weak match (interpretation)

| Signal | Interpretation |
|--------|----------------|
| High `final_score`, margin &gt; 0.04 | Strong unambiguous link |
| Margin &lt; 0.04 | `is_potentially_ambiguous`; structural disambiguation may run |
| Below CE threshold | Span rejected; no KG validation |
| `owl_class_exact_override` / `direct_alias_*` | Threshold bypass paths |

---

## 10. KG dictionary validation and typing

### KG existence validation

**File:** `entity_linking/kg_existence_validator.py`  
**Function:** `validate_candidates_against_active_kg()`

- Loads active graph from `kg_config.load_kg_graph()` / `KG_PATH`.  
- Checks `exists_in_kg`, connectivity (`is_connected`), degree vs `min_total_degree`.  
- Honors `strict_kg_existence_check`, `allow_isolated_candidates`.

### Entity typing

**File:** `entity_linking/entity_typer.py`  
**Function:** `type_retained_candidates()`

Priority:

1. Dictionary type metadata on candidate  
2. Else infer from RDF (`OWL.Class`, `RDF.Property`, instance with `rdf:type`)  
3. Else `UNKNOWN`

Maps to **`operational_type`**: `INSTANCE`, `CLASS`, `PROPERTY` and **`type_functional`**: `instance`, `class`, `property`.

### Functional typing (pre-retrieval)

**File:** `entity_linking/span_functional_typer.py`  
**Class:** `SpanFunctionalTyper`

Routes spans before Chroma:

| Type | Meaning |
|------|---------|
| `INSTANCE_CANDIDATE` | Default for IDs, person patterns |
| `CLASS_CANDIDATE` | Exact class alias from `kg_enriched.jsonl` |
| `PROPERTY_CANDIDATE` | Property alias or **negation patterns** (`no symptoms`, `without …`) |
| `NAMED_INDIVIDUAL_CANDIDATE` | OWL named individuals (cities as individuals, etc.) |
| `LITERAL_CONSTRAINT` | Pure dates/numbers/address attributes (`literal` value) |

`direct_match` on a typed span → Chroma bypass with score 1.0 (`direct_alias_lookup`). Dictionary rows typed `filter_value` map to operational type **`filter_value`** (not an anchor).

**OWL type correction:** `verify_chroma_candidate_type()` in `span_functional_typer.py` can override Chroma `instance` metadata when the URI is OWL `Class` or `Property`.

### Why validation matters before schema retrieval

Schema retriever uses anchor URI and entity types. Feeding hallucinated URIs causes irrelevant properties/classes in the prompt and failed SPARQL.

---

## 11. Anchor entity selection

**File:** `entity_linking/anchor_selector.py`  
**Class:** `AnchorSelector.select_anchor()`

### Definition

The **anchor** is the primary **graph node** (instance or class URI) from which single-hop triple retrieval or multi-hop path traversal starts.

### Priority rules (implemented)

`selection_mode`: **`strict_priority_final_score`** — ranking uses **`final_score` only** (no weighted anchor heuristic in current code).

| Order | Rule |
|-------|------|
| 1 | Reject candidates without URI or with type not in `{instance, class}` (`filter_value`, `property`, `named_individual` excluded) |
| 2 | Properties → `target_property_hints`, never anchor |
| 3 | **COUNT questions** (`is_count_question`): if any **class** eligible, force best class by `final_score` (`count_question_force_class`) |
| 4 | Else if any **instance**, pick highest `final_score` (`best_instance_by_final_score`) |
| 5 | Else if any **class**, pick highest class (`best_class_no_instance`) |
| 6 | Else no anchor |

`anchor_entity.selection_trace` records `winner_reason`, counts, and `rejected_candidates`. Optional env-tuned `AnchorSelectionConfig` exists but is **not** used in `select_anchor()` today.

Multi-hop pipeline has **additional** anchor logic in `multi_hop/pipeline.py` (`_select_anchor_for_subquestion`) for per-SQ propagation; it still consumes orchestrator outputs on the full question first.

### Support for single-hop vs multi-hop

| Pipeline | Anchor usage |
|----------|--------------|
| Single-hop | `anchor_entity` scopes schema + triples + SPARQL template |
| Multi-hop | Global linking informs SQ1; sub-questions may re-link; properties remain hints |

---

## 12. Ambiguity handling

### Persistent ambiguity

**Orchestrator output:** `persistent_ambiguity.detected`, `ambiguous_spans[]`, `user_choices[]` (top 3 candidates per ambiguous span).

Triggered when cross-encoder span output has `ambiguity_flag` after structural pass.

### Cross-encoder margin

If `margin_top1_top2 < ambiguity_margin_threshold` (0.04), post-rerank status is **`ambiguous`** unless property-hint tie-break resolves it.

### Structural disambiguation (Louvain / centrality)

**File:** `entity_linking/structural_disambiguation.py`  
**Cache:** `dictionnaire/louvain_centrality_cache.json` (default `structural_cache_path` in `load_cross_encoder_rerank_config()`; built by `dictionnaire/build_louvain_cache.py`). A copy may exist under `entity_linking/` for tests — runtime uses the `dictionnaire/` path from config.

When enabled (`KGQA_ENABLE_STRUCTURAL_DISAMBIGUATION=true`):

- Loads precomputed **degree, betweenness, PageRank, community coherence** per URI.  
- Combines with CE scores (`structural_alpha`, `structural_beta` weights).  
- Applied only when trigger conditions met (ambiguous / low gap — see module logic).

**Not** interactive by default: `user_choices` are exposed for logging or future UI; the pipeline does not block on user input.

### When user clarification would be needed

- Multiple person URIs with similar names and insufficient margin.  
- Class vs instance confusion for schema-level questions.  
- Currently the system **auto-selects** top-1 or structural winner; explicit user disambiguation is **not implemented** in the orchestrator loop.

---

## 13. Special cases

| Case | Handling |
|------|----------|
| **City literals** | `literal_extractor.LITERAL_SURFACE_MAP` + orchestrator `constraints_and_literals`; not Chroma anchors; prompt gets city filter downstream |
| **Household / family IDs** | Regex ID patterns in functional typer → instance candidate; lexical ID channel in Chroma |
| **Dates / years** | Constraint spans excluded from cleaned question; may be literal constraints |
| **Address literals** | Separate Chroma collection; address attribute patterns |
| **Properties as hints** | `NEGATION_PROPERTY_PATTERNS` → property typing; `target_property_hints` |
| **"No symptom" / boolean** | Negation → property candidate (`isFreeSymptom` semantics in `SEMANTIC_NOTES.md`) |
| **COUNT questions** | `count_question_force_class` on anchor; COUNT intent not a linked entity |
| **Dictionary direct** | Non-instance `rule:kg_dictionary` URI → `_dictionary_direct_span_candidates` (skip Chroma+CE) |
| **Filter values** | Dictionary type `filter_value` → `result["filter_values"]`, not anchor |
| **Named individuals** | Cities etc. as `named_individual` Chroma channel |
| **Person whitelist** | `apply_person_whitelist_singleton_candidates` when `kg_graph` passed to `run()` |
| **Property hints from typing** | `property_hints_from_typing` + CE `validated_property_hint_uris` for instance/class spans |

---

## 14. Configuration and important files

### Orchestration and linking core

| File | Role | Main symbols |
|------|------|--------------|
| `entity_linking/pipeline_orchestrator.py` | End-to-end orchestration | `EntityLinkingPipelineOrchestrator.run()`, `_dictionary_direct_rerank_output`, `_filter_value_payload` |
| `entity_linking/dictionary_paths.py` | Canonical dictionary path | `KG_DICTIONARY_JSONL` |
| `entity_linking/kg_dictionary_fields.py` | Dictionary row helpers | `label_normalized_from_row`, `iter_alias_surface_forms` |
| `entity_linking/cross_encoder_reranker.py` | CE rerank + post-validation | `rerank_span_candidates()`, `rerank_retrieval_result()` |
| `entity_linking/anchor_selector.py` | Anchor choice | `AnchorSelector`, `collect_final_useful_entities()` |
| `entity_linking/span_functional_typer.py` | Pre-retrieval typing | `SpanFunctionalTyper.type_spans()` |
| `entity_linking/kg_existence_validator.py` | RDF checks | `validate_candidates_against_active_kg()` |
| `entity_linking/entity_typer.py` | operational_type | `type_retained_candidates()` |
| `entity_linking/structural_disambiguation.py` | Graph tie-break | `apply_structural_disambiguation_to_spans()` |
| `entity_linking/property_hint_structural_disambiguation.py` | Property-aware CE tie-break | `resolve_ambiguous_anchor_with_property_hint()` |
| `entity_linking/config.py` | CE thresholds, structural weights | `load_cross_encoder_rerank_config()` |
| `entity_linking/dictionary_span_extractor.py` | `kg_dictionary.jsonl` surfaces | `scan_dictionary_surfaces()` |
| `entity_linking/person_whitelist.py` | Graph-derived person URIs | `get_person_whitelist()`, regex scan |

### Extraction

| File | Role | Main symbols |
|------|------|--------------|
| `entity_extraction/hybrid_extractor.py` | Hybrid mentions + Chroma spans | `extract_mentions_hybrid()`, `extract_spans_for_chroma_retrieval()` |
| `entity_extraction/span_extractor.py` | KG rule adapter | `SpanExtractor.extract_with_trace()` |
| `entity_extraction/literal_extractor.py` | City/sex/symptom/outcome literals | `extract_literal_entities()` |
| `entity_extraction/ernie_extractor.py` | Optional NER | `ErnieMentionExtractor.extract()` |
| `entity_extraction/config.py` | Feature flags | `ENABLE_ERNIE_EXTRACTION`, etc. |
| `entity_extraction/span_rules.py` | Rule pattern helpers | Used by span pipeline |
| `kg_span_extractor.py` (repo `System/`) | Primary rule engine | `KGSpanExtractor` |

### Normalization and preprocessing

| File | Role | Main symbols |
|------|------|--------------|
| `dictionnaire/shared_normalize.py` | NFKC lowercase normalize | `normalize_text()` |
| `dictionnaire/lemmatization_shared.py` | spaCy lemmas | `lemmatize_normalized_text()`, `normalize_and_lemmatize_text()` |
| `dictionnaire/question_span_prep.py` | Constraints + span candidates | `build_preprocess_result()`, `detect_constraint_spans()` |

### Retrieval index

| File | Role | Main symbols |
|------|------|--------------|
| `dictionnaire/span_candidate_retrieval.py` | Chroma query | `ChromaRetriever`, `retrieve_candidates_for_spans()` |
| `dictionnaire/embedding_config.py` | Embedding model constant | `EMBEDDING_MODEL_NAME`, `load_embedding_model()` |
| `dictionnaire/chroma_config.py` | Persist path, collections | `resolve_persist_directory()`, etc. |
| `dictionnaire/build_chroma_index.py` | Build `kgqa_entities` | `main()` |
| `dictionnaire/build_chroma_index_address_literals.py` | Address collection | `main()` |
| `dictionnaire/merge_and_lemmatize.py` | Dictionary lemmas + aliases | `main()` |
| `dictionnaire/kg_dictionary.jsonl` | Runtime dictionary for index + surfaces |
| `dictionnaire/kg_enriched.jsonl` | Alias index for functional typer |
| `dictionnaire/kg_normalized.jsonl` | Normalized dictionary rows for existence checks |

### Tests and demos

| File | Role |
|------|------|
| `entity_linking/tests/test_cross_encoder_reranker.py` | CE unit tests |
| `entity_linking/tests/test_anchor_selector.py` | Anchor tests |
| `entity_linking/tests/test_kg_existence_validator.py` | Validation tests |
| `entity_linking/tests/test_structural_disambiguation.py` | Structural tests |
| `entity_linking/run_cross_encoder_rerank_demo.py` | CLI demo: extract + Chroma + rerank |
| `entity_extraction/test_span_extraction.py` | Span examples |
| `entity_extraction/debug_hybrid_extraction.py` | Hybrid debug |
| `dictionnaire/tests/test_span_candidate_retrieval.py` | Retrieval tests |
| `dictionnaire/tests/test_question_span_prep.py` | Preprocess tests |
| `dictionnaire/eval_chroma_eval_set_1.py` | Chroma eval JSONL |

---

## 15. Execution commands

Assume repository root `C:\Users\DELL\Desktop\Systeme_QAbased_on_KG` and venv `System\venv_kgqa`. Load env if needed: `call System\set_env.bat`.

### Run orchestrator from Python (typical downstream)

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG
call System\set_env.bat
System\venv_kgqa\Scripts\python.exe -c "from entity_linking.pipeline_orchestrator import EntityLinkingPipelineOrchestrator; import json; print(json.dumps(EntityLinkingPipelineOrchestrator().run('What is the birth date of Adam Alaoui?'), indent=2, default=str))"
```

### Cross-encoder + retrieval demo

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\System\venv_kgqa\Scripts\python.exe -m entity_linking.run_cross_encoder_rerank_demo --question "What is the birth date of Adam Alaoui?" --rule-only
```

### Span extraction examples

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\System\venv_kgqa\Scripts\python.exe -m entity_extraction.test_span_extraction
```

### Chroma indexing (offline)

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\System\venv_kgqa\Scripts\python.exe dictionnaire\build_chroma_index.py --confirm-delete-all-chroma-files
..\System\venv_kgqa\Scripts\python.exe dictionnaire\build_chroma_index_address_literals.py --confirm-delete-all-chroma-files
```

### Dictionary merge / lemmatize (offline)

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\System\venv_kgqa\Scripts\python.exe dictionnaire\merge_and_lemmatize.py
```

### Louvain cache build (structural disambiguation)

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\System\venv_kgqa\Scripts\python.exe dictionnaire\build_louvain_cache.py
```

Or batch: `dictionnaire\rerun_louvain.bat`

### Chroma retrieval evaluation (writes JSONL)

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\System\venv_kgqa\Scripts\python.exe dictionnaire\eval_chroma_eval_set_1.py
```

Default output: `System\outputs\chroma_eval_set_1_debug.jsonl` (path defined in script).

### Unit tests

```bat
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\System\venv_kgqa\Scripts\python.exe -m pytest entity_linking\tests dictionnaire\tests -q
```

---

## 16. Diagnostic outputs

### Orchestrator dict (runtime)

There is **no dedicated JSONL writer inside** `pipeline_orchestrator.py`; callers serialize the return dict. Important fields for diagnostics:

| Field | Diagnostic use |
|-------|----------------|
| `question_original` / `question_normalized` / `question_cleaned` | Trace normalization pipeline |
| `constraints_and_literals.items[]` | Literal URIs, surfaces |
| `raw_spans` / `merged_spans` | Extraction recall |
| `functional_typing[]` | `typing_reason`, `direct_match` |
| `candidate_generation[]` | Chroma top candidates, `trace.routing` |
| `cross_encoder_reranking[]` | top1/top2, margins, skip reasons |
| `kg_validation_and_typing[]` | `exists_in_kg`, `validation_status` |
| `structural_disambiguation.details[]` | Applied or skipped |
| `final_entities[]` | Pre-anchor linked set |
| `anchor_entity` | Final anchor + `selection_trace`, `selection_warnings` |
| `filter_values` | Filter-only dictionary URIs with `property` / `filter_role` |
| `property_hints_from_typing` | Direct property alias hits before retrieval |
| `linking_diagnostics` | Aggregated span/entity debug for eval scripts |
| `persistent_ambiguity` | `ambiguous_spans`, `user_choices` |
| `warnings` / `errors` | Failure analysis |

### Eval JSONL (`eval_chroma_eval_set_1.py`)

Writes per-question debug records to **`outputs/chroma_eval_set_1_debug.jsonl`** including extracted spans, Chroma candidates, and gold URI hints from eval SPARQL—schema is defined in that script’s write loop.

### Logging

Boundary logs include timing via `time.perf_counter()` on major stages (see `_ensure_root_logging()` in orchestrator).

---

## 17. Known limitations

| Limitation | Impact |
|------------|--------|
| **Dictionary / alias quality** | Missing aliases → no retrieval hit |
| **English-centric lemmatization** | spaCy `en_core_web_sm`; limited multilingual support |
| **ERNIE off by default** | Recall depends on rules + dictionary |
| **Chroma lemma-only documents** | Very different surface strings may miss unless lexical ID or direct alias fires |
| **Ambiguity auto-resolution** | Wrong top-1 possible when margin low |
| **Literal map is closed-world** | Only surfaces in `LITERAL_SURFACE_MAP` (cities, sex, symptoms, outcomes) |
| **Generic instance URIs** | Filter helps but edge cases remain |
| **COUNT + negation** | COUNT anchor forcing helps; compositional negation not fully modeled |
| **No user-in-the-loop** | `user_choices` logged, not blocking |
| **Structural cache staleness** | Must rebuild Louvain cache when KG changes significantly |
| **`filter_value` / `named_individual` split** | Both channels may query similar spans; anchor pool still instance/class only |
| **Unused `AnchorSelectionConfig` weights** | Env vars exist; `select_anchor` uses strict `final_score` priority only |

---

## 18. Relationship with downstream modules

```mermaid
flowchart LR
  EL[Entity Extraction + Linking]
  EL --> SR[Schema Retrieval]
  EL --> TR[Triple Retrieval]
  SR --> PB[Prompt Construction]
  TR --> PB
  PB --> SG[SPARQL Generation]
  SG --> EX[SPARQL Execute]
  EX -->|fail| RP[SPARQL Repair]
  EX -->|fail single-hop| FB[Fallback NL Answer]
```

| Output of linking | Used by |
|-------------------|---------|
| `anchor_entity.uri` | Triple retriever anchor list; SPARQL subject/class patterns |
| `final_entities` | Schema dense retrieval context; multi-hop entity maps |
| `target_property_hints` | Multi-hop bi-encoder hint bonus; property structural tie-break |
| `constraints_and_literals` / literals from `extract_spans_for_chroma_retrieval` | City filter in `prompt_builder.append_city_filter_prompt_parts()` |
| `filter_values` | Structured filter roles for prompts / constraints |
| `property_hints_from_typing` + `target_property_hints` | Multi-hop bi-encoder bonus; CE property-hint tie-break |
| `operational_type` / class anchor | COUNT templates, class-scoped queries |

---

## 19. Worked examples

### Example A — Person lookup (illustrative)

**Raw question:** `What is the birth date of Adam Alaoui?`

| Stage | Value |
|-------|-------|
| Normalized question | `what is the birth date of adam alaoui?` |
| Cleaned question | Same (no constraints removed) |
| Extracted span | `adam alaoui` (rule/dictionary/person pattern) |
| Normalized span | `adam alaoui` |
| Lemmatized span (Chroma query) | `adam alaoui` (names often unchanged) |
| Chroma candidates | Top-k URIs with label like *Adam Alaoui* → `person_adam_alaoui_*` |
| CE top-1 | Person instance URI with high margin |
| Validated URI | `http://ontology.eil.utoronto.ca/icity/Person/person_adam_alaoui_3` (illustrative) |
| Anchor | That instance URI, reason `best_instance_by_final_score` |

### Example B — City literal + COUNT (illustrative)

**Raw question:** `How many persons live in households located in Casablanca?`

| Stage | Value |
|-------|-------|
| Question category | `B_count` in orchestrator |
| Literal | `casablanca` → `covid:Casablanca` URI in `constraints_and_literals` |
| Anchor selection | May force **Person** class if linked (`count_question_force_class`) |
| Chroma | City not an instance anchor; filtering happens in SPARQL prompt stage |

### Example C — Property hint / negation (illustrative)

**Raw question:** `Is it true that Bilal Berrada has no symptoms?`

| Stage | Value |
|-------|-------|
| Functional typing | Span `no symptoms` may type as **property** (`negation_pattern_match`) |
| Anchor | Person instance for *Bilal Berrada* |
| Property | Appears in `target_property_hints`, not anchor |

---

## 20. Document conventions

- **Implemented** features are described from the current `System/` tree under `Systeme_QAbased_on_KG`.  
- **ERNIE**: implemented in code, **disabled** in default orchestrator configuration (`enable_ernie=False`).  
- **Legacy names**: `entity_extractor.py` / `entity_linker.py` are **not** present; use `hybrid_extractor.py` and `pipeline_orchestrator.py`.  
- **`assert_count_is_terminal`**: not part of this module (decomposition only).  
- File paths are relative to **`System/`** unless an absolute path is given.

For full KGQA pipeline docs, see also:

- `README_pipeline_single_hop.md`  
- `README_pipeline_multihop.md`  
- `README_pipeline_multihop_count.md`  
- `multi_hop/README_DECOMPOSERS.md`  
- `README_SINGLE_HOP_PIPELINE.md` (infrastructure: dictionary build, Chroma)

---

*End of module documentation.*
