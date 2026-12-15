# Ontology-Guided KGQA

Imane Lahlou, Megan Katsumi, Mark S. Fox

Ontology-guided question answering over a knowledge graph (KG) with a large language model (LLM), without fine-tuning.
A question in natural language is routed to one of four pipelines, its entities are linked to the KG, a context is
built from the KG and the ontology, and the LLM generates a SPARQL query that is validated, repaired if needed and
executed on the KG. The answer is the result of the query, not a free-text answer of the LLM.

This repository contains the code and data used in the article. The case study is a COVID-19 ontology and its
knowledge graph (persons, households, health states, COVID-19 tests, vaccination, contacts).
All persons and personal attributes of the knowledge graph (names, birth dates, addresses, health records) are
synthetic: they were generated for this study and do not describe real people.

| Pipeline | Question type | Example |
|---|---|---|
| 1 | Single-hop | Is Nora Chami a vaccinated person? |
| 2 | Single-hop with COUNT | How many vaccination doses tied to Mehdi Bennani are documented? |
| 3 | Multi-hop | Itemise the date and vaccine of each dose Ikram El Fassi received. |
| 4 | Multi-hop with COUNT | How many distinct dates of the vaccination doses Adam Rais received are recorded? |

## Repository layout

The relative layout of the original project is kept, so that the code runs without modification.

```
answer_question.py           Entry point: answers one question (router -> pipeline -> SPARQL -> answer)
Application/                 Ontology, KG and inference
  ontology/covidapplication.ttl   KG before inference (ontology + instances)
  ontology/covid_inferred.ttl     KG after inference (used by every pipeline)
  engine.py, rules_py/, rules_sparql/   Inference: Python rules and SPARQL INSERT rules (rdflib)
System/                      Online framework
  question_type_detector_v4.py    Question routing to the four pipelines
  entity_extraction/, entity_linking/   Mention extraction, candidate retrieval, reranking, anchor selection
  schema_retrieval/, prompt_builder.py  Single-hop context construction (pipelines 1 and 2)
  multi_hop/                    Multi-hop pipelines (3 and 4): bundle router, decomposition, path retrieval
  sparql_generator.py, sparql_guard.py, sparql_postprocess.py   SPARQL generation, validation and repair
  city_fixes.py, v8_improvements.py, v9_fixes.py, v10_fixes.py  Improvements evaluated in the article
  dictionnaire/                 Offline preparation scripts and the entity dictionary (kg_dictionary.jsonl)
  chroma_kgqa_persistent_fresh/ Vector index (ChromaDB, about 860 MB; not stored in git, see below)
  cache/, data/                 Class-property cache and schema bundles
  eval/                         Evaluation harness (run_eval100.py) and the two baselines
  tests/                        Unit tests
kgqa_decomposer/             Schema bundles, bundle router and decomposition client (multi-hop)
data/                        Schema bundles, bundle embeddings and few-shot examples (few-shot is disabled)
scripts/build_bundles.py     Construction of the schema bundles (offline Process C)
NL and SPARQL template/      Whitelist of authorized classes and properties, development questions (Process A)
dataset test/                Evaluation dataset of the article (95 questions, test v10)
extras/                      Files kept for reference but not used by the framework (see extras/README.md)
```

`System/test_pipeline_single_hop.py` is not a test: it holds the single-hop pipeline steps and is imported by the
pipelines. The folder name `dictionnaire` is kept because it is part of the import paths.

## Installation

Python 3.11 is required (the article was evaluated with Python 3.11.0 on Windows).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (on Linux / macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

The embedding models (`multi-qa-MiniLM-L6-cos-v1`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) are downloaded from
Hugging Face on first use.

Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. The `.env` file must never be committed.

### Vector index

The ChromaDB index (`System/chroma_kgqa_persistent_fresh/`, about 860 MB) is larger than the GitHub file limit and
is not stored in the repository. It is rebuilt with offline Process B (below), or obtained from the authors.

## Usage

Answer one question (about 1 to 4 LLM calls):

```bash
python answer_question.py "How many vaccination doses tied to Mehdi Bennani are documented?"
python answer_question.py --json "Is Nora Chami a vaccinated person?"
```

`answer_question.py` enables the configuration evaluated in the article: router v4, generation fixes, city fixes,
v8 improvements, v9 and v10 fixes, few-shot examples disabled, GPT-4o (`OPENAI_CHAT_MODEL=gpt-4o`).

### Reproducing the evaluation (test v10)

From `System/`, with the environment variables of the evaluated configuration:

```bat
set KGQA_V9_FIXES=1
set KGQA_V10_FIXES=1
set KGQA_ENABLE_FEWSHOT=false
set OPENAI_CHAT_MODEL=gpt-4o
set PYTHONPATH=..;.
python eval\run_eval100.py --router v4 --generation-fixes --city-fixes --v8-improvements --fewshot off --dataset "..\dataset test\kgqa_eval_dataset_95_v10.json" --out eval\outputs\test_v10
```

`KGQA_V9_FIXES` and `KGQA_V10_FIXES` have no command-line option in the harness and must be set in the environment.
Use `--ids Q001,Q026` to run a subset and `--dry-run` to measure the routing only, without any LLM call. The harness
writes `results.jsonl`, `summary.json` and `run_meta.json`. The full run (95 questions) cost about 1.83 USD with
GPT-4o. Because GPT-4o is not fully deterministic at temperature 0, a re-run can differ on a few questions.

The baselines of the article are in `System/eval/baselines/` (B1: direct answer by the LLM; B2: zero-shot SPARQL).

## Offline preparation

The resources read at question time are computed once from the inferred KG. All resources are included in this
repository, except the vector index. The scripts are listed in execution order; run each script with `--help` for
its options.

**Inference** (from `Application/`): `python engine.py` reads `ontology/covidapplication.ttl`, applies the SPARQL
INSERT rules of `rules_sparql/` and the Python rules of `rules_py/`, and writes `ontology/covid_inferred.ttl`.

**Process A: entity dictionary** (`System/dictionnaire/`)
1. `build_dict_from_kg.py`: classes, properties and instances of the KG, filtered by the whitelist
2. `enrich_dict_from_dataset.py`: aliases observed in the development questions (`NL and SPARQL template/eval_set_*.jsonl`)
3. `enrich_dict_from_llm.py`: aliases generated by the LLM for classes and properties (paid API calls)
4. `normalize_and_lemmatize.py`: normalization and lemmatization, output `kg_dictionary.jsonl`
5. `update_filter_value_dictionary.py`: filtering values (for example cities and test results)

**Process B: vector index** (`System/dictionnaire/`)
1. `build_chroma_index.py`: index of the dictionary aliases
2. `build_chroma_index_address_literals.py`: index of the address literals
3. `upsert_filter_values_chroma.py`, `upsert_dict_enrichment_chroma.py`, `upsert_property_type_corrections_chroma.py`:
   updates of the index after the dictionary corrections

**Process C: structural and routing resources**
1. `System/dictionnaire/build_louvain_cache.py`: Louvain communities and centrality indicators. The framework reads
   `System/entity_linking/louvain_centrality_cache_2026-12-02.json`; pass this path with `--output-path`.
2. `scripts/build_bundles.py`: schema bundles (`data/bundles.json`)
3. The class-property cache (`System/cache/class_properties.json`) is filled automatically by
   `System/multi_hop/class_property_cache.py`.

## Tests

From `System/`:

```bash
set PYTHONPATH=..;.
python -m pytest tests
```

Without an API key, 191 tests pass and 16 fail. Eleven of them compare the code with development backups or data that
are not part of this repository (`test_city_fixes_v1.py`, `test_generation_fixes_v1.py`,
`test_reification_dynamic_injection.py`) or check an older interface (`test_bi_encoder_ranker.py`,
`test_path_verbalizer.py`). The five others are integration tests that call the LLM
(`multi_hop/test_pipeline_integration.py`, `test_reification_integration.py`) and need `OPENAI_API_KEY`.

## Citation

The article describing this framework is under review. Until it is published, please cite this repository
(see [CITATION.cff](CITATION.cff); GitHub shows a "Cite this repository" button).

## License

Copyright (C) 2026 Imane Lahlou.

This program is free software: it can be redistributed and/or modified under the terms of the GNU Affero
General Public License version 3 (AGPL-3.0), as published by the Free Software Foundation. See [LICENSE](LICENSE).
For any other licensing arrangement (for example commercial use without the AGPL obligations), contact the author.
