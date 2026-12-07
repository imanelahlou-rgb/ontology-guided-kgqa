import importlib.util
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import spacy

sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(level=logging.INFO, format="[step2] %(levelname)s: %(message)s", stream=sys.stdout)
LOGGER = logging.getLogger("step2")

ROOT_DIR = Path(__file__).resolve().parents[2]
STEP1_PATH = ROOT_DIR / "System" / "dictionnaire" / "kg_dict_step1_kg.jsonl"
STEP2_PATH = ROOT_DIR / "System" / "dictionnaire" / "kg_dict_step2_dataset.jsonl"
DATASET_1_PATH = ROOT_DIR / "NL and SPARQL template" / "eval_set_1.jsonl"
DATASET_2_PATH = ROOT_DIR / "NL and SPARQL template" / "eval_set_2.jsonl"
WHITELIST_PATH = Path(r"C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\NL and SPARQL template\kgqa_whitelist.py")

spec = importlib.util.spec_from_file_location("kgqa_whitelist", WHITELIST_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Unable to create whitelist import spec from {WHITELIST_PATH}")
kgqa_whitelist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kgqa_whitelist)
uri_local_name = kgqa_whitelist.uri_local_name

DEFAULT_SPARQL_PREFIXES = {
    "covid": "http://ontology.eil.utoronto.ca/icity/COVID#",
    "person": "http://ontology.eil.utoronto.ca/icity/Person/",
    "icity-household": "http://ontology.eil.utoronto.ca/icity/Household/",
    "icontact-owl": "http://ontology.eil.utoronto.ca/icontact.owl#",
    "schema1": "http://schema.org/",
    "time": "http://www.w3.org/2006/time#",
    "codo": "https://w3id.org/codo#",
    "OM": "http://ontology.eil.utoronto.ca/icity/OM/",
    "change": "http://ontology.eil.utoronto.ca/icity/Change/",
    "activity": "http://ontology.eil.utoronto.ca/icity/Activity/",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
}

NON_DOMAIN_PREFIXES = (
    "http://www.w3.org/2001/XMLSchema#",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://www.w3.org/2002/07/owl#",
    "http://www.w3.org/2006/time#",
)

GENERIC_MONO = {
    "entity", "person", "thing", "individual", "item", "record", "identifier",
    "type", "kind", "sort", "one", "someone", "anyone",
}
INTERROGATIVE_PREFIXES = (
    "how many", "what is", "which", "who", "is the", "does the",
)
PRONOUNS_ONLY = {"he", "she", "it", "they", "someone"}
SPECIAL_CHARS = set("?:/[](){}")
PREFIX_DECL_RE = re.compile(r"(?im)^\s*PREFIX\s+([A-Za-z][\w\-]*)\s*:\s*<([^>]+)>")
INLINE_URI_RE = re.compile(r"<(https?://[^>]+)>")
PREFIX_TOKEN_RE = re.compile(r"\b([A-Za-z][\w\-]*)\:([A-Za-z_][\w\-]*)\b")


def ensure_whitelist_loadable() -> None:
    if not WHITELIST_PATH.is_file():
        raise FileNotFoundError(f"Whitelist file not found at: {WHITELIST_PATH}")
    allowed_classes = getattr(kgqa_whitelist, "ALLOWED_CLASS_LOCALNAMES", [])
    allowed_properties = getattr(kgqa_whitelist, "ALLOWED_PROPERTY_LOCALNAMES", [])
    LOGGER.info(
        "Whitelist loaded: %d allowed classes, %d allowed properties",
        len(allowed_classes),
        len(allowed_properties),
    )


def tokenize(text: str) -> list[str]:
    raw = []
    for part in text.lower().split():
        raw.extend(piece for piece in part.split("-") if piece)
    return raw


def jaccard_similarity(a_tokens: set[str], b_tokens: set[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    union = a_tokens | b_tokens
    if not union:
        return 0.0
    return len(a_tokens & b_tokens) / len(union)


def is_stopword_only(chunk, doc_stopwords: set[str]) -> bool:
    tokens = [tok.text.lower() for tok in chunk if tok.text.strip()]
    if not tokens:
        return True
    return all(tok in doc_stopwords for tok in tokens)


def is_digitish_only(tokens: list[str]) -> bool:
    if not tokens:
        return True
    return all(bool(re.fullmatch(r"[0-9]+", t)) for t in tokens)


def is_strict_subsequence(candidate_tokens: list[str], label_tokens: list[str]) -> bool:
    if not candidate_tokens or len(candidate_tokens) >= len(label_tokens):
        return False
    n = len(candidate_tokens)
    for i in range(len(label_tokens) - n + 1):
        if label_tokens[i:i + n] == candidate_tokens:
            return True
    return False


def is_clean_alias_v2(alias: str, entity_label: str, stopwords: set[str]) -> tuple[bool, str]:
    alias = alias.strip().lower()
    if len(alias) < 3:
        return False, "alias_too_short"
    if any(ch in SPECIAL_CHARS for ch in alias):
        return False, "alias_contains_forbidden_chars"
    alias_tokens = tokenize(alias)
    if not alias_tokens:
        return False, "alias_empty_after_tokenization"
    if is_digitish_only(alias_tokens):
        return False, "alias_all_numeric"
    if len(alias_tokens) == 1 and alias_tokens[0] in GENERIC_MONO:
        if alias != entity_label.strip().lower():
            return False, "alias_generic_monotoken"
    if len(alias_tokens) > 1 and all(tok in stopwords for tok in alias_tokens):
        return False, "alias_multitoken_stopword_only"
    label_tokens = tokenize(entity_label)
    if is_strict_subsequence(alias_tokens, label_tokens):
        return False, "alias_strict_subsequence_of_label"
    return True, ""


def parse_sparql_uris(sparql: str) -> set[str]:
    uris = set(INLINE_URI_RE.findall(sparql))

    prefix_map = dict(DEFAULT_SPARQL_PREFIXES)
    for pref, uri in PREFIX_DECL_RE.findall(sparql):
        prefix_map[pref] = uri

    sparql_without_inline = INLINE_URI_RE.sub(" ", sparql)
    for pref, local in PREFIX_TOKEN_RE.findall(sparql_without_inline):
        if pref.upper() == "PREFIX":
            continue
        base = prefix_map.get(pref)
        if base:
            uris.add(f"{base}{local}")

    filtered = {u for u in uris if not u.startswith(NON_DOMAIN_PREFIXES)}
    return filtered


def load_step1_entities() -> list[dict]:
    entities = []
    with STEP1_PATH.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            entities.append(json.loads(line))
    return entities


def main() -> None:
    ensure_whitelist_loadable()
    if not STEP1_PATH.is_file():
        raise FileNotFoundError(f"Step 1 file not found: {STEP1_PATH}")
    if not DATASET_1_PATH.is_file() or not DATASET_2_PATH.is_file():
        raise FileNotFoundError("One or both dataset files are missing.")

    nlp = spacy.load("en_core_web_sm")
    stopwords = set(nlp.Defaults.stop_words)

    entities = load_step1_entities()
    whitelisted_uris = {entity["uri"] for entity in entities}
    label_tokens_by_uri = {entity["uri"]: set(tokenize(entity.get("label", ""))) for entity in entities}
    label_by_uri = {entity["uri"]: entity.get("label", "") for entity in entities}
    aliases_by_uri: dict[str, list[dict]] = defaultdict(list)

    counters = Counter()
    dataset_question_counts = Counter()

    datasets = [
        (DATASET_1_PATH, "es1", "eval_set_1"),
        (DATASET_2_PATH, "es2", "eval_set_2"),
    ]

    for ds_path, file_tag, source_file in datasets:
        with ds_path.open("r", encoding="utf-8") as fin:
            for line_number, line in enumerate(fin, start=1):
                dataset_question_counts[source_file] += 1
                line = line.strip()
                if not line:
                    counters["skipped_malformed_record"] += 1
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    counters["skipped_malformed_record"] += 1
                    LOGGER.warning("Malformed JSON skipped at %s line %d", source_file, line_number)
                    continue

                question = (record.get("question") or "").strip()
                sparql = (record.get("sparql") or "").strip()
                if not question or not sparql:
                    counters["skipped_malformed_record"] += 1
                    continue

                record_id = f"{file_tag}_{line_number}"
                uris = parse_sparql_uris(sparql)
                record_uris = {u for u in uris if u in whitelisted_uris}
                counters["sparql_uris_skipped_not_in_step1"] += max(0, len(uris) - len(record_uris))

                if not record_uris:
                    counters["records_with_no_whitelisted_uri"] += 1
                    continue

                doc = nlp(question)
                candidate_nps: list[str] = []
                for chunk in doc.noun_chunks:
                    text = chunk.text.strip().lower()
                    tokens = tokenize(text)
                    counters["np_extracted"] += 1
                    if not tokens or len(tokens) < 1 or len(tokens) > 5:
                        counters["np_reject_bad_length"] += 1
                        continue
                    if is_stopword_only(chunk, stopwords):
                        counters["np_reject_stopword_only"] += 1
                        continue
                    if is_digitish_only(tokens):
                        counters["np_reject_digit_only"] += 1
                        continue
                    if any(text.startswith(prefix) for prefix in INTERROGATIVE_PREFIXES):
                        counters["np_reject_interrogative_prefix"] += 1
                        continue
                    if len(tokens) == 1 and tokens[0] in PRONOUNS_ONLY:
                        counters["np_reject_pronoun"] += 1
                        continue
                    candidate_nps.append(text)

                for np_text in candidate_nps:
                    np_tokens = set(tokenize(np_text))
                    scored = []
                    for uri in record_uris:
                        score = jaccard_similarity(np_tokens, label_tokens_by_uri.get(uri, set()))
                        scored.append((score, uri))
                    scored.sort(key=lambda x: (-x[0], x[1]))
                    if not scored or scored[0][0] < 0.5:
                        counters["no_uri_above_threshold"] += 1
                        continue
                    if len(scored) > 1 and scored[0][0] == scored[1][0]:
                        counters["ambiguous_tie_resolved"] += 1
                    _, best_uri = scored[0]

                    clean, reason = is_clean_alias_v2(np_text, label_by_uri[best_uri], stopwords)
                    if not clean:
                        counters[f"alias_reject_{reason}"] += 1
                        continue

                    aliases_by_uri[best_uri].append(
                        {
                            "surface_raw": np_text,
                            "source": "dataset",
                            "_record_id": record_id,
                            "_source_file": source_file,
                        }
                    )
                    counters["aliases_attributed"] += 1

    entities_gained_dataset_alias = 0
    alias_hist = Counter()
    final_entities = []

    for entity in entities:
        uri = entity["uri"]
        grouped: dict[str, list[dict]] = defaultdict(list)
        for alias in aliases_by_uri.get(uri, []):
            grouped[alias["surface_raw"].lower()].append(alias)

        dataset_aliases = []
        for key in sorted(grouped.keys()):
            group = grouped[key]
            record_ids = sorted({item["_record_id"] for item in group})
            dataset_aliases.append(
                {
                    "surface_raw": group[0]["surface_raw"],
                    "source": "dataset",
                    "frequency": len(record_ids),
                    "attributed_from_questions": record_ids,
                }
            )

        dataset_aliases.sort(key=lambda a: (-a["frequency"], len(a["surface_raw"]), a["surface_raw"]))
        if len(dataset_aliases) > 10:
            counters["aliases_capped_by_r8"] += len(dataset_aliases) - 10
            dataset_aliases = dataset_aliases[:10]

        if dataset_aliases:
            entities_gained_dataset_alias += 1

        merged = dict(entity)
        merged_aliases = list(entity.get("aliases", [])) + dataset_aliases
        merged["aliases"] = merged_aliases
        alias_hist[len(dataset_aliases)] += 1
        final_entities.append(merged)

    STEP2_PATH.parent.mkdir(parents=True, exist_ok=True)
    with STEP2_PATH.open("w", encoding="utf-8") as fout:
        for entity in final_entities:
            fout.write(json.dumps(entity, ensure_ascii=False) + "\n")

    LOGGER.info("total_entities=%d", len(final_entities))
    LOGGER.info(
        "questions_read_eval_set_1=%d questions_read_eval_set_2=%d",
        dataset_question_counts.get("eval_set_1", 0),
        dataset_question_counts.get("eval_set_2", 0),
    )
    LOGGER.info("entities_gained_dataset_aliases=%d", entities_gained_dataset_alias)
    LOGGER.info("entities_with_zero_dataset_aliases=%d", len(final_entities) - entities_gained_dataset_alias)
    LOGGER.info("aliases_per_entity_histogram=%s", dict(sorted(alias_hist.items())))
    LOGGER.info(
        "np_summary extracted=%d attributed=%d rejected=%d",
        counters.get("np_extracted", 0),
        counters.get("aliases_attributed", 0),
        counters.get("np_extracted", 0) - counters.get("aliases_attributed", 0),
    )
    LOGGER.info("rejection_and_process_counters=%s", dict(sorted(counters.items())))

    sample_entities = [e for e in final_entities if any(a.get("source") == "dataset" for a in e.get("aliases", []))]
    sample_entities = sample_entities[:5]
    LOGGER.info("sample_entities_with_dataset_aliases=%s", json.dumps(sample_entities, ensure_ascii=False))
    LOGGER.info("Wrote step output to %s", STEP2_PATH)


if __name__ == "__main__":
    main()
