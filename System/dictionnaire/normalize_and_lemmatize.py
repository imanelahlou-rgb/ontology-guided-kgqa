import importlib.util
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from lemmatization_shared import normalize_text, normalize_and_lemmatize_text

sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(level=logging.INFO, format="[step4] %(levelname)s: %(message)s", stream=sys.stdout)
LOGGER = logging.getLogger("step4")

ROOT_DIR = Path(__file__).resolve().parents[2]
STEP3_PATH = ROOT_DIR / "System" / "dictionnaire" / "kg_dict_step3_llm.jsonl"
FINAL_PATH = ROOT_DIR / "System" / "dictionnaire" / "kg_dictionary.jsonl"
WHITELIST_PATH = Path(r"C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\NL and SPARQL template\kgqa_whitelist.py")
SOURCE_PRIORITY = {"label": 3, "dataset": 2, "llm": 1}

spec = importlib.util.spec_from_file_location("kgqa_whitelist", WHITELIST_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Unable to create whitelist import spec from {WHITELIST_PATH}")
kgqa_whitelist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kgqa_whitelist)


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


def load_entities(path: Path) -> list[dict]:
    entities = []
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            entities.append(json.loads(line))
    return entities


def main() -> None:
    ensure_whitelist_loadable()
    if not STEP3_PATH.is_file():
        raise FileNotFoundError(f"Step 3 file not found: {STEP3_PATH}")

    entities = load_entities(STEP3_PATH)
    counters = Counter()
    alias_hist = Counter()
    references = {}

    for entity in entities:
        counters["entities_total"] += 1
        entity["label_normalized"] = normalize_text(entity.get("label", ""))
        dedup_by_lemma: dict[str, dict] = {}

        for alias in entity.get("aliases", []):
            counters["aliases_total_before"] += 1
            raw = alias.get("surface_raw", "")
            alias["surface_normalized"] = normalize_text(raw)
            alias["lemma_normalized"] = normalize_and_lemmatize_text(raw)
            if not alias["lemma_normalized"]:
                counters["aliases_empty_lemma"] += 1
                LOGGER.warning("Empty lemma_normalized for uri=%s alias=%s", entity.get("uri"), raw)
            lemma_key = alias["lemma_normalized"]
            if lemma_key not in dedup_by_lemma:
                dedup_by_lemma[lemma_key] = alias
                continue

            current = dedup_by_lemma[lemma_key]
            curr_score = SOURCE_PRIORITY.get(current.get("source", ""), 0)
            new_score = SOURCE_PRIORITY.get(alias.get("source", ""), 0)

            winner = current
            loser = alias
            if new_score > curr_score:
                winner = alias
                loser = current

            if "frequency" in winner or "frequency" in loser:
                winner["frequency"] = int(winner.get("frequency", 0)) + int(loser.get("frequency", 0))
            if "attributed_from_questions" in winner or "attributed_from_questions" in loser:
                combined = set(winner.get("attributed_from_questions", [])) | set(loser.get("attributed_from_questions", []))
                if combined:
                    winner["attributed_from_questions"] = sorted(combined)

            dedup_by_lemma[lemma_key] = winner
            counters["duplicates_removed_by_lemma"] += 1

        entity["aliases"] = list(dedup_by_lemma.values())
        counters["aliases_total_after"] += len(entity["aliases"])
        alias_hist[len(entity["aliases"])] += 1

        uri = entity.get("uri", "")
        if uri.endswith("#SuperSpreader") or uri.endswith("/SuperSpreader"):
            references["covid:SuperSpreader"] = entity
        if uri.endswith("#isFreeSymptom") or uri.endswith("/isFreeSymptom"):
            references["covid:isFreeSymptom"] = entity
        if uri.endswith("#InfectedStateAsymptomatic") or uri.endswith("/InfectedStateAsymptomatic"):
            references["covid:InfectedStateAsymptomatic"] = entity
        if uri.endswith("#PersonPD") or uri.endswith("/PersonPD"):
            references["person:PersonPD"] = entity

    FINAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FINAL_PATH.open("w", encoding="utf-8") as fout:
        for entity in entities:
            fout.write(json.dumps(entity, ensure_ascii=False) + "\n")

    empty_pct = (counters["aliases_empty_lemma"] / counters["aliases_total_before"] * 100) if counters["aliases_total_before"] else 0.0
    LOGGER.info("total entities=%d", counters["entities_total"])
    LOGGER.info("total aliases=%d", counters["aliases_total_after"])
    LOGGER.info("aliases with empty lemma_normalized=%d (%.2f%%)", counters["aliases_empty_lemma"], empty_pct)
    LOGGER.info("duplicates removed during lemma-based dedup=%d", counters["duplicates_removed_by_lemma"])
    LOGGER.info("aliases-per-entity histogram=%s", dict(sorted(alias_hist.items())))
    LOGGER.info("reference entities=%s", json.dumps(references, ensure_ascii=False))
    LOGGER.info("Wrote final output to %s", FINAL_PATH)


if __name__ == "__main__":
    main()
