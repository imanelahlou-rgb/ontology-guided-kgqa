import importlib.util
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(level=logging.INFO, format="[step3] %(levelname)s: %(message)s", stream=sys.stdout)
LOGGER = logging.getLogger("step3")

ROOT_DIR = Path(__file__).resolve().parents[2]
STEP2_PATH = ROOT_DIR / "System" / "dictionnaire" / "kg_dict_step2_dataset.jsonl"
STEP3_PATH = ROOT_DIR / "System" / "dictionnaire" / "kg_dict_step3_llm.jsonl"
WHITELIST_PATH = Path(r"C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\NL and SPARQL template\kgqa_whitelist.py")

spec = importlib.util.spec_from_file_location("kgqa_whitelist", WHITELIST_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Unable to create whitelist import spec from {WHITELIST_PATH}")
kgqa_whitelist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kgqa_whitelist)

GENERIC_MONO = {
    "entity", "person", "thing", "individual", "item", "record", "identifier",
    "type", "kind", "sort", "one", "someone", "anyone",
}
SPECIAL_CHARS = set("?:/[](){}")
CLASS_PROMPT = """You are an expert in biomedical ontologies and natural language
understanding. Your task is to generate concise paraphrase aliases for an
ontology CLASS, to help a question-answering system match user questions
to this class.

HARD RULES — violations cause your entire output to be rejected:
1. Output a JSON object with a single key "aliases" whose value is an
   array of strings. No prose, no Markdown.
2. Each alias must be 2 to 6 words. Never one word alone unless the class
   label is itself one word.
3. Never include the literal class label as an alias.
4. Never include any alias from the "existing aliases" list provided.
5. Never produce a strict subsequence of the label (e.g. for "Super
   Spreader" never produce "super" or "spreader" alone).
6. Never produce a verb in -ing or -ed form alone.
7. Never produce a generic word (entity, person, thing, individual,
   someone, anyone) alone or as the entire alias.
8. Each alias must be a valid natural-language noun phrase that an
   English speaker would actually type when asking about this concept.
9. Aliases must be conceptually equivalent to the class — not narrower,
   not broader, not metaphorical.
10. Generate between 3 and 6 aliases. Return fewer if you cannot find
    that many valid ones — never invent filler.

Example for class "Super Spreader" (a person who has been in contact with
at least 5 people who developed COVID within 14 days):
Existing aliases: ["super spreader", "super spreaders"]
Good output: {"aliases": ["highly contagious individual",
                          "person with high transmission rate",
                          "covid super-spreader"]}
Bad output (rejected): {"aliases": ["super", "spreader", "infected
                          person", "spreading", "the super spreader"]}"""

PROPERTY_PROMPT = """You are an expert in biomedical ontologies and natural language
understanding. Your task is to generate concise paraphrase aliases for an
ontology PROPERTY (a relation between entities), to help a
question-answering system match user questions to this property.

HARD RULES — violations cause your entire output to be rejected:
1. Output a JSON object with a single key "aliases" whose value is an
   array of strings. No prose, no Markdown.
2. Each alias must be 2 to 6 words. Never one word alone.
3. Never include the literal property label as an alias.
4. Never include any alias from the "existing aliases" list provided.
5. Aliases must be relational expressions: forms like "is X", "has X",
   "was X", "is X with", "has been X" — NOT noun phrases for entities.
6. Each alias must be a phrase a user would naturally use in a question.
7. Never produce generic verbs alone ("is", "has", "was", "had").
8. RESPECT THE PROPERTY'S EXACT SEMANTICS provided in the description.
   Do not generate aliases for a NEAR-BY but DIFFERENT concept. In
   particular, "asymptomatic" (never had symptoms) is NOT the same as
   "no longer symptomatic" (was symptomatic, recovered): treat these
   as distinct concepts and only emit aliases that match the exact
   meaning given.
9. Generate between 2 and 5 aliases. Return fewer if you cannot find
   valid ones — never invent filler.

Example for property "isFreeSymptom" — boolean property indicating that
a person WAS symptomatic and is NO LONGER symptomatic (i.e., the
person had COVID symptoms and has now recovered from those symptoms).
This is NOT the same as "asymptomatic" (a COVID-positive person who
NEVER had symptoms).

Existing aliases: ["is Free Symptom"]

Good output: {"aliases": ["no longer has symptoms",
                          "is no longer symptomatic",
                          "has recovered from symptoms",
                          "symptoms have resolved",
                          "stopped showing symptoms"]}

Bad output (rejected — wrong concept): {"aliases": ["is asymptomatic",
                          "has no symptoms", "is symptom-free",
                          "shows no symptoms"]}
  (Reason for rejection: these phrases also describe people who NEVER
   had symptoms, conflating isFreeSymptom with the asymptomatic concept.)

Bad output (rejected — too short / generic): {"aliases": ["symptom",
                          "free", "no symptom"]}"""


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
    out = []
    for part in text.lower().split():
        out.extend(piece for piece in part.split("-") if piece)
    return out


def is_strict_subsequence(candidate_tokens: list[str], label_tokens: list[str]) -> bool:
    if not candidate_tokens or len(candidate_tokens) >= len(label_tokens):
        return False
    n = len(candidate_tokens)
    for i in range(len(label_tokens) - n + 1):
        if label_tokens[i:i + n] == candidate_tokens:
            return True
    return False


def is_clean_alias_v2(alias: str, entity_label: str, stopwords: set[str], entity_type: str) -> tuple[bool, str]:
    alias = alias.strip().lower()
    if len(alias) < 3:
        return False, "alias_too_short"
    if any(ch in SPECIAL_CHARS for ch in alias):
        return False, "alias_contains_forbidden_chars"
    alias_tokens = tokenize(alias)
    if not alias_tokens:
        return False, "alias_empty_after_tokenization"
    if all(re.fullmatch(r"[0-9]+", token) for token in alias_tokens):
        return False, "alias_all_numeric"
    if len(alias_tokens) == 1 and alias_tokens[0] in GENERIC_MONO and alias != entity_label.lower().strip():
        return False, "alias_generic_monotoken"
    if len(alias_tokens) > 1 and all(token in stopwords for token in alias_tokens):
        return False, "alias_multitoken_stopword_only"
    label_tokens = tokenize(entity_label)
    if is_strict_subsequence(alias_tokens, label_tokens):
        return False, "alias_strict_subsequence_of_label"
    if len(alias_tokens) == 1 and (alias.endswith("ing") or alias.endswith("ed")):
        return False, "alias_monotoken_verb_form"
    if entity_type == "property" and len(alias_tokens) == 1:
        return False, "property_alias_must_be_multitoken"
    return True, ""


def load_entities(path: Path) -> list[dict]:
    entities = []
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            entities.append(json.loads(line))
    return entities


def call_llm(client: OpenAI, messages: list[dict], seed_supported: dict[str, bool]) -> dict:
    base_kwargs = {
        "model": "gpt-4o",
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 200,
        "response_format": {"type": "json_object"},
    }
    try:
        response = client.chat.completions.create(seed=42, **base_kwargs)
        if not seed_supported["known"]:
            LOGGER.info("seed parameter accepted by SDK")
            seed_supported["known"] = True
    except TypeError as exc:
        if "seed" in str(exc).lower() or "unexpected keyword" in str(exc).lower():
            response = client.chat.completions.create(**base_kwargs)
            if not seed_supported["known"]:
                LOGGER.info("seed parameter not supported by SDK, proceeding without seed")
                seed_supported["known"] = True
        else:
            raise
    return response


def main() -> None:
    ensure_whitelist_loadable()
    if not STEP2_PATH.is_file():
        raise FileNotFoundError(f"Step 2 file not found: {STEP2_PATH}")
    if "OPENAI_API_KEY" not in os.environ or not os.environ["OPENAI_API_KEY"].strip():
        raise EnvironmentError("OPENAI_API_KEY is missing. Set os.environ['OPENAI_API_KEY'] before running Step 3.")

    import spacy

    nlp = spacy.load("en_core_web_sm")
    stopwords = set(nlp.Defaults.stop_words)

    entities = load_entities(STEP2_PATH)
    label_by_uri = {e["uri"]: e.get("label", "") for e in entities}
    targets = [e for e in entities if e.get("type") in {"class", "property"}]
    estimated_in_tokens = len(targets) * 250
    estimated_out_tokens = len(targets) * 100
    estimated_cost = (estimated_in_tokens / 1_000_000) * 5 + (estimated_out_tokens / 1_000_000) * 15
    LOGGER.info('target model: "gpt-4o"')
    LOGGER.info("number of entities to process: %d", len(targets))
    LOGGER.info("estimated max cost (USD): %.6f", estimated_cost)
    time.sleep(3)

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    seed_supported = {"known": False}
    counters = Counter()
    total_input_tokens = 0
    total_output_tokens = 0

    for entity in entities:
        if entity.get("type") == "instance":
            counters["entities_skipped_instances"] += 1
            continue
        counters["entities_processed"] += 1

        existing_aliases = [a.get("surface_raw", "") for a in entity.get("aliases", []) if a.get("surface_raw")]
        parent_label = label_by_uri.get(entity.get("parent_class_uri")) if entity.get("parent_class_uri") else "(none)"
        user_prompt = (
            f"Entity type: {entity.get('type')}\n"
            f"Label: {entity.get('label', '')}\n"
            f"Description: {entity.get('description', '') or '(no description available)'}\n"
            f"Parent class: {parent_label or '(none)'}\n"
            f"Existing aliases: {json.dumps(existing_aliases, ensure_ascii=False)}\n\n"
            "Generate aliases now. Output JSON object only."
        )
        system_prompt = CLASS_PROMPT if entity.get("type") == "class" else PROPERTY_PROMPT
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = call_llm(client, messages, seed_supported)
        except Exception as exc:
            counters["api_error"] += 1
            LOGGER.error("API error for %s: %s", entity["uri"], exc)
            continue

        usage = getattr(response, "usage", None)
        if usage is not None:
            total_input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            total_output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

        content = response.choices[0].message.content if response.choices else ""
        parsed = None
        for attempt in [1, 2]:
            try:
                parsed = json.loads(content)
                break
            except json.JSONDecodeError:
                if attempt == 1:
                    retry_messages = messages + [
                        {
                            "role": "system",
                            "content": "Your previous response could not be parsed. Output ONLY a JSON object with key 'aliases' containing an array of strings, no other characters.",
                        }
                    ]
                    try:
                        retry_response = call_llm(client, retry_messages, seed_supported)
                        usage2 = getattr(retry_response, "usage", None)
                        if usage2 is not None:
                            total_input_tokens += int(getattr(usage2, "prompt_tokens", 0) or 0)
                            total_output_tokens += int(getattr(usage2, "completion_tokens", 0) or 0)
                        content = retry_response.choices[0].message.content if retry_response.choices else ""
                    except Exception as exc:
                        counters["api_error"] += 1
                        LOGGER.error("Retry API error for %s: %s", entity["uri"], exc)
                        break
                else:
                    counters["json_parse_failed"] += 1
                    LOGGER.error("JSON parse failed after retry for %s", entity["uri"])
        if parsed is None:
            continue

        raw_aliases = parsed.get("aliases", [])
        if not isinstance(raw_aliases, list):
            counters["invalid_aliases_shape"] += 1
            continue
        counters["llm_aliases_before_filter"] += len(raw_aliases)

        existing_lower = {a.lower().strip() for a in existing_aliases}
        label_lower = entity.get("label", "").lower().strip()
        kept = []
        for alias in raw_aliases:
            if not isinstance(alias, str):
                counters["reject_non_string_alias"] += 1
                continue
            lowered = alias.strip().lower()
            if lowered in existing_lower:
                counters["reject_duplicate_existing_alias"] += 1
                continue
            if lowered in label_lower and lowered != label_lower:
                counters["reject_strict_substring_of_label"] += 1
                continue
            if label_lower and label_lower in lowered:
                remainder = lowered.replace(label_lower, " ").strip()
                if remainder and all(token in stopwords for token in tokenize(remainder)):
                    counters["reject_superstring_stopword_padding"] += 1
                    continue
            clean, reason = is_clean_alias_v2(lowered, entity.get("label", ""), stopwords, entity.get("type", ""))
            if not clean:
                counters[f"reject_{reason}"] += 1
                continue
            kept.append({"surface_raw": lowered, "source": "llm"})

        if len(kept) > 6:
            counters["llm_aliases_capped"] += len(kept) - 6
            kept = kept[:6]

        counters["llm_aliases_kept"] += len(kept)
        if kept:
            counters["entities_with_valid_llm_aliases"] += 1
            entity["aliases"] = list(entity.get("aliases", [])) + kept
        else:
            counters["entities_without_valid_llm_aliases"] += 1

    STEP3_PATH.parent.mkdir(parents=True, exist_ok=True)
    with STEP3_PATH.open("w", encoding="utf-8") as fout:
        for entity in entities:
            fout.write(json.dumps(entity, ensure_ascii=False) + "\n")

    total_tokens = total_input_tokens + total_output_tokens
    estimated_actual_cost = (total_input_tokens / 1_000_000) * 5 + (total_output_tokens / 1_000_000) * 15
    LOGGER.info("entities processed (classes + properties only)=%d", counters.get("entities_processed", 0))
    LOGGER.info("entities skipped (instances)=%d", counters.get("entities_skipped_instances", 0))
    LOGGER.info(
        "entities where LLM returned valid aliases=%d failed=%d",
        counters.get("entities_with_valid_llm_aliases", 0),
        counters.get("entities_without_valid_llm_aliases", 0) + counters.get("json_parse_failed", 0) + counters.get("api_error", 0),
    )
    LOGGER.info(
        "total LLM aliases added before filter=%d kept after filter=%d",
        counters.get("llm_aliases_before_filter", 0),
        counters.get("llm_aliases_kept", 0),
    )
    LOGGER.info("rejection_breakdown=%s", dict(sorted(counters.items())))
    LOGGER.info("total_tokens_consumed=%d input=%d output=%d", total_tokens, total_input_tokens, total_output_tokens)
    LOGGER.info("estimated_cost_usd=%.6f", estimated_actual_cost)

    sample = [e for e in entities if e.get("type") in {"class", "property"}][:5]
    LOGGER.info("sample_entities=%s", json.dumps(sample, ensure_ascii=False))
    LOGGER.info("Wrote step output to %s", STEP3_PATH)


if __name__ == "__main__":
    main()
