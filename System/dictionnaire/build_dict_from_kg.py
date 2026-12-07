import importlib.util
import json
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rdflib import RDF, RDFS, OWL, Graph, Literal, URIRef

sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(level=logging.INFO, format="[step1] %(levelname)s: %(message)s", stream=sys.stdout)
LOGGER = logging.getLogger("step1")

ROOT_DIR = Path(__file__).resolve().parents[2]
KG_PATH = ROOT_DIR / "Application" / "ontology" / "covid_inferred.ttl"
OUTPUT_PATH = ROOT_DIR / "System" / "dictionnaire" / "kg_dict_step1_kg.jsonl"
WHITELIST_PATH = Path(r"C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\NL and SPARQL template\kgqa_whitelist.py")

spec = importlib.util.spec_from_file_location("kgqa_whitelist", WHITELIST_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Unable to create whitelist import spec from {WHITELIST_PATH}")
kgqa_whitelist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kgqa_whitelist)

ALLOWED_CLASS_LOCALNAMES = kgqa_whitelist.ALLOWED_CLASS_LOCALNAMES
ALLOWED_PROPERTY_LOCALNAMES = kgqa_whitelist.ALLOWED_PROPERTY_LOCALNAMES
EXCLUDED_CLASS_LOCALNAMES = kgqa_whitelist.EXCLUDED_CLASS_LOCALNAMES
CLASS_LABELS = kgqa_whitelist.CLASS_LABELS
PROPERTY_LABELS = kgqa_whitelist.PROPERTY_LABELS
INDIVIDUAL_LABELS = kgqa_whitelist.INDIVIDUAL_LABELS
is_allowed_class = kgqa_whitelist.is_allowed_class
is_allowed_property = kgqa_whitelist.is_allowed_property
is_excluded_class = kgqa_whitelist.is_excluded_class
uri_local_name = kgqa_whitelist.uri_local_name

PROPERTY_TYPE_URIS = {OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty}
META_TYPE_LOCALS = {"NamedIndividual", "Thing", "Class"}
ALLOWED_PROPERTY_NAMESPACES = {
    "http://ontology.eil.utoronto.ca/icity/COVID#",
    "http://ontology.eil.utoronto.ca/icity/Person/",
    "http://ontology.eil.utoronto.ca/icity/Household/",
    "http://ontology.eil.utoronto.ca/icontact.owl#",
    "http://ontology.eil.utoronto.ca/icity/Change/",
    "http://ontology.eil.utoronto.ca/icity/Activity/",
    "http://ontology.eil.utoronto.ca/icity/OM/",
    "http://ontology.eil.utoronto.ca/ISO21972/iso21972#",
    "http://schema.org/",
    "http://www.w3.org/2006/time#",
    "https://w3id.org/codo#",
}


def camel_underscore_split(local_name: str) -> str:
    text = local_name.replace("_", " ")
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def literal_best(graph: Graph, subject: URIRef, predicate: URIRef) -> str:
    literals = [obj for obj in graph.objects(subject, predicate) if isinstance(obj, Literal)]
    if not literals:
        return ""
    for lit in literals:
        if str(lit.language or "").lower() == "en":
            return str(lit)
    return str(literals[0])


def class_depth(graph: Graph, class_uri: URIRef, cache: dict[str, int]) -> int:
    key = str(class_uri)
    if key in cache:
        return cache[key]
    parents = [p for p in graph.objects(class_uri, RDFS.subClassOf) if isinstance(p, URIRef)]
    if not parents:
        cache[key] = 0
        return 0
    parent_depths = []
    for parent in parents:
        if parent == OWL.Thing:
            parent_depths.append(1)
        else:
            parent_depths.append(1 + class_depth(graph, parent, cache))
    cache[key] = max(parent_depths) if parent_depths else 0
    return cache[key]


def choose_most_specific_type(graph: Graph, candidates: list[URIRef], depth_cache: dict[str, int]) -> URIRef | None:
    if not candidates:
        return None
    scored = [(class_depth(graph, uri, depth_cache), str(uri), uri) for uri in candidates]
    max_depth = max(score for score, _, _ in scored)
    tied = [item for item in scored if item[0] == max_depth]
    tied.sort(key=lambda x: x[1])
    return tied[0][2]


def ensure_whitelist_loadable() -> None:
    if not WHITELIST_PATH.is_file():
        raise FileNotFoundError(f"Whitelist file not found at: {WHITELIST_PATH}")
    LOGGER.info(
        "Whitelist loaded: %d allowed classes, %d allowed properties",
        len(ALLOWED_CLASS_LOCALNAMES),
        len(ALLOWED_PROPERTY_LOCALNAMES),
    )


def is_allowed_property_with_namespace(uri: str) -> bool:
    if not is_allowed_property(uri):
        return False
    return any(uri.startswith(ns) for ns in ALLOWED_PROPERTY_NAMESPACES)


def main() -> None:
    ensure_whitelist_loadable()
    if not KG_PATH.is_file():
        raise FileNotFoundError(f"KG file not found: {KG_PATH}")

    graph = Graph()
    graph.parse(str(KG_PATH), format="turtle")
    LOGGER.info("Parsed graph with %d triples from %s", len(graph), KG_PATH)

    prefix_map = dict(graph.namespaces())
    LOGGER.info("Detected %d runtime prefixes from TTL declarations", len(prefix_map))

    types_by_subject: dict[URIRef, set[URIRef]] = defaultdict(set)
    declared_property_uris: set[URIRef] = set()
    predicate_uris: set[URIRef] = set()
    all_uri_locals: set[str] = set()
    uri_candidates_by_local: dict[str, set[URIRef]] = defaultdict(set)

    for s, p, o in graph:
        if isinstance(s, URIRef):
            all_uri_locals.add(uri_local_name(str(s)))
            uri_candidates_by_local[uri_local_name(str(s))].add(s)
        if isinstance(p, URIRef):
            all_uri_locals.add(uri_local_name(str(p)))
            predicate_uris.add(p)
            uri_candidates_by_local[uri_local_name(str(p))].add(p)
        if isinstance(o, URIRef):
            all_uri_locals.add(uri_local_name(str(o)))
            uri_candidates_by_local[uri_local_name(str(o))].add(o)
        if p == RDF.type and isinstance(s, URIRef) and isinstance(o, URIRef):
            types_by_subject[s].add(o)
            if o in PROPERTY_TYPE_URIS:
                declared_property_uris.add(s)

    entities: list[dict] = []
    depth_cache: dict[str, int] = {}
    fallback_counter = Counter()

    class_subjects = {
        s
        for s, ts in types_by_subject.items()
        if OWL.Class in ts or RDFS.Class in ts
    }
    collected_class_locals = {uri_local_name(str(uri)) for uri in class_subjects}
    missing_class_locals_for_recovery = sorted(ALLOWED_CLASS_LOCALNAMES - collected_class_locals)
    for local_name in missing_class_locals_for_recovery:
        candidates = sorted(uri_candidates_by_local.get(local_name, set()), key=lambda uri: str(uri))
        selected_candidate = None
        for candidate in candidates:
            has_label = any(True for _ in graph.objects(candidate, RDFS.label))
            appears_as_type_object = any(True for _ in graph.subjects(RDF.type, candidate))
            if has_label or appears_as_type_object:
                selected_candidate = candidate
                break
        if selected_candidate is not None:
            class_subjects.add(selected_candidate)
            LOGGER.info(
                "Recovered missing class local_name=%s using uri=%s",
                local_name,
                str(selected_candidate),
            )
    property_subjects = set(declared_property_uris)
    property_subjects.update({p for p in predicate_uris if is_allowed_property_with_namespace(str(p))})

    all_subjects = set(types_by_subject.keys()) | class_subjects | property_subjects
    seen_uris: set[str] = set()

    for subj in all_subjects:
        if not isinstance(subj, URIRef):
            continue
        uri = str(subj)
        type_set = types_by_subject.get(subj, set())
        entity_type = None
        declared_in_ttl = True
        parent_class_uri = None

        if subj in class_subjects:
            if not is_allowed_class(uri):
                continue
            entity_type = "class"
            direct_whitelisted_parents = []
            for parent in graph.objects(subj, RDFS.subClassOf):
                if isinstance(parent, URIRef) and uri_local_name(str(parent)) in ALLOWED_CLASS_LOCALNAMES:
                    direct_whitelisted_parents.append(parent)
            selected_parent = choose_most_specific_type(graph, direct_whitelisted_parents, depth_cache)
            parent_class_uri = str(selected_parent) if selected_parent is not None else None
        elif subj in property_subjects:
            if not is_allowed_property_with_namespace(uri):
                continue
            entity_type = "property"
            declared_in_ttl = subj in declared_property_uris
        else:
            if not type_set:
                continue
            instance_types = []
            for t in type_set:
                local = uri_local_name(str(t))
                if local in META_TYPE_LOCALS:
                    continue
                if local in EXCLUDED_CLASS_LOCALNAMES:
                    continue
                if local in ALLOWED_CLASS_LOCALNAMES:
                    instance_types.append(t)
            if not instance_types:
                continue
            entity_type = "instance"
            selected_type = choose_most_specific_type(graph, instance_types, depth_cache)
            parent_class_uri = str(selected_type) if selected_type is not None else None

        if entity_type is None:
            continue
        if uri in seen_uris:
            continue
        seen_uris.add(uri)

        label = literal_best(graph, subj, RDFS.label)
        if not label:
            local_name = uri_local_name(uri)
            if entity_type == "class" and local_name in CLASS_LABELS:
                label = CLASS_LABELS[local_name]
                fallback_counter[1] += 1
            elif entity_type == "property" and local_name in PROPERTY_LABELS:
                label = PROPERTY_LABELS[local_name]
                fallback_counter[2] += 1
            elif entity_type == "instance" and local_name in INDIVIDUAL_LABELS:
                label = INDIVIDUAL_LABELS[local_name]
                fallback_counter[3] += 1
            else:
                label = camel_underscore_split(local_name)
                fallback_counter[4] += 1

        description = literal_best(graph, subj, RDFS.comment)
        if not description:
            description = literal_best(graph, subj, URIRef("http://www.w3.org/2004/02/skos/core#definition"))

        entry = {
            "uri": uri,
            "label": label,
            "type": entity_type,
            "parent_class_uri": parent_class_uri,
            "description": description,
            "aliases": [{"surface_raw": label, "source": "label"}],
        }
        if entity_type == "property":
            entry["declared_in_ttl"] = declared_in_ttl
        entities.append(entry)

    uri_counter = Counter(entity["uri"] for entity in entities)
    duplicate_uris = [uri for uri, count in uri_counter.items() if count >= 2]
    if duplicate_uris:
        deduped_entities = []
        seen = set()
        for entity in entities:
            if entity["uri"] in seen:
                LOGGER.warning("Duplicate URI in assembled entities, dropping later occurrence: %s", entity["uri"])
                continue
            seen.add(entity["uri"])
            deduped_entities.append(entity)
        entities = deduped_entities

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as fout:
        for entity in entities:
            fout.write(json.dumps(entity, ensure_ascii=False) + "\n")

    by_type = Counter(entity["type"] for entity in entities)
    step1_class_localnames = {uri_local_name(entity["uri"]) for entity in entities if entity["type"] == "class"}
    step1_property_localnames = {uri_local_name(entity["uri"]) for entity in entities if entity["type"] == "property"}
    missing_classes = sorted(ALLOWED_CLASS_LOCALNAMES - step1_class_localnames)
    extra_classes = sorted(step1_class_localnames - ALLOWED_CLASS_LOCALNAMES)
    missing_properties = sorted(ALLOWED_PROPERTY_LOCALNAMES - step1_property_localnames)
    extra_properties = sorted(step1_property_localnames - ALLOWED_PROPERTY_LOCALNAMES)

    undeclared_properties = sorted(
        entity["uri"]
        for entity in entities
        if entity["type"] == "property" and not entity.get("declared_in_ttl", True)
    )

    LOGGER.info("total_entities_extracted=%d", len(entities))
    LOGGER.info(
        "breakdown classes=%d properties=%d instances=%d",
        by_type.get("class", 0),
        by_type.get("property", 0),
        by_type.get("instance", 0),
    )
    LOGGER.info("missing_whitelisted_classes=%s", missing_classes)
    LOGGER.info("missing_whitelisted_properties=%s", missing_properties)
    LOGGER.info("extra_extracted_classes=%s", extra_classes)
    LOGGER.info("extra_extracted_properties=%s", extra_properties)
    LOGGER.info(
        "label_fallback_counts level1=%d level2=%d level3=%d level4=%d",
        fallback_counter.get(1, 0),
        fallback_counter.get(2, 0),
        fallback_counter.get(3, 0),
        fallback_counter.get(4, 0),
    )
    if duplicate_uris:
        LOGGER.warning("duplicate_uri_count=%d duplicate_uris=%s", len(duplicate_uris), duplicate_uris)
    else:
        LOGGER.info("duplicate_uri_count=0")
    LOGGER.info("allowed_properties_used_but_not_declared_count=%d", len(undeclared_properties))
    if undeclared_properties:
        LOGGER.warning("allowed_properties_used_but_not_declared=%s", undeclared_properties)

    random.seed(42)
    for kind in ["class", "property", "instance"]:
        typed = [e for e in entities if e["type"] == kind]
        sample = random.sample(typed, min(5, len(typed))) if typed else []
        LOGGER.info("sample_%s_records=%s", kind, json.dumps(sample, ensure_ascii=False))

    LOGGER.info("Wrote step output to %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
