from __future__ import annotations

from kgqa_decomposer.schema_bundles.builder import BundleBuilder
from kgqa_decomposer.schema_bundles.registry import BundleRegistry


def test_builder_writes_canonical_bundles_from_mini_kg(tmp_path):
    ttl_path = "tests/fixtures/mini_kg.ttl"
    bundles_path = tmp_path / "bundles.json"

    builder = BundleBuilder(ttl_path=ttl_path, bundles_path=bundles_path)
    builder.build()

    registry = BundleRegistry(bundles_path)
    bundles = registry.load()
    names = {bundle.name for bundle in bundles}

    expected = {
        "address",
        "person_identity",
        "household_membership",
        "health_state",
        "covid_test",
        "vaccination",
        "contact",
        "symptoms",
        "inferred_classes",
        "core",
    }
    assert names == expected


def test_address_bundle_has_household_domain(tmp_path):
    ttl_path = "tests/fixtures/mini_kg.ttl"
    bundles_path = tmp_path / "bundles.json"

    builder = BundleBuilder(ttl_path=ttl_path, bundles_path=bundles_path)
    builder.build()

    registry = BundleRegistry(bundles_path)
    address_bundle = next(bundle for bundle in registry.load() if bundle.name == "address")
    has_address = next(prop for prop in address_bundle.properties if prop.predicate == "icontact-owl:hasAddress")

    assert has_address.domain == "gci-shelters-owl:Household"
    assert has_address.domain != "person:Person"

