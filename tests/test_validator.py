from __future__ import annotations

from kgqa_decomposer.validation.sparql_validator import SparqlValidator


def test_household_has_address_valid():
    validator = SparqlValidator("tests/fixtures/mini_kg.ttl")
    report = validator.validate_hop("gci-shelters-owl:Household", "icontact-owl:hasAddress", "icontact-owl:Address")
    assert report.valid is True


def test_person_has_address_invalid():
    validator = SparqlValidator("tests/fixtures/mini_kg.ttl")
    report = validator.validate_hop("person:Person", "icontact-owl:hasAddress", "icontact-owl:Address")
    assert report.valid is False


def test_address_has_street_literal_valid():
    validator = SparqlValidator("tests/fixtures/mini_kg.ttl")
    report = validator.validate_hop("icontact-owl:Address", "icontact-owl:hasStreet", "xsd:string")
    assert report.valid is True


def test_person_birthdate_value_node_valid():
    validator = SparqlValidator("tests/fixtures/mini_kg.ttl")
    report = validator.validate_hop("person:Person", "schema1:birthDate", "time:Instant")
    assert report.valid is True


def test_instant_inxsd_date_valid():
    validator = SparqlValidator("tests/fixtures/mini_kg.ttl")
    report = validator.validate_hop("time:Instant", "time:inXSDDate", "xsd:date")
    assert report.valid is True

