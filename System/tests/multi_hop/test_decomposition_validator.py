from __future__ import annotations

from multi_hop.decomposition_validator import validate_decomposition


def test_empty_list_invalid() -> None:
    ok, err = validate_decomposition([], ["mehdi mouline"])
    assert ok is False
    assert err is not None


def test_sq1_with_empty_entities_invalid() -> None:
    ok, err = validate_decomposition(
        [{"text": "What is the birth date?", "entities": []}],
        ["mehdi mouline"],
    )
    assert ok is False
    assert "sq_1 must contain at least one named entity" in str(err)


def test_sq1_with_valid_entity_is_valid() -> None:
    ok, err = validate_decomposition(
        [{"text": "What is the birth date of mehdi mouline?", "entities": ["mehdi mouline"]}],
        ["mehdi mouline"],
    )
    assert ok is True
    assert err is None


def test_sq2_with_empty_entities_is_valid() -> None:
    ok, err = validate_decomposition(
        [
            {"text": "Which individual belongs to household family 0018?", "entities": ["household family 0018"]},
            {"text": "What is the address of that individual?", "entities": []},
        ],
        ["household family 0018"],
    )
    assert ok is True
    assert err is None


def test_entity_not_in_original_is_invalid() -> None:
    ok, err = validate_decomposition(
        [{"text": "What is the birth date of mehdi mouline?", "entities": ["mehdi mouline"]}],
        ["other person"],
    )
    assert ok is False
    assert "not present in the original question's named entities" in str(err)


def test_all_valid_with_mixed_empty_non_empty_entities() -> None:
    ok, err = validate_decomposition(
        [
            {"text": "Which member belongs to household family 0035?", "entities": ["household family 0035"]},
            {"text": "What is the address of that member?", "entities": []},
            {"text": "What is the building number of 5 rue agdal rabat?", "entities": ["5 rue agdal rabat"]},
        ],
        ["household family 0035", "5 rue agdal rabat"],
    )
    assert ok is True
    assert err is None


def test_missing_text_or_entities_key_is_invalid() -> None:
    ok, err = validate_decomposition(
        [{"text": "What is the birth date of mehdi mouline?"}],
        ["mehdi mouline"],
    )
    assert ok is False
    assert "missing required keys" in str(err)


def test_non_list_entities_is_invalid() -> None:
    ok, err = validate_decomposition(
        [{"text": "What is the birth date of mehdi mouline?", "entities": "mehdi mouline"}],
        ["mehdi mouline"],
    )
    assert ok is False
    assert "invalid 'entities' (not a list)" in str(err)
