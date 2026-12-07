"""Pydantic models for bundle routing and decomposition I/O."""

from __future__ import annotations

from pydantic import BaseModel


class PropertyDef(BaseModel):
    predicate: str
    domain: str
    range: str
    note: str | None = None


class Bundle(BaseModel):
    name: str
    description: str
    keywords: list[str]
    classes: list[str]
    properties: list[PropertyDef]
    named_individuals: list[str] = []


class Entity(BaseModel):
    surface: str
    iri: str
    type_iri: str


class SubQuestion(BaseModel):
    step: int
    sub_question: str
    entities: list[str]
    expected_anchor_type: str
    expected_property_or_relation: str
    expected_tail_type: str
    subject_change: bool = False
    count_target: bool = False
    notes: str = ""


class Decomposition(BaseModel):
    question: str
    bundles_used: list[str]
    decomposition: list[SubQuestion]


class ValidationReport(BaseModel):
    step: int
    predicate: str
    valid: bool
    reason: str = ""


class SelectedBundles(BaseModel):
    names: list[str]
    scores: dict[str, float]
    weak_signal: bool
    applied_rules: list[str]

