"""Tests for deterministic unit normalization and conversions."""

from __future__ import annotations

import pytest

from backend.units import convert_unit, normalize_unit, resolve_urdu_quantity


def test_normalize_darjan_and_paao() -> None:
    assert normalize_unit("darjan") == "dozen"
    assert normalize_unit("darzan") == "dozen"
    assert normalize_unit("درجن") == "dozen"
    assert normalize_unit("paao") == "paao"
    assert normalize_unit("pao") == "paao"
    assert normalize_unit("پاؤ") == "paao"
    assert normalize_unit("") == "unknown"


def test_dedh_dozen_and_darjan_conversions() -> None:
    qty = resolve_urdu_quantity("dedh")
    assert qty == 1.5

    # Sold per dozen -> remains 1.5 dozen
    res_dozen = convert_unit(qty, "darjan", "dozen")
    assert res_dozen.ok is True
    assert res_dozen.quantity == 1.5
    assert res_dozen.to_unit == "dozen"

    # Sold per pcs -> 1.5 dozen == 18 pcs
    res_pcs = convert_unit(qty, "dozen", "pcs")
    assert res_pcs.ok is True
    assert res_pcs.quantity == 18.0
    assert res_pcs.to_unit == "pcs"


def test_paao_conversions() -> None:
    res_kg = convert_unit(1, "paao", "kg")
    assert res_kg.ok is True
    assert res_kg.quantity == pytest.approx(0.25)

    res_g = convert_unit(1, "pao", "g")
    assert res_g.ok is True
    assert res_g.quantity == pytest.approx(250.0)


def test_metric_weight_and_volume_conversions() -> None:
    assert convert_unit(500, "g", "kg").quantity == pytest.approx(0.5)
    assert convert_unit(1.25, "kg", "g").quantity == pytest.approx(1250.0)
    assert convert_unit(250, "ml", "l").quantity == pytest.approx(0.25)
    assert convert_unit(2, "l", "ml").quantity == pytest.approx(2000.0)


def test_two_anday_vs_two_dozen_anday() -> None:
    # "2 anday" -> no unit -> unknown -> conflict!
    ambiguous = convert_unit(2, "", "dozen")
    assert ambiguous.ok is False
    assert ambiguous.conflict is True

    # "2 dozen anday" -> explicit dozen -> valid!
    explicit = convert_unit(2, "dozen", "dozen")
    assert explicit.ok is True
    assert explicit.conflict is False
    assert explicit.quantity == 2.0

    # "6 pcs anday" when sold per dozen -> 0.5 dozen
    half_dz = convert_unit(6, "pcs", "dozen", allow_pcs_dozen=True)
    assert half_dz.ok is True
    assert half_dz.quantity == pytest.approx(0.5)


def test_incompatible_unit_returns_conflict() -> None:
    res = convert_unit(2, "kg", "pack")
    assert res.ok is False
    assert res.conflict is True

    res_pcs_disallowed = convert_unit(6, "pcs", "dozen", allow_pcs_dozen=False)
    assert res_pcs_disallowed.ok is False
    assert res_pcs_disallowed.conflict is True
