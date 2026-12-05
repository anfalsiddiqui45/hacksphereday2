"""Deterministic unit normalization and canonical conversions."""

from __future__ import annotations

import re

from backend.models import UnitConversionResult, UnitEnum

UNIT_ALIASES: dict[str, str] = {
    "kg": UnitEnum.KG.value,
    "kgs": UnitEnum.KG.value,
    "kilo": UnitEnum.KG.value,
    "kilos": UnitEnum.KG.value,
    "kilogram": UnitEnum.KG.value,
    "kilograms": UnitEnum.KG.value,
    "کلو": UnitEnum.KG.value,
    "g": UnitEnum.G.value,
    "gm": UnitEnum.G.value,
    "gms": UnitEnum.G.value,
    "gram": UnitEnum.G.value,
    "grams": UnitEnum.G.value,
    "گرام": UnitEnum.G.value,
    "l": UnitEnum.L.value,
    "ltr": UnitEnum.L.value,
    "ltrs": UnitEnum.L.value,
    "liter": UnitEnum.L.value,
    "liters": UnitEnum.L.value,
    "litre": UnitEnum.L.value,
    "litres": UnitEnum.L.value,
    "لیٹر": UnitEnum.L.value,
    "ml": UnitEnum.ML.value,
    "milliliter": UnitEnum.ML.value,
    "milliliters": UnitEnum.ML.value,
    "millilitre": UnitEnum.ML.value,
    "millilitres": UnitEnum.ML.value,
    "pcs": UnitEnum.PCS.value,
    "pc": UnitEnum.PCS.value,
    "piece": UnitEnum.PCS.value,
    "pieces": UnitEnum.PCS.value,
    "unit": UnitEnum.PCS.value,
    "units": UnitEnum.PCS.value,
    "dana": UnitEnum.PCS.value,
    "dane": UnitEnum.PCS.value,
    "adad": UnitEnum.PCS.value,
    "dozen": UnitEnum.DOZEN.value,
    "dozens": UnitEnum.DOZEN.value,
    "doz": UnitEnum.DOZEN.value,
    "dz": UnitEnum.DOZEN.value,
    "darjan": UnitEnum.DOZEN.value,
    "darzan": UnitEnum.DOZEN.value,
    "darjen": UnitEnum.DOZEN.value,
    "درجن": UnitEnum.DOZEN.value,
    "pack": UnitEnum.PACK.value,
    "packs": UnitEnum.PACK.value,
    "pkt": UnitEnum.PACK.value,
    "pkts": UnitEnum.PACK.value,
    "packet": UnitEnum.PACK.value,
    "packets": UnitEnum.PACK.value,
    "box": UnitEnum.PACK.value,
    "carton": UnitEnum.PACK.value,
    "پیکٹ": UnitEnum.PACK.value,
    "paao": UnitEnum.PAAO.value,
    "pao": UnitEnum.PAAO.value,
    "paa": UnitEnum.PAAO.value,
    "pav": UnitEnum.PAAO.value,
    "پاؤ": UnitEnum.PAAO.value,
    "unknown": UnitEnum.UNKNOWN.value,
}

# Canonical conversion factors: (from_unit, to_unit) -> multiplier
CANONICAL_CONVERSIONS: dict[tuple[str, str], float] = {
    ("paao", "kg"): 0.25,
    ("paao", "g"): 250.0,
    ("g", "kg"): 0.001,
    ("kg", "g"): 1000.0,
    ("ml", "l"): 0.001,
    ("l", "ml"): 1000.0,
    ("pcs", "dozen"): 1.0 / 12.0,
    ("dozen", "pcs"): 12.0,
}

# Common Roman Urdu / Urdu quantity words for deterministic validation & parsing helpers
URDU_NUMBER_WORDS: dict[str, float] = {
    "ek": 1.0,
    "aik": 1.0,
    "ik": 1.0,
    "do": 2.0,
    "teen": 3.0,
    "char": 4.0,
    "paanch": 5.0,
    "panch": 5.0,
    "chhe": 6.0,
    "che": 6.0,
    "saat": 7.0,
    "aath": 8.0,
    "nau": 9.0,
    "das": 10.0,
    "aadha": 0.5,
    "adha": 0.5,
    "aadhi": 0.5,
    "adhi": 0.5,
    "half": 0.5,
    "sawa": 1.25,
    "dedh": 1.5,
    "derh": 1.5,
    "dhai": 2.5,
    "adhaai": 2.5,
    "pauna": 0.75,
    "pona": 0.75,
    "saadhe teen": 3.5,
    "sadhe teen": 3.5,
    "saadhe char": 4.5,
    "sadhe char": 4.5,
}


def normalize_unit(unit_raw: str | None) -> str:
    """Normalize a raw unit string (English, Roman Urdu, Urdu) to canonical UnitEnum value."""
    if not unit_raw:
        return UnitEnum.UNKNOWN.value
    cleaned = re.sub(r"[.\s]+", " ", str(unit_raw).strip().lower())
    if not cleaned:
        return UnitEnum.UNKNOWN.value
    return UNIT_ALIASES.get(cleaned, UnitEnum.UNKNOWN.value)


def convert_unit(
    quantity: float,
    from_unit_raw: str | None,
    to_catalog_unit_raw: str,
    allow_pcs_dozen: bool = True,
) -> UnitConversionResult:
    """Convert quantity from requested unit to the catalog item's unit.

    Returns ok=False, conflict=True when units are unknown or incompatible.
    """
    from_unit = normalize_unit(from_unit_raw)
    to_unit = normalize_unit(to_catalog_unit_raw)

    if quantity <= 0:
        return UnitConversionResult(
            ok=False,
            quantity=quantity,
            from_unit=from_unit,
            to_unit=to_unit,
            conflict=True,
            reason=f"Quantity must be positive, got {quantity}.",
        )

    if from_unit == UnitEnum.UNKNOWN.value or to_unit == UnitEnum.UNKNOWN.value:
        return UnitConversionResult(
            ok=False,
            quantity=quantity,
            from_unit=from_unit,
            to_unit=to_unit,
            conflict=True,
            reason=f"Missing or unknown unit ('{from_unit_raw or ''}'); expected '{to_unit}'.",
        )

    if from_unit == to_unit:
        return UnitConversionResult(
            ok=True,
            quantity=round(float(quantity), 6),
            from_unit=from_unit,
            to_unit=to_unit,
            conflict=False,
        )

    if (from_unit, to_unit) in {("pcs", "dozen"), ("dozen", "pcs")} and not allow_pcs_dozen:
        return UnitConversionResult(
            ok=False,
            quantity=quantity,
            from_unit=from_unit,
            to_unit=to_unit,
            conflict=True,
            reason=f"Cannot convert '{from_unit}' to '{to_unit}' for this item.",
        )

    factor = CANONICAL_CONVERSIONS.get((from_unit, to_unit))
    if factor is None:
        return UnitConversionResult(
            ok=False,
            quantity=quantity,
            from_unit=from_unit,
            to_unit=to_unit,
            conflict=True,
            reason=f"Unit mismatch: cannot convert '{from_unit}' to '{to_unit}'.",
        )

    converted = round(float(quantity) * factor, 6)
    return UnitConversionResult(
        ok=True,
        quantity=converted,
        from_unit=from_unit,
        to_unit=to_unit,
        conflict=False,
    )


def resolve_urdu_quantity(quantity_raw: str) -> float | None:
    """Resolve simple numeric strings or Urdu quantity words like 'dedh', 'dhai', 'sawa', 'aadha'."""
    cleaned = re.sub(r"\s+", " ", str(quantity_raw).strip().lower())
    if not cleaned:
        return None
    if cleaned in URDU_NUMBER_WORDS:
        return URDU_NUMBER_WORDS[cleaned]
    try:
        return float(cleaned)
    except ValueError:
        return None
