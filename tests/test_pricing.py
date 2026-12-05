"""Tests for deterministic pricing, bulk discounts, credit checks, and substitution diffs."""

from __future__ import annotations

import pytest

from backend.pricing import (
    calculate_line_price,
    calculate_order_totals,
    check_credit_limit,
    format_substitution_message,
)


def test_daily_price_overrides_base_price() -> None:
    res = calculate_line_price(sku="SUGAR-01", qty=2, base_price=150, daily_price=145)
    assert res.base_unit_price == 145.0
    assert res.effective_unit_price == 145.0
    assert res.bulk_applied is False
    assert res.line_total == 290.0


def test_bulk_price_and_percentage_discount() -> None:
    below = calculate_line_price(
        sku="SUGAR-01", qty=10, base_price=150, daily_price=145, bulk_threshold=25, bulk_price=140
    )
    assert below.bulk_applied is False
    assert below.line_total == 1450.0

    at_threshold = calculate_line_price(
        sku="SUGAR-01", qty=25, base_price=150, daily_price=145, bulk_threshold=25, bulk_price=140
    )
    assert at_threshold.bulk_applied is True
    assert at_threshold.effective_unit_price == 140.0
    assert at_threshold.discount_amount == 125.0
    assert at_threshold.line_total == 3500.0

    pct_bulk = calculate_line_price(
        sku="EGG-01", qty=10, base_price=320, bulk_threshold=10, bulk_discount_pct=5.0
    )
    assert pct_bulk.bulk_applied is True
    assert pct_bulk.effective_unit_price == pytest.approx(304.0)
    assert pct_bulk.line_total == pytest.approx(3040.0)


def test_order_totals_aggregation() -> None:
    l1 = calculate_line_price("SUGAR-01", 25, 150, daily_price=145, bulk_threshold=25, bulk_price=140)
    l2 = calculate_line_price("MILK-TRG", 2, 270)
    totals = calculate_order_totals([l1, l2])
    assert totals.subtotal == pytest.approx(25 * 145 + 2 * 270)
    assert totals.discount_total == pytest.approx(125.0)
    assert totals.total == pytest.approx(3500.0 + 540.0)


def test_credit_limit_check() -> None:
    ok_exact = check_credit_limit(balance=1000, order_total=4000, credit_limit=5000)
    assert ok_exact.allowed is True
    assert ok_exact.projected_balance == 5000.0
    assert ok_exact.excess == 0.0

    over = check_credit_limit(balance=1000, order_total=4001, credit_limit=5000)
    assert over.allowed is False
    assert over.projected_balance == 5001.0
    assert over.excess == 1.0


def test_substitution_price_difference_message() -> None:
    diff_unit, diff_total, msg = format_substitution_message(
        original_name="Olper's",
        original_unit_price=290,
        alternative_name="Tarang",
        alternative_unit_price=270,
        qty=3,
    )
    assert diff_unit == -20.0
    assert diff_total == -60.0
    assert msg == "Olper's is out of stock. Tarang is Rs 20 cheaper. OK?"

    diff_up, _, msg_up = format_substitution_message(
        original_name="Tarang",
        original_unit_price=270,
        alternative_name="MilkPak",
        alternative_unit_price=295,
    )
    assert diff_up == 25.0
    assert msg_up == "Tarang is out of stock. MilkPak is Rs 25 more expensive. OK?"
