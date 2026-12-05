"""Tests for live stock checks, alias-group alternatives, and atomic transactions."""

from __future__ import annotations

import sqlite3

import pytest

from backend.config import ShopConfig
from backend.stock import (
    apply_stock_deltas_atomic,
    check_lines_stock,
    deduct_stock_atomic,
    find_alternatives_in_alias_group,
    get_low_stock_alerts,
    get_stock_item,
)


def test_live_stock_check_and_substitution(loaded_db: tuple[sqlite3.Connection, ShopConfig]) -> None:
    conn, _ = loaded_db
    result = check_lines_stock(conn, [("MILK-OLP", 5), ("SUGAR-01", 10)])

    assert result.all_ok is False
    assert len(result.shortage_lines) == 1
    short = result.shortage_lines[0]
    assert short.sku == "MILK-OLP"
    assert short.shortfall == 5.0
    assert len(short.alternatives) == 1

    alt = short.alternatives[0]
    assert alt.alternative_sku == "MILK-TRG"
    assert alt.price_diff_per_unit == -20.0
    assert alt.message == "Olper's is out of stock. Tarang is Rs 20 cheaper. OK?"


def test_atomic_deduction_commits_and_rolls_back_on_shortage(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db

    # Line 1 has stock (SUGAR-01=100), line 2 exceeds stock (MILK-TRG=30, asking 50)
    ok, failed = deduct_stock_atomic(conn, [("SUGAR-01", 10), ("MILK-TRG", 50)])
    assert ok is False
    assert failed == ["MILK-TRG"]

    # Verify full rollback: SUGAR-01 must still be 100!
    sugar_row = get_stock_item(conn, "SUGAR-01")
    assert sugar_row["stock_qty"] == 100.0

    # Valid atomic deduction succeeds
    ok2, failed2 = deduct_stock_atomic(conn, [("SUGAR-01", 10), ("MILK-TRG", 5)])
    assert ok2 is True
    assert failed2 == []
    assert get_stock_item(conn, "SUGAR-01")["stock_qty"] == 90.0
    assert get_stock_item(conn, "MILK-TRG")["stock_qty"] == 25.0


def test_stock_deltas_return_and_deduct(loaded_db: tuple[sqlite3.Connection, ShopConfig]) -> None:
    conn, _ = loaded_db
    # Return 5 to MILK-TRG (30 -> 35), take 10 from SUGAR-01 (100 -> 90)
    ok, _ = apply_stock_deltas_atomic(conn, [("MILK-TRG", -5), ("SUGAR-01", 10)])
    assert ok is True
    assert get_stock_item(conn, "MILK-TRG")["stock_qty"] == 35.0
    assert get_stock_item(conn, "SUGAR-01")["stock_qty"] == 90.0


def test_low_stock_alerts(loaded_db: tuple[sqlite3.Connection, ShopConfig]) -> None:
    conn, _ = loaded_db
    alerts = get_low_stock_alerts(conn)
    alert_skus = {row["sku"] for row in alerts}
    # MILK-OLP (0 <= 5) and EGG-01 (4 <= 6)
    assert alert_skus == {"MILK-OLP", "EGG-01"}


def test_find_alternatives_excludes_insufficient_stock(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db
    # Tarang only has 30, so asking for 40 returns no viable alternatives
    alts = find_alternatives_in_alias_group(conn, "MILK-OLP", required_qty=40)
    assert alts == []
