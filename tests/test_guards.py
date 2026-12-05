"""Tests for ordered guardrails (first flag wins)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

from backend.config import ShopConfig
from backend.guards import compute_order_hash, evaluate_guards
from backend.models import Customer, GuardCandidateLine


def _get_customer(conn: sqlite3.Connection, customer_id: str) -> Customer:
    row = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
    return Customer(
        customer_id=row["customer_id"],
        phone=row["phone"],
        name=row["name"],
        name_ur=row["name_ur"],
        customer_type=row["customer_type"],
        credit_limit=row["credit_limit"],
        balance=row["balance"],
        is_new=bool(row["is_new"]),
        language_pref=row["language_pref"],
        created_at=row["created_at"],
    )


def test_guard_1_complaint_wins_over_credit_limit(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    cust = _get_customer(conn, "C1")
    lines = [GuardCandidateLine(sku="SUGAR-01", name="White Sugar", category="sugar", qty=2, unit="kg", catalog_unit="kg")]
    res = evaluate_guards(
        conn, config, cust, intent="complaint", lines=lines, order_total=999999.0
    )
    assert res.passed is False
    assert res.flag_name == "complaint_or_question"
    assert res.action == "route_to_owner_queue"


def test_guard_2_duplicate_within_120_seconds(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    cust = _get_customer(conn, "C1")
    now = datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)
    msg_hash = compute_order_hash(cust.phone, [("MILK-TRG", 2.0), ("SUGAR-01", 5.0)])
    # Hash must be order-independent across lines
    assert msg_hash == compute_order_hash(cust.phone, [("SUGAR-01", 5.0), ("MILK-TRG", 2.0)])

    conn.execute(
        """
        INSERT INTO messages (msg_id, sender, direction, msg_type, body, msg_hash, created_at)
        VALUES ('DUP-1', ?, 'inbound', 'text', '5kg sugar 2 tarang', ?, ?)
        """,
        (cust.phone, msg_hash, (now - timedelta(seconds=60)).isoformat()),
    )

    lines = [
        GuardCandidateLine(sku="SUGAR-01", name="White Sugar", category="sugar", qty=5, unit="kg", catalog_unit="kg"),
        GuardCandidateLine(sku="MILK-TRG", name="Tarang", category="dairy", qty=2, unit="pack", catalog_unit="pack"),
    ]
    res = evaluate_guards(conn, config, cust, intent="order", lines=lines, order_total=1265.0, now=now)
    assert res.passed is False
    assert res.flag_name == "duplicate_order"

    # Outside 120s window -> allowed
    later = now + timedelta(seconds=121)
    res_later = evaluate_guards(conn, config, cust, intent="order", lines=lines, order_total=1265.0, now=later)
    assert res_later.passed is True


def test_guard_3_quantity_sanity_household_vs_retailer(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    household = _get_customer(conn, "C1")
    retailer = _get_customer(conn, "C2")

    huge_sugar = [
        GuardCandidateLine(sku="SUGAR-01", name="White Sugar", category="sugar", qty=500, unit="kg", catalog_unit="kg")
    ]
    res = evaluate_guards(conn, config, household, intent="order", lines=huge_sugar, order_total=70000.0)
    assert res.passed is False
    assert res.flag_name == "quantity_sanity"
    assert res.message == "That is 500 kg. Did you mean 5 kg?"

    # 500 g sugar converts to 0.5 kg -> must NOT trigger quantity_sanity
    small_grams = [
        GuardCandidateLine(sku="SUGAR-01", name="White Sugar", category="sugar", qty=500, unit="g", catalog_unit="kg")
    ]
    res_g = evaluate_guards(conn, config, household, intent="order", lines=small_grams, order_total=72.5)
    assert res_g.passed is True

    # Retailer with 400 kg sugar (limit 500) -> passes sanity check
    retailer_sugar = [
        GuardCandidateLine(sku="SUGAR-01", name="White Sugar", category="sugar", qty=400, unit="kg", catalog_unit="kg")
    ]
    res_ret = evaluate_guards(conn, config, retailer, intent="order", lines=retailer_sugar, order_total=30000.0)
    assert res_ret.passed is True


def test_guard_4_eggs_unit_conflict(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    cust = _get_customer(conn, "C1")

    two_anday = [
        GuardCandidateLine(
            sku="EGG-01",
            name="Farm Eggs",
            category="eggs",
            qty=2,
            unit="unknown",
            catalog_unit="dozen",
            raw_text="2 anday",
        )
    ]
    res = evaluate_guards(conn, config, cust, intent="order", lines=two_anday, order_total=640.0)
    assert res.passed is False
    assert res.flag_name == "unit_conflict"
    assert res.message == "2 eggs or 2 dozen?"

    two_dozen_anday = [
        GuardCandidateLine(
            sku="EGG-01",
            name="Farm Eggs",
            category="eggs",
            qty=2,
            unit="dozen",
            catalog_unit="dozen",
            raw_text="2 dozen anday",
        )
    ]
    res_ok = evaluate_guards(conn, config, cust, intent="order", lines=two_dozen_anday, order_total=640.0)
    assert res_ok.passed is True


def test_guard_5_new_customer_large_credit_wins_over_credit_limit(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    new_cust = _get_customer(conn, "C3")  # is_new=1, credit_limit=10000
    lines = [
        GuardCandidateLine(sku="SUGAR-01", name="White Sugar", category="sugar", qty=20, unit="kg", catalog_unit="kg")
    ]
    # Exceeds BOTH new_customer_large_credit_threshold (5000) AND credit_limit (10000) -> Guard 5 wins
    res = evaluate_guards(conn, config, new_cust, intent="order", lines=lines, order_total=12000.0, payment_type="credit")
    assert res.passed is False
    assert res.flag_name == "new_customer_large_credit"
    assert res.action == "route_to_owner_queue"


def test_guard_6_credit_limit_exceeded_vs_cash(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    cust = _get_customer(conn, "C1")  # balance=1000, limit=5000
    lines = [
        GuardCandidateLine(sku="SUGAR-01", name="White Sugar", category="sugar", qty=20, unit="kg", catalog_unit="kg")
    ]
    res_credit = evaluate_guards(conn, config, cust, intent="order", lines=lines, order_total=4500.0, payment_type="credit")
    assert res_credit.passed is False
    assert res_credit.flag_name == "credit_limit_exceeded"
    assert res_credit.action == "route_to_owner_queue"

    res_cash = evaluate_guards(conn, config, cust, intent="order", lines=lines, order_total=4500.0, payment_type="cash")
    assert res_cash.passed is True
