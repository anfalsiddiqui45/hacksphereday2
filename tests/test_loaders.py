"""Tests for /data startup loaders (CSV and JSON)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from backend.config import get_data_dir
from backend.loaders import load_all_data


def test_load_csv_and_json_from_data_dir(db_conn: sqlite3.Connection, sample_data_dir: Path) -> None:
    counts, config = load_all_data(db_conn, sample_data_dir)

    assert counts["catalog"] == 4
    assert counts["stock"] == 4
    assert counts["customers"] == 3
    assert counts["messages"] == 1
    assert config.shop_name == "Test Kiryana"
    assert config.duplicate_window_seconds == 120

    sugar = db_conn.execute("SELECT * FROM catalog WHERE sku = 'SUGAR-01'").fetchone()
    assert sugar is not None
    assert sugar["daily_price"] == 145.0
    assert json.loads(sugar["aliases"]) == ["cheeni", "sugar"]

    # Idempotent message loading on second startup
    counts_again, _ = load_all_data(db_conn, sample_data_dir, overwrite_stock=False)
    assert counts_again["messages"] == 0


def test_load_json_swapped_judge_files(db_conn: sqlite3.Connection, tmp_path: Path) -> None:
    """Verify judges can swap CSVs for JSON files with completely different data."""
    d = tmp_path / "judge_data"
    d.mkdir()

    (d / "catalog.json").write_text(
        json.dumps([
            {
                "sku": "J-01",
                "name": "Judge Item",
                "aliases": ["jitem", "test item"],
                "unit": "kg",
                "price": 200,
                "category": "grains",
            }
        ]),
        encoding="utf-8",
    )
    (d / "daily_prices.json").write_text(
        json.dumps([{"sku": "J-01", "daily_price": 185}]),
        encoding="utf-8",
    )
    (d / "stock.json").write_text(
        json.dumps([{"sku": "J-01", "quantity": 55}]),
        encoding="utf-8",
    )
    (d / "customers.json").write_text(
        json.dumps([
            {
                "id": "JC-1",
                "phone": "+923110000000",
                "name": "Judge Customer",
                "customer_type": "retailer",
                "credit_limit": 20000,
                "balance": 0,
            }
        ]),
        encoding="utf-8",
    )

    counts, _ = load_all_data(db_conn, d)
    assert counts["catalog"] == 1
    assert counts["daily_prices"] == 1
    assert counts["stock"] == 1
    assert counts["customers"] == 1

    item = db_conn.execute("SELECT base_price, daily_price FROM catalog WHERE sku = 'J-01'").fetchone()
    assert item["base_price"] == 200.0
    assert item["daily_price"] == 185.0

    stk = db_conn.execute("SELECT qty FROM stock WHERE sku = 'J-01'").fetchone()
    assert stk["qty"] == 55.0


def test_load_repo_data_directory_and_schema_tables(db_conn: sqlite3.Connection) -> None:
    repo_data = get_data_dir()
    counts, _ = load_all_data(db_conn, repo_data)
    assert counts["catalog"] >= 1
    assert counts["stock"] >= 1
    assert counts["customers"] >= 1

    tables = {
        row["name"]
        for row in db_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    expected_tables = {
        "catalog",
        "customers",
        "orders",
        "order_items",
        "order_versions",
        "customer_item_stats",
        "corrections",
        "term_cache",
        "messages",
        "conversation_state",
        "stock",
        "traces",
        "owner_queue",
    }
    assert expected_tables.issubset(tables)
