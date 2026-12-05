"""Shared pytest fixtures for ShopBot Phase 1 tests."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import pytest

from backend.config import ShopConfig
from backend.db import get_connection, init_db
from backend.loaders import load_all_data


@pytest.fixture
def db_conn(tmp_path: Path) -> sqlite3.Connection:
    """Create a fresh temporary SQLite database initialized with schema.sql."""
    db_file = tmp_path / "test_shopbot.db"
    conn = get_connection(db_file)
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture
def sample_data_dir(tmp_path: Path) -> Path:
    """Create an isolated temporary /data directory with CSV/JSON fixtures."""
    d = tmp_path / "data"
    d.mkdir()

    with (d / "catalog.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sku", "name", "name_ur", "brand", "category", "aliases", "alias_group",
            "unit", "base_price", "daily_price", "bulk_threshold", "bulk_price",
            "bulk_discount_pct", "is_active",
        ])
        writer.writerow([
            "MILK-OLP", "Olper's", "اولپرز", "Olper's", "dairy", "olpers|milk|doodh", "milk_1l",
            "pack", "290", "", "12", "275", "", "1",
        ])
        writer.writerow([
            "MILK-TRG", "Tarang", "ترنگ", "Tarang", "dairy", "tarang|milk|doodh", "milk_1l",
            "pack", "270", "", "12", "255", "", "1",
        ])
        writer.writerow([
            "SUGAR-01", "White Sugar", "چینی", "Desi", "sugar", "cheeni|sugar", "sugar_kg",
            "kg", "150", "145", "25", "140", "", "1",
        ])
        writer.writerow([
            "EGG-01", "Farm Eggs", "انڈے", "Desi", "eggs", "anday|eggs|anda", "eggs_dz",
            "dozen", "320", "", "10", "", "5", "1",
        ])

    with (d / "stock.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sku", "qty", "low_stock_threshold"])
        writer.writerow(["MILK-OLP", "0", "5"])
        writer.writerow(["MILK-TRG", "30", "5"])
        writer.writerow(["SUGAR-01", "100", "10"])
        writer.writerow(["EGG-01", "4", "6"])

    with (d / "customers.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "customer_id", "phone", "name", "name_ur", "customer_type",
            "credit_limit", "balance", "is_new", "language_pref",
        ])
        writer.writerow(["C1", "+923001111111", "Ayesha", "عائشہ", "household", "5000", "1000", "0", "roman_urdu"])
        writer.writerow(["C2", "+923002222222", "Tariq Store", "طارق سٹور", "retailer", "50000", "10000", "0", "roman_urdu"])
        writer.writerow(["C3", "+923003333333", "New Buyer", "نیا گاہک", "household", "10000", "0", "1", "english"])

    (d / "messages.json").write_text(
        json.dumps([
            {
                "msg_id": "M1",
                "sender": "+923001111111",
                "direction": "inbound",
                "msg_type": "text",
                "body": "2 kg cheeni",
                "created_at": "2026-12-05T06:00:00+00:00",
            }
        ]),
        encoding="utf-8",
    )

    (d / "config.json").write_text(
        json.dumps({
            "shop_name": "Test Kiryana",
            "currency": "Rs",
            "duplicate_window_seconds": 120,
            "new_customer_large_credit_threshold": 5000,
            "default_low_stock_threshold": 5,
            "egg_implausible_count_threshold": 12,
            "quantity_limits": {
                "household": {
                    "by_category": {"sugar": 25, "eggs": 10},
                    "by_sku": {},
                    "default_max": 30,
                },
                "retailer": {
                    "by_category": {"sugar": 500},
                    "by_sku": {},
                    "default_max": 500,
                },
            },
        }),
        encoding="utf-8",
    )
    return d


@pytest.fixture
def loaded_db(db_conn: sqlite3.Connection, sample_data_dir: Path) -> tuple[sqlite3.Connection, ShopConfig]:
    """Load sample_data_dir into db_conn and return (conn, config)."""
    _, config = load_all_data(db_conn, sample_data_dir)
    return db_conn, config
