"""Startup data loaders for catalog, stock, customers, messages, and daily prices."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

from backend.config import ShopConfig, get_data_dir, load_shop_config
from backend.db import begin_immediate, utc_now_iso


def _read_records(data_dir: Path, stem: str) -> list[dict[str, Any]]:
    """Load records from `<stem>.csv` or `<stem>.json` inside data_dir."""
    csv_path = data_dir / f"{stem}.csv"
    json_path = data_dir / f"{stem}.json"

    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return [dict(row) for row in reader]

    if json_path.exists():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [dict(item) for item in raw]
        if isinstance(raw, dict):
            # Support wrapped object e.g. {"items": [...]}
            for val in raw.values():
                if isinstance(val, list):
                    return [dict(item) for item in val]
        raise ValueError(f"Unsupported JSON structure in {json_path}")

    return []


def _to_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    return float(val)


def _to_int_bool(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return 1 if val else 0
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "y"}:
        return 1
    if s in {"0", "false", "no", "n"}:
        return 0
    return int(float(s))


def _parse_aliases(val: Any) -> list[str]:
    if val is None or val == "":
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    sep = "|" if "|" in s else ","
    return [part.strip() for part in s.split(sep) if part.strip()]


def load_catalog(conn: sqlite3.Connection, data_dir: Path) -> int:
    """Load catalog items from catalog.csv or catalog.json into SQLite."""
    rows = _read_records(data_dir, "catalog")
    if not rows:
        return 0

    count = 0
    with begin_immediate(conn):
        for r in rows:
            sku = str(r.get("sku", "")).strip()
            if not sku:
                continue
            name = str(r.get("name", "")).strip()
            name_ur = str(r.get("name_ur", "") or "").strip()
            brand = str(r.get("brand", "") or "").strip()
            category = str(r.get("category", "") or "").strip().lower()
            aliases = json.dumps(_parse_aliases(r.get("aliases")), ensure_ascii=False)
            alias_group = str(r.get("alias_group", "") or "").strip()
            unit = str(r.get("unit", "pcs") or "pcs").strip().lower()
            base_price = _to_float(r.get("base_price") if r.get("base_price") not in (None, "") else r.get("price"), 0.0)
            daily_price = _to_float(r.get("daily_price"), None)
            bulk_threshold = _to_float(r.get("bulk_threshold"), None)
            bulk_price = _to_float(r.get("bulk_price"), None)
            bulk_discount_pct = _to_float(r.get("bulk_discount_pct"), None)
            is_active = _to_int_bool(r.get("is_active"), 1)

            conn.execute(
                """
                INSERT INTO catalog (
                    sku, name, name_ur, brand, category, aliases, alias_group,
                    unit, base_price, daily_price, bulk_threshold, bulk_price,
                    bulk_discount_pct, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sku) DO UPDATE SET
                    name = excluded.name,
                    name_ur = excluded.name_ur,
                    brand = excluded.brand,
                    category = excluded.category,
                    aliases = excluded.aliases,
                    alias_group = excluded.alias_group,
                    unit = excluded.unit,
                    base_price = excluded.base_price,
                    daily_price = COALESCE(excluded.daily_price, catalog.daily_price),
                    bulk_threshold = excluded.bulk_threshold,
                    bulk_price = excluded.bulk_price,
                    bulk_discount_pct = excluded.bulk_discount_pct,
                    is_active = excluded.is_active
                """,
                (
                    sku, name, name_ur, brand, category, aliases, alias_group,
                    unit, base_price, daily_price, bulk_threshold, bulk_price,
                    bulk_discount_pct, is_active,
                ),
            )
            count += 1
    return count


def load_daily_prices(conn: sqlite3.Connection, data_dir: Path) -> int:
    """Optionally load daily_prices.csv or daily_prices.json and update catalog."""
    rows = _read_records(data_dir, "daily_prices")
    if not rows:
        return 0

    count = 0
    with begin_immediate(conn):
        for r in rows:
            sku = str(r.get("sku", "")).strip()
            daily_price = _to_float(r.get("daily_price") if r.get("daily_price") not in (None, "") else r.get("price"), None)
            if not sku or daily_price is None:
                continue
            cur = conn.execute(
                "UPDATE catalog SET daily_price = ? WHERE sku = ?",
                (daily_price, sku),
            )
            if cur.rowcount:
                count += 1
    return count


def load_stock(
    conn: sqlite3.Connection,
    data_dir: Path,
    default_low_stock_threshold: float = 5.0,
    overwrite: bool = True,
) -> int:
    """Load stock rows from stock.csv or stock.json."""
    rows = _read_records(data_dir, "stock")
    if not rows:
        return 0

    now = utc_now_iso()
    count = 0
    with begin_immediate(conn):
        for r in rows:
            sku = str(r.get("sku", "")).strip()
            if not sku:
                continue
            qty = _to_float(r.get("qty") if r.get("qty") not in (None, "") else r.get("quantity"), 0.0)
            threshold = _to_float(r.get("low_stock_threshold"), default_low_stock_threshold)
            if overwrite:
                conn.execute(
                    """
                    INSERT INTO stock (sku, qty, low_stock_threshold, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(sku) DO UPDATE SET
                        qty = excluded.qty,
                        low_stock_threshold = excluded.low_stock_threshold,
                        updated_at = excluded.updated_at
                    """,
                    (sku, qty, threshold, now),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO stock (sku, qty, low_stock_threshold, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(sku) DO NOTHING
                    """,
                    (sku, qty, threshold, now),
                )
            count += 1
    return count


def load_customers(conn: sqlite3.Connection, data_dir: Path) -> int:
    """Load customer records from customers.csv or customers.json."""
    rows = _read_records(data_dir, "customers")
    if not rows:
        return 0

    now = utc_now_iso()
    count = 0
    with begin_immediate(conn):
        for r in rows:
            phone = str(r.get("phone", "") or r.get("sender", "")).strip()
            customer_id = str(r.get("customer_id", "") or r.get("id", "") or phone).strip()
            if not customer_id or not phone:
                continue
            name = str(r.get("name", phone) or phone).strip()
            name_ur = str(r.get("name_ur", "") or "").strip()
            customer_type = str(r.get("customer_type", "household") or "household").strip().lower()
            credit_limit = _to_float(r.get("credit_limit"), 0.0)
            balance = _to_float(r.get("balance"), 0.0)
            is_new = _to_int_bool(r.get("is_new"), 0)
            language_pref = str(r.get("language_pref", "roman_urdu") or "roman_urdu").strip()
            created_at = str(r.get("created_at", "") or now).strip()

            conn.execute(
                """
                INSERT INTO customers (
                    customer_id, phone, name, name_ur, customer_type,
                    credit_limit, balance, is_new, language_pref, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(customer_id) DO UPDATE SET
                    phone = excluded.phone,
                    name = excluded.name,
                    name_ur = excluded.name_ur,
                    customer_type = excluded.customer_type,
                    credit_limit = excluded.credit_limit,
                    balance = excluded.balance,
                    is_new = excluded.is_new,
                    language_pref = excluded.language_pref
                """,
                (
                    customer_id, phone, name, name_ur, customer_type,
                    credit_limit, balance, is_new, language_pref, created_at,
                ),
            )
            count += 1
    return count


def load_messages(conn: sqlite3.Connection, data_dir: Path) -> int:
    """Load seed messages from messages.json or messages.csv."""
    rows = _read_records(data_dir, "messages")
    if not rows:
        return 0

    now = utc_now_iso()
    count = 0
    with begin_immediate(conn):
        for idx, r in enumerate(rows, start=1):
            msg_id = str(r.get("msg_id", "") or f"SEED-{idx:04d}").strip()
            sender = str(r.get("sender", "") or r.get("phone", "")).strip()
            if not sender:
                continue
            direction = str(r.get("direction", "inbound") or "inbound").strip().lower()
            msg_type = str(r.get("msg_type", "text") or "text").strip().lower()
            body = str(r.get("body", "") or r.get("text", "") or "").strip()
            media_path = r.get("media_path")
            transcript = r.get("transcript")
            msg_hash = r.get("msg_hash")
            order_id = r.get("order_id")
            created_at = str(r.get("created_at", "") or now).strip()

            cur = conn.execute(
                """
                INSERT OR IGNORE INTO messages (
                    msg_id, sender, direction, msg_type, body,
                    media_path, transcript, msg_hash, order_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id, sender, direction, msg_type, body,
                    media_path, transcript, msg_hash, order_id, created_at,
                ),
            )
            if cur.rowcount:
                count += 1
    return count


def load_all_data(
    conn: sqlite3.Connection,
    data_dir: str | Path | None = None,
    overwrite_stock: bool = True,
) -> tuple[dict[str, int], ShopConfig]:
    """Load config and all /data datasets into SQLite at startup."""
    resolved = get_data_dir(data_dir)
    config = load_shop_config(resolved)

    catalog_count = load_catalog(conn, resolved)
    daily_count = load_daily_prices(conn, resolved)
    stock_count = load_stock(
        conn,
        resolved,
        default_low_stock_threshold=config.default_low_stock_threshold,
        overwrite=overwrite_stock,
    )
    customers_count = load_customers(conn, resolved)
    messages_count = load_messages(conn, resolved)

    counts = {
        "catalog": catalog_count,
        "daily_prices": daily_count,
        "stock": stock_count,
        "customers": customers_count,
        "messages": messages_count,
    }
    return counts, config
