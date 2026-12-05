"""Live stock checks, alias-group substitution, atomic deductions, and low-stock alerts."""

from __future__ import annotations

import sqlite3
from typing import Iterable

from backend.db import begin_immediate, utc_now_iso
from backend.models import StockCheckLine, StockCheckResult, SubstitutionOption
from backend.pricing import format_substitution_message, get_effective_base_price


def get_stock_item(conn: sqlite3.Connection, sku: str) -> sqlite3.Row | None:
    """Fetch a catalog+stock joined row for a SKU."""
    return conn.execute(
        """
        SELECT c.sku, c.name, c.name_ur, c.brand, c.category, c.alias_group,
               c.unit, c.base_price, c.daily_price, c.bulk_threshold,
               c.bulk_price, c.bulk_discount_pct, c.is_active,
               s.qty AS stock_qty, s.low_stock_threshold, s.updated_at
        FROM catalog c
        JOIN stock s ON s.sku = c.sku
        WHERE c.sku = ?
        """,
        (sku,),
    ).fetchone()


def find_alternatives_in_alias_group(
    conn: sqlite3.Connection,
    sku: str,
    required_qty: float,
    currency: str = "Rs",
) -> list[SubstitutionOption]:
    """Find active in-stock alternatives in the same alias_group with exact price diffs."""
    orig = get_stock_item(conn, sku)
    if orig is None or not orig["alias_group"]:
        return []

    orig_price = get_effective_base_price(orig["base_price"], orig["daily_price"])
    rows = conn.execute(
        """
        SELECT c.sku, c.name, c.unit, c.base_price, c.daily_price, s.qty AS stock_qty
        FROM catalog c
        JOIN stock s ON s.sku = c.sku
        WHERE c.alias_group = ?
          AND c.sku != ?
          AND c.is_active = 1
          AND s.qty >= ?
        ORDER BY COALESCE(c.daily_price, c.base_price) ASC, s.qty DESC
        """,
        (orig["alias_group"], sku, float(required_qty)),
    ).fetchall()

    options: list[SubstitutionOption] = []
    for r in rows:
        alt_price = get_effective_base_price(r["base_price"], r["daily_price"])
        diff_unit, diff_total, msg = format_substitution_message(
            original_name=orig["name"],
            original_unit_price=orig_price,
            alternative_name=r["name"],
            alternative_unit_price=alt_price,
            qty=required_qty,
            currency=currency,
        )
        options.append(
            SubstitutionOption(
                original_sku=orig["sku"],
                original_name=orig["name"],
                alternative_sku=r["sku"],
                alternative_name=r["name"],
                alternative_unit=r["unit"],
                available_qty=float(r["stock_qty"]),
                original_price=orig_price,
                alternative_price=alt_price,
                price_diff_per_unit=diff_unit,
                price_diff_total=diff_total,
                message=msg,
            )
        )
    return options


def check_lines_stock(
    conn: sqlite3.Connection,
    lines: Iterable[tuple[str, float]],
    currency: str = "Rs",
) -> StockCheckResult:
    """Check live stock for requested (sku, qty) pairs; suggest alternatives on shortage."""
    # Aggregate requested qty per SKU in case a SKU appears multiple times
    aggregated: dict[str, float] = {}
    order_of_skus: list[str] = []
    for sku, qty in lines:
        if sku not in aggregated:
            aggregated[sku] = 0.0
            order_of_skus.append(sku)
        aggregated[sku] += float(qty)

    checked_lines: list[StockCheckLine] = []
    shortage_lines: list[StockCheckLine] = []

    for sku in order_of_skus:
        req_qty = aggregated[sku]
        row = get_stock_item(conn, sku)
        if row is None:
            line = StockCheckLine(
                sku=sku,
                name=sku,
                requested_qty=req_qty,
                available_qty=0.0,
                ok=False,
                shortfall=req_qty,
                alternatives=[],
            )
            checked_lines.append(line)
            shortage_lines.append(line)
            continue

        avail = float(row["stock_qty"])
        ok = avail >= req_qty
        shortfall = round(max(0.0, req_qty - avail), 6)
        alts = (
            []
            if ok
            else find_alternatives_in_alias_group(conn, sku, req_qty, currency=currency)
        )
        line = StockCheckLine(
            sku=sku,
            name=row["name"],
            requested_qty=req_qty,
            available_qty=avail,
            ok=ok,
            shortfall=shortfall,
            alternatives=alts,
        )
        checked_lines.append(line)
        if not ok:
            shortage_lines.append(line)

    return StockCheckResult(
        all_ok=len(shortage_lines) == 0,
        lines=checked_lines,
        shortage_lines=shortage_lines,
    )


def deduct_stock_atomic(
    conn: sqlite3.Connection,
    lines: Iterable[tuple[str, float]],
    in_existing_tx: bool = False,
) -> tuple[bool, list[str]]:
    """Atomically deduct stock using UPDATE ... WHERE sku=? AND qty >= ?.

    If any line fails (rowcount == 0), rolls back (when owning the transaction)
    and returns (False, [failed_skus]).
    """
    now = utc_now_iso()
    items = [(sku, float(qty)) for sku, qty in lines]

    def _run() -> tuple[bool, list[str]]:
        for sku, qty in items:
            if qty <= 0:
                return False, [sku]
            cur = conn.execute(
                """
                UPDATE stock
                SET qty = ROUND(qty - ?, 6), updated_at = ?
                WHERE sku = ? AND qty >= ?
                """,
                (qty, now, sku, qty),
            )
            if cur.rowcount == 0:
                return False, [sku]
        return True, []

    if in_existing_tx:
        return _run()

    conn.execute("BEGIN IMMEDIATE")
    try:
        ok, failed = _run()
        if not ok:
            conn.execute("ROLLBACK")
            return False, failed
        conn.execute("COMMIT")
        return True, []
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def apply_stock_deltas_atomic(
    conn: sqlite3.Connection,
    deltas: Iterable[tuple[str, float]],
    in_existing_tx: bool = False,
) -> tuple[bool, list[str]]:
    """Apply stock deltas inside one transaction.

    delta > 0 means deduct more stock (requires qty >= delta).
    delta < 0 means return stock back to inventory.
    """
    now = utc_now_iso()
    items = [(sku, float(delta)) for sku, delta in deltas if abs(float(delta)) > 1e-9]

    def _run() -> tuple[bool, list[str]]:
        for sku, delta in items:
            if delta > 0:
                cur = conn.execute(
                    """
                    UPDATE stock
                    SET qty = ROUND(qty - ?, 6), updated_at = ?
                    WHERE sku = ? AND qty >= ?
                    """,
                    (delta, now, sku, delta),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE stock
                    SET qty = ROUND(qty + ?, 6), updated_at = ?
                    WHERE sku = ?
                    """,
                    (abs(delta), now, sku),
                )
            if cur.rowcount == 0:
                return False, [sku]
        return True, []

    if in_existing_tx:
        return _run()

    with begin_immediate(conn):
        ok, failed = _run()
        if not ok:
            raise ValueError(f"Insufficient stock for delta on SKU(s): {failed}")
    return True, []


def get_low_stock_alerts(conn: sqlite3.Connection) -> list[dict]:
    """Return all active SKUs where live stock qty <= low_stock_threshold."""
    rows = conn.execute(
        """
        SELECT c.sku, c.name, c.name_ur, c.unit, s.qty, s.low_stock_threshold, s.updated_at
        FROM stock s
        JOIN catalog c ON c.sku = s.sku
        WHERE c.is_active = 1 AND s.qty <= s.low_stock_threshold
        ORDER BY s.qty ASC, c.name ASC
        """
    ).fetchall()
    return [dict(r) for r in rows]
