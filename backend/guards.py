"""Ordered deterministic guardrails (first flag wins)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone

from backend.config import ShopConfig
from backend.models import Customer, GuardCandidateLine, GuardResult, IntentEnum
from backend.pricing import check_credit_limit, format_amount
from backend.units import convert_unit, normalize_unit


def compute_order_hash(sender: str, items: list[tuple[str, float]]) -> str:
    """Compute deterministic hash(sender + sorted(sku, qty)) for duplicate detection."""
    normalized = sorted((str(sku), round(float(qty), 4)) for sku, qty in items)
    payload = json.dumps({"sender": str(sender).strip(), "items": normalized}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_iso(ts: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _suggest_typo_quantity(qty: float, max_qty: float) -> float:
    """Suggest a plausible intended quantity when qty exceeds customer-type max."""
    if qty <= 0:
        return 1.0
    for divisor in (100.0, 10.0):
        candidate = qty / divisor
        if 0 < candidate <= max_qty:
            return round(candidate, 2)
    return max_qty


def _is_egg_item(line: GuardCandidateLine) -> bool:
    cat = (line.category or "").strip().lower()
    name = (line.name or "").strip().lower()
    raw = (line.raw_text or "").strip().lower()
    if cat in {"egg", "eggs"}:
        return True
    keywords = ("egg", "eggs", "anda", "anday", "ande")
    return any(kw in name or kw in raw for kw in keywords)


def evaluate_guards(
    conn: sqlite3.Connection,
    config: ShopConfig,
    customer: Customer,
    intent: str,
    lines: list[GuardCandidateLine],
    order_total: float,
    payment_type: str = "credit",
    now: datetime | None = None,
) -> GuardResult:
    """Run all 6 guardrails in strict order; the first triggered guardrail wins.

    Order:
    1. complaint/question intent -> route to owner queue
    2. duplicate order hash within duplicate_window_seconds (120s)
    3. quantity sanity per customer_type/SKU/category from config
    4. unit conflict (eggs with no unit and implausible count, or unconvertible unit)
    5. new number + large credit order -> owner approval queue
    6. credit limit exceeded -> owner approval queue
    """
    current_time = now or datetime.now(timezone.utc)

    # 1. Complaint / Question intent -> route to owner queue
    if intent in {IntentEnum.COMPLAINT.value, IntentEnum.QUESTION.value}:
        return GuardResult(
            passed=False,
            flag_name="complaint_or_question",
            action="route_to_owner_queue",
            queue_type="complaint_or_question",
            message="I have forwarded your message to the shop owner, who will respond shortly.",
            details={"intent": intent},
        )

    # 2. Duplicate detection within window (default 120s)
    if lines:
        order_hash = compute_order_hash(
            customer.phone,
            [(line.sku, line.qty) for line in lines],
        )
        rows = conn.execute(
            """
            SELECT msg_id, created_at
            FROM messages
            WHERE sender = ? AND msg_hash = ? AND direction = 'inbound'
            ORDER BY created_at DESC
            LIMIT 5
            """,
            (customer.phone, order_hash),
        ).fetchall()
        window = timedelta(seconds=config.duplicate_window_seconds)
        for row in rows:
            prev_dt = _parse_iso(row["created_at"])
            if prev_dt is not None and (current_time - prev_dt) <= window:
                return GuardResult(
                    passed=False,
                    flag_name="duplicate_order",
                    action="ask_customer",
                    queue_type="duplicate_order",
                    message=(
                        "You sent this same order a moment ago. "
                        "Should I place it again or ignore the duplicate?"
                    ),
                    details={
                        "msg_hash": order_hash,
                        "previous_msg_id": row["msg_id"],
                        "window_seconds": config.duplicate_window_seconds,
                    },
                )

    # 3. Quantity sanity per customer_type from config
    type_limits = config.quantity_limits.get(customer.customer_type)
    for line in lines:
        if type_limits is not None:
            max_allowed = type_limits.by_sku.get(
                line.sku,
                type_limits.by_category.get(
                    (line.category or "").lower(),
                    type_limits.default_max,
                ),
            )
            effective_qty = line.qty
            unit_label = line.catalog_unit or normalize_unit(line.unit)
            if line.catalog_unit:
                conv = convert_unit(line.qty, line.unit, line.catalog_unit)
                if conv.ok:
                    effective_qty = conv.quantity
                    unit_label = conv.to_unit

            if effective_qty > max_allowed:
                suggested = _suggest_typo_quantity(effective_qty, max_allowed)
                qty_str = format_amount(effective_qty)
                sug_str = format_amount(suggested)
                return GuardResult(
                    passed=False,
                    flag_name="quantity_sanity",
                    action="ask_customer",
                    message=f"That is {qty_str} {unit_label}. Did you mean {sug_str} {unit_label}?",
                    details={
                        "sku": line.sku,
                        "qty": effective_qty,
                        "max_allowed": max_allowed,
                        "suggested_qty": suggested,
                        "customer_type": customer.customer_type,
                    },
                )

    # 4. Unit conflict (eggs with no unit and implausible count, or unit conversion mismatch)
    for line in lines:
        norm_req_unit = normalize_unit(line.unit)
        norm_cat_unit = normalize_unit(line.catalog_unit) if line.catalog_unit else ""

        if _is_egg_item(line) and norm_req_unit == "unknown":
            if line.qty < config.egg_implausible_count_threshold or line.qty != int(line.qty):
                qty_str = format_amount(line.qty)
                return GuardResult(
                    passed=False,
                    flag_name="unit_conflict",
                    action="ask_customer",
                    message=f"{qty_str} eggs or {qty_str} dozen?",
                    details={"sku": line.sku, "qty": line.qty, "unit": norm_req_unit},
                )

        if norm_cat_unit and norm_cat_unit != "unknown":
            conv = convert_unit(line.qty, line.unit, norm_cat_unit)
            if not conv.ok:
                return GuardResult(
                    passed=False,
                    flag_name="unit_conflict",
                    action="ask_customer",
                    message=(
                        f"Please clarify the unit for {line.name or line.sku} "
                        f"(sold in {norm_cat_unit})."
                    ),
                    details={
                        "sku": line.sku,
                        "from_unit": conv.from_unit,
                        "to_unit": conv.to_unit,
                        "reason": conv.reason,
                    },
                )

    # 5. New number + large credit order -> owner approval queue
    if (
        customer.is_new
        and payment_type == "credit"
        and order_total >= config.new_customer_large_credit_threshold
    ):
        return GuardResult(
            passed=False,
            flag_name="new_customer_large_credit",
            action="route_to_owner_queue",
            queue_type="new_customer_large_credit",
            message=(
                "Your order has been sent to the shop owner for credit approval "
                "because this is a new account."
            ),
            details={
                "order_total": round(order_total, 2),
                "threshold": config.new_customer_large_credit_threshold,
            },
        )

    # 6. Credit limit exceeded -> owner approval queue
    if payment_type == "credit":
        credit_res = check_credit_limit(
            balance=customer.balance,
            order_total=order_total,
            credit_limit=customer.credit_limit,
        )
        if not credit_res.allowed:
            return GuardResult(
                passed=False,
                flag_name="credit_limit_exceeded",
                action="route_to_owner_queue",
                queue_type="credit_limit_exceeded",
                message=(
                    "Your credit limit would be exceeded by this order. "
                    "Sent to the shop owner for approval."
                ),
                details={
                    "balance": credit_res.current_balance,
                    "order_total": credit_res.order_total,
                    "projected_balance": credit_res.projected_balance,
                    "credit_limit": credit_res.credit_limit,
                    "excess": credit_res.excess,
                },
            )

    return GuardResult(passed=True)
