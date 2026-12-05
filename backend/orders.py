"""Conversation state machine, atomic order confirmation, versioning, and post-confirmation edits."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from typing import Any, Callable

from rapidfuzz import fuzz

from backend.config import ShopConfig
from backend.db import begin_immediate, utc_now_iso
from backend.guards import compute_order_hash, evaluate_guards
from backend.llm import (
    extract_message,
    phrase_reply,
    save_term_cache,
)
from backend.matcher import (
    get_last_confirmed_order,
    match_item,
    record_owner_correction,
    update_customer_item_stats,
)
from backend.models import (
    CatalogItem,
    Customer,
    EditAction,
    ExtractedLine,
    ExtractionResult,
    GuardCandidateLine,
    IntentEnum,
    PendingLine,
    PendingQuestion,
    PipelineResponse,
    UnitEnum,
)
from backend.pricing import (
    calculate_line_price_for_item,
    calculate_order_totals,
    check_credit_limit,
    format_amount,
)
from backend.sender import WhatsAppRegistry, validate_and_resolve_sender
from backend.stock import (
    apply_stock_deltas_atomic,
    check_lines_stock,
    deduct_stock_atomic,
    find_alternatives_in_alias_group,
    get_low_stock_alerts,
)
from backend.traces import log_trace, new_trace_id
from backend.units import convert_unit, normalize_unit, resolve_urdu_quantity

WsCallback = Callable[[dict[str, Any]], None]

AFFIRMATIVE_WORDS = {
    "yes", "y", "ok", "okay", "haan", "han", "hanji", "haanji", "ji",
    "confirm", "confirmed", "theek", "thik", "bilkul", "same", "done",
    "kar dein", "bhej dein", "ok hai", "theek hai", "haan ji",
}
NEGATIVE_WORDS = {"no", "n", "nahi", "nahin", "na", "cancel", "mat", "rehne dein", "chhodo"}


def _norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _is_affirmative(text: str) -> bool:
    n = _norm(text).strip(".!,?")
    if n in AFFIRMATIVE_WORDS:
        return True
    return any(n.startswith(w + " ") for w in ("yes", "haan", "han", "ok", "confirm", "ji"))


def _is_negative(text: str) -> bool:
    n = _norm(text).strip(".!,?")
    if n in NEGATIVE_WORDS:
        return True
    return any(n.startswith(w + " ") for w in ("no", "nahi", "nahin", "cancel"))


def _emit_ws(ws_callback: WsCallback | None, payload: dict[str, Any]) -> None:
    if ws_callback is not None:
        ws_callback(payload)


def _fetch_catalog_item(conn: sqlite3.Connection, sku: str) -> CatalogItem | None:
    row = conn.execute("SELECT * FROM catalog WHERE sku = ? AND is_active = 1", (sku,)).fetchone()
    if row is None:
        return None
    return CatalogItem(
        sku=row["sku"],
        name=row["name"],
        name_ur=row["name_ur"],
        brand=row["brand"],
        category=row["category"],
        aliases=json.loads(row["aliases"] or "[]"),
        alias_group=row["alias_group"],
        unit=row["unit"],
        base_price=float(row["base_price"]),
        daily_price=float(row["daily_price"]) if row["daily_price"] is not None else None,
        bulk_threshold=float(row["bulk_threshold"]) if row["bulk_threshold"] is not None else None,
        bulk_price=float(row["bulk_price"]) if row["bulk_price"] is not None else None,
        bulk_discount_pct=(
            float(row["bulk_discount_pct"]) if row["bulk_discount_pct"] is not None else None
        ),
        is_active=bool(row["is_active"]),
    )


def _fetch_customer(conn: sqlite3.Connection, customer_id: str) -> Customer:
    row = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown customer_id: {customer_id}")
    return Customer(
        customer_id=row["customer_id"],
        phone=row["phone"],
        name=row["name"],
        name_ur=row["name_ur"],
        customer_type=row["customer_type"],
        credit_limit=float(row["credit_limit"]),
        balance=float(row["balance"]),
        is_new=bool(row["is_new"]),
        language_pref=row["language_pref"],
        created_at=row["created_at"],
    )


def _save_message(
    conn: sqlite3.Connection,
    sender: str,
    direction: str,
    msg_type: str,
    body: str,
    media_path: str | None = None,
    transcript: str | None = None,
    msg_hash: str | None = None,
    order_id: str | None = None,
) -> str:
    msg_id = f"MSG-{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()
    conn.execute(
        """
        INSERT INTO messages (
            msg_id, sender, direction, msg_type, body,
            media_path, transcript, msg_hash, order_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (msg_id, sender, direction, msg_type, body, media_path, transcript, msg_hash, order_id, now),
    )
    return msg_id


def _load_conversation_state(
    conn: sqlite3.Connection,
    customer_id: str,
    phone: str,
) -> tuple[str | None, PendingQuestion | None, list[PendingLine], str | None]:
    row = conn.execute(
        "SELECT * FROM conversation_state WHERE customer_id = ?",
        (customer_id,),
    ).fetchone()
    if row is None:
        return None, None, [], None
    pq = (
        PendingQuestion.model_validate_json(row["pending_question_json"])
        if row["pending_question_json"]
        else None
    )
    lines = [PendingLine.model_validate(x) for x in json.loads(row["pending_lines_json"] or "[]")]
    return row["active_order_id"], pq, lines, row["last_intent"]


def _save_conversation_state(
    conn: sqlite3.Connection,
    customer_id: str,
    phone: str,
    active_order_id: str | None,
    pending_question: PendingQuestion | None,
    pending_lines: list[PendingLine],
    last_intent: str | None,
) -> None:
    now = utc_now_iso()
    pq_json = pending_question.model_dump_json() if pending_question else None
    lines_json = json.dumps([l.model_dump() for l in pending_lines], ensure_ascii=False)
    conn.execute(
        """
        INSERT INTO conversation_state (
            customer_id, phone, active_order_id, pending_question_json,
            pending_lines_json, last_intent, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(customer_id) DO UPDATE SET
            phone = excluded.phone,
            active_order_id = excluded.active_order_id,
            pending_question_json = excluded.pending_question_json,
            pending_lines_json = excluded.pending_lines_json,
            last_intent = excluded.last_intent,
            updated_at = excluded.updated_at
        """,
        (customer_id, phone, active_order_id, pq_json, lines_json, last_intent, now),
    )


def _enqueue_owner_decision(
    conn: sqlite3.Connection,
    customer_id: str,
    queue_type: str,
    reason: str,
    payload: dict[str, Any],
    order_id: str | None = None,
) -> int:
    now = utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO owner_queue (
            customer_id, order_id, queue_type, reason, payload_json, status, created_at
        ) VALUES (?, ?, ?, ?, ?, 'pending', ?)
        """,
        (customer_id, order_id, queue_type, reason, json.dumps(payload, ensure_ascii=False), now),
    )
    return int(cur.lastrowid)


def _upsert_draft_order(
    conn: sqlite3.Connection,
    customer_id: str,
    existing_order_id: str | None,
    status: str,
    lines: list[PendingLine],
    payment_type: str = "credit",
    delivery_date: str | None = None,
) -> tuple[str, float, float, float]:
    """Create or update an unconfirmed draft order (`new` or `needs_clarification`)."""
    now = utc_now_iso()
    order_id = existing_order_id
    if order_id:
        row = conn.execute("SELECT status FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if row is None or row["status"] not in {"new", "needs_clarification"}:
            order_id = None
    if not order_id:
        order_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"

    priced_results = []
    ready_lines = [l for l in lines if l.sku and l.converted_qty and l.converted_qty > 0]
    for l in ready_lines:
        cat_item = _fetch_catalog_item(conn, l.sku)
        if cat_item is None:
            continue
        lp = calculate_line_price_for_item(cat_item, float(l.converted_qty))
        l.base_unit_price = lp.base_unit_price
        l.unit_price = lp.effective_unit_price
        l.bulk_applied = lp.bulk_applied
        l.line_total = lp.line_total
        priced_results.append((l, lp))

    totals = calculate_order_totals([lp for _, lp in priced_results])

    with begin_immediate(conn):
        conn.execute(
            """
            INSERT INTO orders (
                order_id, customer_id, status, current_version, subtotal,
                discount_total, total, payment_type, delivery_date, created_at, updated_at
            ) VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(order_id) DO UPDATE SET
                status = excluded.status,
                subtotal = excluded.subtotal,
                discount_total = excluded.discount_total,
                total = excluded.total,
                payment_type = excluded.payment_type,
                delivery_date = COALESCE(excluded.delivery_date, orders.delivery_date),
                updated_at = excluded.updated_at
            """,
            (
                order_id,
                customer_id,
                status,
                totals.subtotal,
                totals.discount_total,
                totals.total,
                payment_type,
                delivery_date,
                now,
                now,
            ),
        )
        conn.execute("DELETE FROM order_items WHERE order_id = ?", (order_id,))
        for l, lp in priced_results:
            conn.execute(
                """
                INSERT INTO order_items (
                    order_id, sku, item_name, qty, unit,
                    base_unit_price, unit_price, bulk_applied, line_total, raw_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order_id,
                    l.sku,
                    l.item_name or l.raw_item,
                    lp.qty,
                    l.catalog_unit or l.unit,
                    lp.base_unit_price,
                    lp.effective_unit_price,
                    1 if lp.bulk_applied else 0,
                    lp.line_total,
                    l.raw_text or l.raw_item,
                ),
            )
    return order_id, totals.subtotal, totals.discount_total, totals.total


def format_whatsapp_summary(
    order_id: str,
    version: int,
    status: str,
    lines: list[dict[str, Any]],
    total: float,
    currency: str = "Rs",
    delivery_date: str | None = None,
) -> str:
    """Format concise WhatsApp summary text for an order."""
    parts = [
        f"{format_amount(l['qty'])} {l['unit']} {l['item_name']} ({currency} {format_amount(l['line_total'])})"
        for l in lines
    ]
    delivery_str = f" | Delivery: {delivery_date}" if delivery_date else ""
    return (
        f"Order {order_id} (v{version}, {status.upper()}): "
        + ", ".join(parts)
        + f" | Total: {currency} {format_amount(total)}{delivery_str}"
    )


def _build_order_snapshot(conn: sqlite3.Connection, order_id: str) -> dict[str, Any]:
    order = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    items = conn.execute(
        "SELECT * FROM order_items WHERE order_id = ? ORDER BY id ASC", (order_id,)
    ).fetchall()
    return {
        "order_id": order_id,
        "status": order["status"],
        "version": order["current_version"],
        "delivery_date": order["delivery_date"],
        "subtotal": float(order["subtotal"]),
        "discount_total": float(order["discount_total"]),
        "total": float(order["total"]),
        "items": [
            {
                "sku": r["sku"],
                "item_name": r["item_name"],
                "qty": float(r["qty"]),
                "unit": r["unit"],
                "base_unit_price": float(r["base_unit_price"]),
                "unit_price": float(r["unit_price"]),
                "bulk_applied": bool(r["bulk_applied"]),
                "line_total": float(r["line_total"]),
            }
            for r in items
        ],
    }


def confirm_order(
    conn: sqlite3.Connection,
    order_id: str,
    config: ShopConfig,
    trace_id: str | None = None,
    bypass_credit_check: bool = False,
    ws_callback: WsCallback | None = None,
) -> PipelineResponse:
    """Atomically confirm an order in ONE BEGIN IMMEDIATE SQLite transaction."""
    tid = trace_id or new_trace_id()
    order = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    if order is None:
        raise ValueError(f"Order not found: {order_id}")

    customer = _fetch_customer(conn, order["customer_id"])
    item_rows = conn.execute(
        "SELECT * FROM order_items WHERE order_id = ? ORDER BY id ASC",
        (order_id,),
    ).fetchall()
    if not item_rows:
        raise ValueError(f"Order {order_id} has no items to confirm")

    # Credit limit check unless owner explicitly approved
    if not bypass_credit_check and order["payment_type"] == "credit":
        if customer.is_new and float(order["total"]) >= config.new_customer_large_credit_threshold:
            qid = _enqueue_owner_decision(
                conn,
                customer_id=customer.customer_id,
                order_id=order_id,
                queue_type="new_customer_large_credit",
                reason="New number requesting large credit order.",
                payload={"order_id": order_id, "total": float(order["total"])},
            )
            return PipelineResponse(
                trace_id=tid,
                status="owner_queued",
                reply="Your order has been sent to the shop owner for credit approval.",
                order_id=order_id,
                owner_queue_id=qid,
            )
        credit_res = check_credit_limit(customer.balance, float(order["total"]), customer.credit_limit)
        if not credit_res.allowed:
            qid = _enqueue_owner_decision(
                conn,
                customer_id=customer.customer_id,
                order_id=order_id,
                queue_type="credit_limit_exceeded",
                reason=f"Credit limit exceeded by {config.currency} {format_amount(credit_res.excess)}.",
                payload={"order_id": order_id, **credit_res.model_dump()},
            )
            return PipelineResponse(
                trace_id=tid,
                status="owner_queued",
                reply="Your credit limit would be exceeded. Sent to the shop owner for approval.",
                order_id=order_id,
                owner_queue_id=qid,
            )

    now = utc_now_iso()
    stock_pairs = [(r["sku"], float(r["qty"])) for r in item_rows]

    conn.execute("BEGIN IMMEDIATE")
    failed_skus: list[str] = []
    try:
        ok, failed_skus = deduct_stock_atomic(conn, stock_pairs, in_existing_tx=True)
        if not ok:
            conn.execute("ROLLBACK")
        else:
            if order["payment_type"] == "credit":
                conn.execute(
                    "UPDATE customers SET balance = ROUND(balance + ?, 2) WHERE customer_id = ?",
                    (float(order["total"]), customer.customer_id),
                )

            conn.execute(
                """
                UPDATE orders
                SET status = 'confirmed',
                    current_version = 1,
                    confirmed_at = ?,
                    updated_at = ?
                WHERE order_id = ?
                """,
                (now, now, order_id),
            )

            snapshot = _build_order_snapshot(conn, order_id)
            diff = {"event": "initial_confirmation", "version": 1}
            conn.execute(
                """
                INSERT INTO order_versions (
                    order_id, version, snapshot_json, diff_json, change_reason, created_at
                ) VALUES (?, 1, ?, ?, 'customer_confirmed', ?)
                """,
                (
                    order_id,
                    json.dumps(snapshot, ensure_ascii=False),
                    json.dumps(diff, ensure_ascii=False),
                    now,
                ),
            )

            update_customer_item_stats(conn, customer.customer_id, stock_pairs, in_existing_tx=True)

            # Save confirmed terms to term_cache
            for r in item_rows:
                raw_label = (r["raw_text"] or "").strip()
                if raw_label:
                    save_term_cache(
                        conn,
                        raw_term=raw_label,
                        sku=r["sku"],
                        item_name=r["item_name"],
                        unit=r["unit"],
                        confidence=1.0,
                        source="customer_confirmed",
                    )

            _save_conversation_state(
                conn,
                customer_id=customer.customer_id,
                phone=customer.phone,
                active_order_id=order_id,
                pending_question=None,
                pending_lines=[],
                last_intent="confirm",
            )
            conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise

    if failed_skus:
        failed_sku = failed_skus[0]
        failed_item = next(r for r in item_rows if r["sku"] == failed_sku)
        alts = find_alternatives_in_alias_group(
            conn, failed_sku, float(failed_item["qty"]), currency=config.currency
        )
        if alts:
            alt = alts[0]
            pq = PendingQuestion(
                question_type="clarify_substitution",
                prompt=alt.message,
                line_index=next(i for i, r in enumerate(item_rows) if r["sku"] == failed_sku),
                options=[alt.model_dump()],
                context={"order_id": order_id, "original_sku": failed_sku},
            )
            reply_msg = alt.message
        else:
            pq = PendingQuestion(
                question_type="clarify_qty",
                prompt=f"{failed_item['item_name']} is currently short on stock. How would you like to adjust it?",
                line_index=next(i for i, r in enumerate(item_rows) if r["sku"] == failed_sku),
                context={"order_id": order_id, "sku": failed_sku},
            )
            reply_msg = pq.prompt

        pending_lines = [
            PendingLine(
                raw_item=r["raw_text"] or r["item_name"],
                raw_text=r["raw_text"] or r["item_name"],
                quantity_raw=str(r["qty"]),
                quantity_value=float(r["qty"]),
                unit_raw=r["unit"],
                unit=r["unit"],
                confidence=1.0,
                sku=r["sku"],
                item_name=r["item_name"],
                catalog_unit=r["unit"],
                converted_qty=float(r["qty"]),
                base_unit_price=float(r["base_unit_price"]),
                unit_price=float(r["unit_price"]),
                bulk_applied=bool(r["bulk_applied"]),
                line_total=float(r["line_total"]),
                resolution_status="needs_substitution" if r["sku"] == failed_sku else "ready",
            )
            for r in item_rows
        ]
        with begin_immediate(conn):
            conn.execute(
                "UPDATE orders SET status = 'needs_clarification', updated_at = ? WHERE order_id = ?",
                (utc_now_iso(), order_id),
            )
            _save_conversation_state(
                conn,
                customer_id=customer.customer_id,
                phone=customer.phone,
                active_order_id=order_id,
                pending_question=pq,
                pending_lines=pending_lines,
                last_intent="confirm",
            )
        log_trace(
            conn,
            trace_id=tid,
            step_name="order_confirm_rollback",
            customer_id=customer.customer_id,
            order_id=order_id,
            input_data={"stock_pairs": stock_pairs},
            output_data={"failed_skus": failed_skus, "reply": reply_msg},
            risk_flags=["stock_race_rollback"],
        )
        return PipelineResponse(
            trace_id=tid,
            status="needs_clarification",
            reply=reply_msg,
            order_id=order_id,
            pending_question=pq,
        )

    low_alerts = get_low_stock_alerts(conn)
    snapshot = _build_order_snapshot(conn, order_id)
    whatsapp_text = format_whatsapp_summary(
        order_id=order_id,
        version=1,
        status="confirmed",
        lines=snapshot["items"],
        total=snapshot["total"],
        currency=config.currency,
        delivery_date=snapshot["delivery_date"],
    )
    log_trace(
        conn,
        trace_id=tid,
        step_name="order_confirmed",
        customer_id=customer.customer_id,
        order_id=order_id,
        input_data={"order_id": order_id},
        output_data={
            "status": "confirmed",
            "version": 1,
            "total": snapshot["total"],
            "low_stock_alerts": [a["sku"] for a in low_alerts],
        },
        risk_flags=["low_stock_alert"] if low_alerts else [],
    )
    _emit_ws(
        ws_callback,
        {
            "event": "order_confirmed",
            "order_id": order_id,
            "customer_id": customer.customer_id,
            "version": 1,
            "total": snapshot["total"],
            "low_stock_alerts": low_alerts,
        },
    )
    return PipelineResponse(
        trace_id=tid,
        status="confirmed",
        reply=f"Confirmed! {whatsapp_text}",
        order_id=order_id,
        order_version=1,
        order_total=snapshot["total"],
        low_stock_alerts=low_alerts,
        whatsapp_text=whatsapp_text,
    )


def _match_edit_target_line(
    item_query: str,
    existing_items: list[dict[str, Any]],
) -> dict[str, Any] | None:
    q = _norm(item_query)
    if not q:
        return None
    best_item = None
    best_score = 0.0
    for row in existing_items:
        name_n = _norm(row["item_name"])
        sku_n = _norm(row["sku"])
        raw_n = _norm(row.get("raw_text", ""))
        aliases = [_norm(a) for a in row.get("aliases", [])]
        if q == sku_n or q == name_n or q == raw_n or q in aliases:
            return row
        if q in name_n or name_n in q or (raw_n and q in raw_n):
            return row
        score = max(
            [float(fuzz.WRatio(q, t)) for t in [name_n, raw_n, *aliases] if t],
            default=0.0,
        )
        if score > best_score and score >= 68.0:
            best_score = score
            best_item = row
    return best_item


def apply_order_edit(
    conn: sqlite3.Connection,
    customer: Customer,
    order_id: str,
    edit_actions: list[EditAction],
    config: ShopConfig,
    trace_id: str | None = None,
    raw_message: str = "",
    ws_callback: WsCallback | None = None,
) -> PipelineResponse:
    """Apply post-confirmation or draft edits (remove, change qty, change delivery date).

    If order status is `packed` or `delivered`, DO NOT edit: queue owner decision instead.
    """
    tid = trace_id or new_trace_id()
    order = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    if order is None:
        raise ValueError(f"Order not found: {order_id}")

    if order["status"] in {"packed", "delivered"}:
        qid = _enqueue_owner_decision(
            conn,
            customer_id=customer.customer_id,
            order_id=order_id,
            queue_type="post_packed_edit",
            reason=f"Customer requested edit on {order['status']} order {order_id}.",
            payload={
                "order_id": order_id,
                "current_status": order["status"],
                "raw_message": raw_message,
                "edit_actions": [a.model_dump() for a in edit_actions],
            },
        )
        reply = (
            f"Order {order_id} is already {order['status']}, so I cannot edit it automatically. "
            "I have notified the shop owner, who will confirm shortly."
        )
        log_trace(
            conn,
            trace_id=tid,
            step_name="edit_blocked_post_packed",
            customer_id=customer.customer_id,
            order_id=order_id,
            input_data={"status": order["status"], "edit_actions": [a.model_dump() for a in edit_actions]},
            output_data={"owner_queue_id": qid, "reply": reply},
            risk_flags=["post_packed_edit"],
        )
        _emit_ws(ws_callback, {"event": "owner_queue_added", "queue_id": qid, "order_id": order_id})
        return PipelineResponse(
            trace_id=tid,
            status="blocked_packed",
            reply=reply,
            order_id=order_id,
            owner_queue_id=qid,
        )

    item_rows = conn.execute(
        """
        SELECT oi.*, c.aliases
        FROM order_items oi
        JOIN catalog c ON c.sku = oi.sku
        WHERE oi.order_id = ?
        ORDER BY oi.id ASC
        """,
        (order_id,),
    ).fetchall()
    existing_items = [
        {**dict(r), "aliases": json.loads(r["aliases"] or "[]")} for r in item_rows
    ]

    old_qty_by_sku: dict[str, float] = {}
    for it in existing_items:
        old_qty_by_sku[it["sku"]] = old_qty_by_sku.get(it["sku"], 0.0) + float(it["qty"])

    updated_items = [dict(it) for it in existing_items]
    new_delivery_date = order["delivery_date"]
    changed_lines_diff: list[dict[str, Any]] = []

    for act in edit_actions:
        if act.action == "change_delivery_date":
            if act.delivery_date:
                changed_lines_diff.append({
                    "change": "delivery_date",
                    "old_delivery_date": new_delivery_date,
                    "new_delivery_date": act.delivery_date,
                })
                new_delivery_date = act.delivery_date
            continue

        target = _match_edit_target_line(act.item, updated_items)
        if target is None:
            return PipelineResponse(
                trace_id=tid,
                status="needs_clarification",
                reply=f"I could not find '{act.item}' in order {order_id}. Which item did you want to change?",
                order_id=order_id,
            )

        if act.action == "remove":
            updated_items = [x for x in updated_items if x["id"] != target["id"]]
            changed_lines_diff.append({
                "sku": target["sku"],
                "item_name": target["item_name"],
                "change": "removed",
                "old_qty": float(target["qty"]),
                "new_qty": 0.0,
                "old_total": float(target["line_total"]),
                "new_total": 0.0,
            })
        elif act.action == "set_qty":
            if act.quantity_value is None or act.quantity_value <= 0:
                return PipelineResponse(
                    trace_id=tid,
                    status="needs_clarification",
                    reply=f"What new quantity would you like for {target['item_name']}?",
                    order_id=order_id,
                )
            req_unit = act.unit.value if act.unit != UnitEnum.UNKNOWN else target["unit"]
            conv = convert_unit(act.quantity_value, req_unit, target["unit"])
            if not conv.ok:
                return PipelineResponse(
                    trace_id=tid,
                    status="needs_clarification",
                    reply=f"Please clarify the unit for {target['item_name']} (sold in {target['unit']}).",
                    order_id=order_id,
                )
            cat_item = _fetch_catalog_item(conn, target["sku"])
            lp = calculate_line_price_for_item(cat_item, conv.quantity)
            old_qty = float(target["qty"])
            old_tot = float(target["line_total"])
            target["qty"] = lp.qty
            target["base_unit_price"] = lp.base_unit_price
            target["unit_price"] = lp.effective_unit_price
            target["bulk_applied"] = 1 if lp.bulk_applied else 0
            target["line_total"] = lp.line_total
            changed_lines_diff.append({
                "sku": target["sku"],
                "item_name": target["item_name"],
                "change": "qty_changed",
                "old_qty": old_qty,
                "new_qty": lp.qty,
                "old_total": old_tot,
                "new_total": lp.line_total,
            })

    # Recompute totals for unaffected + affected lines
    recomputed_line_prices = []
    for it in updated_items:
        cat_item = _fetch_catalog_item(conn, it["sku"])
        lp = calculate_line_price_for_item(cat_item, float(it["qty"]))
        it["base_unit_price"] = lp.base_unit_price
        it["unit_price"] = lp.effective_unit_price
        it["bulk_applied"] = 1 if lp.bulk_applied else 0
        it["line_total"] = lp.line_total
        recomputed_line_prices.append(lp)

    totals = calculate_order_totals(recomputed_line_prices)
    old_total = float(order["total"])
    balance_diff = round(totals.total - old_total, 2)
    was_confirmed = order["status"] == "confirmed"

    if was_confirmed and order["payment_type"] == "credit" and balance_diff > 0:
        credit_res = check_credit_limit(customer.balance, balance_diff, customer.credit_limit)
        if not credit_res.allowed:
            qid = _enqueue_owner_decision(
                conn,
                customer_id=customer.customer_id,
                order_id=order_id,
                queue_type="credit_limit_exceeded",
                reason="Order edit exceeds customer credit limit.",
                payload={"order_id": order_id, "balance_diff": balance_diff, **credit_res.model_dump()},
            )
            return PipelineResponse(
                trace_id=tid,
                status="owner_queued",
                reply="This change exceeds your credit limit. Sent to the shop owner for approval.",
                order_id=order_id,
                owner_queue_id=qid,
            )

    new_qty_by_sku: dict[str, float] = {}
    for it in updated_items:
        new_qty_by_sku[it["sku"]] = new_qty_by_sku.get(it["sku"], 0.0) + float(it["qty"])

    deltas = [
        (sku, round(new_qty_by_sku.get(sku, 0.0) - old_qty_by_sku.get(sku, 0.0), 6))
        for sku in sorted(set(old_qty_by_sku) | set(new_qty_by_sku))
    ]

    now = utc_now_iso()
    new_version = int(order["current_version"]) + 1 if was_confirmed else int(order["current_version"])
    diff_payload = {
        "version": new_version,
        "changed_lines": changed_lines_diff,
        "stock_deltas": [{"sku": s, "delta": d} for s, d in deltas if abs(d) > 1e-9],
        "old_total": old_total,
        "new_total": totals.total,
        "balance_diff": balance_diff if was_confirmed else 0.0,
    }

    conn.execute("BEGIN IMMEDIATE")
    stock_failed: list[str] = []
    try:
        if was_confirmed:
            ok, stock_failed = apply_stock_deltas_atomic(conn, deltas, in_existing_tx=True)
            if not ok:
                conn.execute("ROLLBACK")
            else:
                if order["payment_type"] == "credit" and abs(balance_diff) > 1e-9:
                    conn.execute(
                        "UPDATE customers SET balance = ROUND(balance + ?, 2) WHERE customer_id = ?",
                        (balance_diff, customer.customer_id),
                    )
        if not stock_failed:
            conn.execute(
                """
                UPDATE orders
                SET subtotal = ?, discount_total = ?, total = ?,
                    delivery_date = ?, current_version = ?, updated_at = ?
                WHERE order_id = ?
                """,
                (
                    totals.subtotal,
                    totals.discount_total,
                    totals.total,
                    new_delivery_date,
                    new_version,
                    now,
                    order_id,
                ),
            )
            conn.execute("DELETE FROM order_items WHERE order_id = ?", (order_id,))
            for it in updated_items:
                conn.execute(
                    """
                    INSERT INTO order_items (
                        order_id, sku, item_name, qty, unit,
                        base_unit_price, unit_price, bulk_applied, line_total, raw_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order_id,
                        it["sku"],
                        it["item_name"],
                        it["qty"],
                        it["unit"],
                        it["base_unit_price"],
                        it["unit_price"],
                        it["bulk_applied"],
                        it["line_total"],
                        it.get("raw_text", ""),
                    ),
                )
            if was_confirmed:
                snapshot = _build_order_snapshot(conn, order_id)
                conn.execute(
                    """
                    INSERT INTO order_versions (
                        order_id, version, snapshot_json, diff_json, change_reason, created_at
                    ) VALUES (?, ?, ?, ?, 'customer_edit', ?)
                    """,
                    (
                        order_id,
                        new_version,
                        json.dumps(snapshot, ensure_ascii=False),
                        json.dumps(diff_payload, ensure_ascii=False),
                        now,
                    ),
                )
            conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise

    if stock_failed:
        return PipelineResponse(
            trace_id=tid,
            status="needs_clarification",
            reply=f"Insufficient extra stock for {stock_failed[0]} to increase that quantity.",
            order_id=order_id,
        )

    snapshot = _build_order_snapshot(conn, order_id)
    whatsapp_text = format_whatsapp_summary(
        order_id=order_id,
        version=new_version or 1,
        status=snapshot["status"],
        lines=snapshot["items"],
        total=snapshot["total"],
        currency=config.currency,
        delivery_date=snapshot["delivery_date"],
    )
    low_alerts = get_low_stock_alerts(conn)
    log_trace(
        conn,
        trace_id=tid,
        step_name="order_edited",
        customer_id=customer.customer_id,
        order_id=order_id,
        input_data={"edit_actions": [a.model_dump() for a in edit_actions]},
        output_data=diff_payload,
    )
    _emit_ws(
        ws_callback,
        {
            "event": "order_updated",
            "order_id": order_id,
            "version": new_version,
            "diff": diff_payload,
            "low_stock_alerts": low_alerts,
        },
    )
    return PipelineResponse(
        trace_id=tid,
        status="updated",
        reply=f"Updated! {whatsapp_text}",
        order_id=order_id,
        order_version=new_version,
        order_total=snapshot["total"],
        diff=diff_payload,
        low_stock_alerts=low_alerts,
        whatsapp_text=whatsapp_text,
    )


def _resolve_pending_lines_and_advance(
    conn: sqlite3.Connection,
    customer: Customer,
    lines: list[PendingLine],
    config: ShopConfig,
    trace_id: str,
    existing_order_id: str | None = None,
    payment_type: str = "credit",
    delivery_date: str | None = None,
    bypass_duplicate_guard: bool = False,
    llm_client: Any | None = None,
) -> PipelineResponse:
    """Resolve lines step-by-step, asking at most ONE question at a time."""
    if not lines:
        _save_conversation_state(
            conn, customer.customer_id, customer.phone, existing_order_id, None, [], None
        )
        return PipelineResponse(
            trace_id=trace_id,
            status="needs_clarification",
            reply="What items and quantities would you like to order?",
            order_id=existing_order_id,
        )

    # Pass 1: Match SKUs and validate units/quantities for each line; stop at FIRST question
    for idx, line in enumerate(lines):
        if line.confidence < 0.6:
            pq = PendingQuestion(
                question_type="clarify_qty",
                prompt=f"Could you please clarify '{line.raw_item}' ({line.quantity_raw} {line.unit_raw})?",
                line_index=idx,
            )
            order_id, _, _, _ = _upsert_draft_order(
                conn, customer.customer_id, existing_order_id, "needs_clarification", lines, payment_type, delivery_date
            )
            _save_conversation_state(
                conn, customer.customer_id, customer.phone, order_id, pq, lines, "order"
            )
            return PipelineResponse(
                trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=order_id, pending_question=pq
            )

        if line.quantity_value <= 0:
            pq = PendingQuestion(
                question_type="clarify_qty",
                prompt=f"What quantity of {line.raw_item} would you like?",
                line_index=idx,
            )
            order_id, _, _, _ = _upsert_draft_order(
                conn, customer.customer_id, existing_order_id, "needs_clarification", lines, payment_type, delivery_date
            )
            _save_conversation_state(
                conn, customer.customer_id, customer.phone, order_id, pq, lines, "order"
            )
            return PipelineResponse(
                trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=order_id, pending_question=pq
            )

        # SKU match if not yet matched
        if not line.sku:
            mres = match_item(
                conn,
                raw_item=line.raw_item,
                brand=line.brand,
                customer_id=customer.customer_id,
                trace_id=trace_id,
                client=llm_client,
                currency=config.currency,
            )
            if mres.needs_clarification or mres.chosen is None:
                opts = [
                    {
                        "sku": c.sku,
                        "name": c.name,
                        "unit": c.unit,
                        "price": c.effective_price,
                    }
                    for c in mres.candidates
                ]
                pq = PendingQuestion(
                    question_type="clarify_sku",
                    prompt=mres.question,
                    line_index=idx,
                    options=opts,
                )
                order_id, _, _, _ = _upsert_draft_order(
                    conn, customer.customer_id, existing_order_id, "needs_clarification", lines, payment_type, delivery_date
                )
                _save_conversation_state(
                    conn, customer.customer_id, customer.phone, order_id, pq, lines, "order"
                )
                return PipelineResponse(
                    trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=order_id, pending_question=pq
                )
            line.sku = mres.chosen.sku
            line.item_name = mres.chosen.name
            line.category = mres.chosen.category
            line.catalog_unit = mres.chosen.unit

        cat_item = _fetch_catalog_item(conn, line.sku)
        if cat_item is None:
            continue
        line.item_name = cat_item.name
        line.category = cat_item.category
        line.catalog_unit = cat_item.unit

        # Check Guard 3 (qty sanity) & Guard 4 (eggs/unit conflict) on this line
        guard_line = GuardCandidateLine(
            sku=line.sku,
            name=line.item_name,
            category=line.category,
            qty=line.quantity_value,
            unit=line.unit,
            unit_raw=line.unit_raw,
            catalog_unit=line.catalog_unit,
            raw_text=line.raw_text or line.raw_item,
        )
        # Check line-level guards 3 & 4 by calling evaluate_guards with intent="order" and 0 total
        g_line = evaluate_guards(
            conn,
            config=config,
            customer=customer,
            intent="order",
            lines=[guard_line],
            order_total=0.0,
            payment_type="cash",
        )
        if not g_line.passed and g_line.flag_name in {"quantity_sanity", "unit_conflict"}:
            qtype = "clarify_qty" if g_line.flag_name == "quantity_sanity" else "clarify_unit"
            pq = PendingQuestion(
                question_type=qtype,
                prompt=g_line.message,
                line_index=idx,
                context=g_line.details,
            )
            order_id, _, _, _ = _upsert_draft_order(
                conn, customer.customer_id, existing_order_id, "needs_clarification", lines, payment_type, delivery_date
            )
            _save_conversation_state(
                conn, customer.customer_id, customer.phone, order_id, pq, lines, "order"
            )
            log_trace(
                conn,
                trace_id=trace_id,
                step_name="guard_check",
                customer_id=customer.customer_id,
                order_id=order_id,
                input_data={"sku": line.sku, "qty": line.quantity_value, "unit": line.unit},
                output_data=g_line.model_dump(),
                risk_flags=[g_line.flag_name],
            )
            return PipelineResponse(
                trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=order_id, pending_question=pq
            )

        conv = convert_unit(line.quantity_value, line.unit, line.catalog_unit)
        if not conv.ok:
            pq = PendingQuestion(
                question_type="clarify_unit",
                prompt=f"Which unit for {format_amount(line.quantity_value)} {line.item_name} (sold in {line.catalog_unit})?",
                line_index=idx,
                context={"catalog_unit": line.catalog_unit},
            )
            order_id, _, _, _ = _upsert_draft_order(
                conn, customer.customer_id, existing_order_id, "needs_clarification", lines, payment_type, delivery_date
            )
            _save_conversation_state(
                conn, customer.customer_id, customer.phone, order_id, pq, lines, "order"
            )
            return PipelineResponse(
                trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=order_id, pending_question=pq
            )
        line.converted_qty = conv.quantity
        line.resolution_status = "ready"

    # Pass 2: Check live stock & offer alias-group alternatives (one question at a time)
    stock_pairs = [(l.sku, float(l.converted_qty)) for l in lines if l.sku and l.converted_qty]
    stock_res = check_lines_stock(conn, stock_pairs, currency=config.currency)
    if not stock_res.all_ok:
        short = stock_res.shortage_lines[0]
        short_idx = next(i for i, l in enumerate(lines) if l.sku == short.sku)
        if short.alternatives:
            alt = short.alternatives[0]
            pq = PendingQuestion(
                question_type="clarify_substitution",
                prompt=alt.message,
                line_index=short_idx,
                options=[alt.model_dump()],
                context={"original_sku": short.sku},
            )
        else:
            pq = PendingQuestion(
                question_type="clarify_qty",
                prompt=f"{short.name} only has {format_amount(short.available_qty)} available. What quantity would you like?",
                line_index=short_idx,
                context={"sku": short.sku, "available_qty": short.available_qty},
            )
        order_id, _, _, _ = _upsert_draft_order(
            conn, customer.customer_id, existing_order_id, "needs_clarification", lines, payment_type, delivery_date
        )
        _save_conversation_state(
            conn, customer.customer_id, customer.phone, order_id, pq, lines, "order"
        )
        log_trace(
            conn,
            trace_id=trace_id,
            step_name="stock_check",
            customer_id=customer.customer_id,
            order_id=order_id,
            input_data={"stock_pairs": stock_pairs},
            output_data=stock_res.model_dump(),
            risk_flags=["out_of_stock"],
        )
        return PipelineResponse(
            trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=order_id, pending_question=pq
        )

    # Pass 3: Price lines, compute order total, run full ordered guards (including dup, new+credit, credit limit)
    order_id, _, _, total = _upsert_draft_order(
        conn, customer.customer_id, existing_order_id, "new", lines, payment_type, delivery_date
    )
    guard_lines = [
        GuardCandidateLine(
            sku=l.sku,
            name=l.item_name,
            category=l.category,
            qty=float(l.converted_qty),
            unit=l.catalog_unit,
            catalog_unit=l.catalog_unit,
            raw_text=l.raw_text or l.raw_item,
        )
        for l in lines
    ]
    g_full = evaluate_guards(
        conn,
        config=config,
        customer=customer,
        intent="order",
        lines=guard_lines,
        order_total=total,
        payment_type=payment_type,
    )
    if not g_full.passed:
        if g_full.flag_name == "duplicate_order" and bypass_duplicate_guard:
            pass
        else:
            log_trace(
                conn,
                trace_id=trace_id,
                step_name="guard_check",
                customer_id=customer.customer_id,
                order_id=order_id,
                input_data={"order_total": total, "payment_type": payment_type},
                output_data=g_full.model_dump(),
                risk_flags=[g_full.flag_name] if g_full.flag_name else [],
            )
            if g_full.action == "route_to_owner_queue":
                qid = _enqueue_owner_decision(
                    conn,
                    customer_id=customer.customer_id,
                    order_id=order_id,
                    queue_type=g_full.queue_type or g_full.flag_name or "owner_approval",
                    reason=g_full.message,
                    payload={"order_id": order_id, "total": total, **g_full.details},
                )
                _save_conversation_state(
                    conn, customer.customer_id, customer.phone, order_id, None, lines, "order"
                )
                return PipelineResponse(
                    trace_id=trace_id,
                    status="owner_queued",
                    reply=g_full.message,
                    order_id=order_id,
                    order_total=total,
                    owner_queue_id=qid,
                )
            if g_full.flag_name == "duplicate_order":
                pq = PendingQuestion(
                    question_type="confirm_duplicate",
                    prompt=g_full.message,
                    context={"order_id": order_id, **g_full.details},
                )
                _save_conversation_state(
                    conn, customer.customer_id, customer.phone, order_id, pq, lines, "order"
                )
                return PipelineResponse(
                    trace_id=trace_id,
                    status="needs_clarification",
                    reply=pq.prompt,
                    order_id=order_id,
                    order_total=total,
                    pending_question=pq,
                )

    # Record order hash on inbound message for future 120s duplicate checks
    order_hash = compute_order_hash(
        customer.phone,
        [(l.sku, float(l.converted_qty)) for l in lines if l.sku and l.converted_qty],
    )
    conn.execute(
        """
        UPDATE messages
        SET msg_hash = ?, order_id = ?
        WHERE id = (
            SELECT id FROM messages
            WHERE sender = ? AND direction = 'inbound'
            ORDER BY id DESC LIMIT 1
        )
        """,
        (order_hash, order_id, customer.phone),
    )

    snapshot = _build_order_snapshot(conn, order_id)
    summary = format_whatsapp_summary(
        order_id=order_id,
        version=0,
        status="new",
        lines=snapshot["items"],
        total=snapshot["total"],
        currency=config.currency,
        delivery_date=snapshot["delivery_date"],
    )
    pq = PendingQuestion(
        question_type="confirm_order",
        prompt=f"{summary} — Reply 'confirm' to place your order.",
        context={"order_id": order_id},
    )
    _save_conversation_state(
        conn, customer.customer_id, customer.phone, order_id, pq, lines, "order"
    )
    return PipelineResponse(
        trace_id=trace_id,
        status="awaiting_confirmation",
        reply=pq.prompt,
        order_id=order_id,
        order_total=snapshot["total"],
        pending_question=pq,
        whatsapp_text=summary,
    )


def _handle_pending_question_reply(
    conn: sqlite3.Connection,
    customer: Customer,
    pq: PendingQuestion,
    pending_lines: list[PendingLine],
    active_order_id: str | None,
    raw_text: str,
    extracted: ExtractionResult,
    config: ShopConfig,
    trace_id: str,
    payment_type: str,
    llm_client: Any | None,
    ws_callback: WsCallback | None,
) -> PipelineResponse | None:
    """Resolve the single active pending_question before asking anything else."""
    qtype = pq.question_type

    if qtype == "clarify_history":
        if _is_affirmative(raw_text) or extracted.intent == IntentEnum.CONFIRM:
            hist_items = pq.context.get("items", [])
            new_lines = [
                PendingLine(
                    raw_item=it["item_name"],
                    raw_text=it["item_name"],
                    quantity_raw=str(it["qty"]),
                    quantity_value=float(it["qty"]),
                    unit_raw=it["unit"],
                    unit=it["unit"],
                    confidence=1.0,
                    sku=it["sku"],
                    item_name=it["item_name"],
                    catalog_unit=it["unit"],
                )
                for it in hist_items
            ]
            return _resolve_pending_lines_and_advance(
                conn, customer, new_lines, config, trace_id,
                existing_order_id=active_order_id, payment_type=payment_type, llm_client=llm_client,
            )
        if _is_negative(raw_text) or extracted.intent == IntentEnum.REJECT:
            _save_conversation_state(
                conn, customer.customer_id, customer.phone, active_order_id, None, [], "reject"
            )
            return PipelineResponse(
                trace_id=trace_id,
                status="cancelled",
                reply="No problem! Please tell me what items you would like to order.",
            )
        return None  # Customer ignored question and sent a fresh order

    if qtype == "confirm_order":
        oid = pq.context.get("order_id") or active_order_id
        if _is_affirmative(raw_text) or extracted.intent == IntentEnum.CONFIRM:
            return confirm_order(
                conn, oid, config=config, trace_id=trace_id, ws_callback=ws_callback
            )
        if _is_negative(raw_text) or extracted.intent == IntentEnum.REJECT:
            if oid:
                conn.execute("UPDATE orders SET status = 'cancelled', updated_at = ? WHERE order_id = ?", (utc_now_iso(), oid))
            _save_conversation_state(conn, customer.customer_id, customer.phone, None, None, [], "reject")
            return PipelineResponse(
                trace_id=trace_id, status="cancelled", reply=f"Order {oid} cancelled.", order_id=oid
            )
        if extracted.intent == IntentEnum.EDIT and oid:
            actions = extracted.edit_actions or [
                EditAction(
                    action="set_qty",
                    item=l.item,
                    quantity_raw=l.quantity_raw,
                    quantity_value=l.quantity_value,
                    unit_raw=l.unit_raw,
                    unit=l.unit,
                )
                for l in extracted.lines
            ]
            return apply_order_edit(
                conn, customer, oid, actions, config, trace_id=trace_id, raw_message=raw_text, ws_callback=ws_callback
            )
        return None

    if qtype == "confirm_duplicate":
        if _is_affirmative(raw_text) or extracted.intent == IntentEnum.CONFIRM:
            return _resolve_pending_lines_and_advance(
                conn, customer, pending_lines, config, trace_id,
                existing_order_id=active_order_id,
                payment_type=payment_type,
                bypass_duplicate_guard=True,
                llm_client=llm_client,
            )
        if _is_negative(raw_text) or extracted.intent == IntentEnum.REJECT:
            if active_order_id:
                conn.execute("UPDATE orders SET status = 'cancelled', updated_at = ? WHERE order_id = ?", (utc_now_iso(), active_order_id))
            _save_conversation_state(conn, customer.customer_id, customer.phone, None, None, [], "reject")
            return PipelineResponse(
                trace_id=trace_id, status="cancelled", reply="Duplicate ignored. Existing order unchanged.", order_id=active_order_id
            )
        return PipelineResponse(
            trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=active_order_id, pending_question=pq
        )

    if qtype == "clarify_substitution":
        idx = pq.line_index if pq.line_index is not None else 0
        if _is_affirmative(raw_text) or extracted.intent == IntentEnum.CONFIRM:
            alt = pq.options[0]
            pending_lines[idx].sku = alt["alternative_sku"]
            pending_lines[idx].item_name = alt["alternative_name"]
            pending_lines[idx].catalog_unit = alt["alternative_unit"]
            return _resolve_pending_lines_and_advance(
                conn, customer, pending_lines, config, trace_id,
                existing_order_id=active_order_id, payment_type=payment_type, llm_client=llm_client,
            )
        if _is_negative(raw_text) or extracted.intent == IntentEnum.REJECT:
            pending_lines.pop(idx)
            if not pending_lines:
                if active_order_id:
                    conn.execute("UPDATE orders SET status = 'cancelled', updated_at = ? WHERE order_id = ?", (utc_now_iso(), active_order_id))
                _save_conversation_state(conn, customer.customer_id, customer.phone, None, None, [], "reject")
                return PipelineResponse(
                    trace_id=trace_id, status="cancelled", reply="Item removed and order cancelled.", order_id=active_order_id
                )
            return _resolve_pending_lines_and_advance(
                conn, customer, pending_lines, config, trace_id,
                existing_order_id=active_order_id, payment_type=payment_type, llm_client=llm_client,
            )
        return PipelineResponse(
            trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=active_order_id, pending_question=pq
        )

    if qtype == "clarify_sku":
        idx = pq.line_index if pq.line_index is not None else 0
        chosen_opt = None
        norm_reply = _norm(raw_text)
        if pq.options:
            if norm_reply.isdigit() and 1 <= int(norm_reply) <= len(pq.options):
                chosen_opt = pq.options[int(norm_reply) - 1]
            else:
                best_score = 0.0
                for opt in pq.options:
                    if _norm(opt["name"]) in norm_reply or _norm(opt["sku"]) == norm_reply:
                        chosen_opt = opt
                        break
                    sc = float(fuzz.token_set_ratio(norm_reply, _norm(opt["name"])))
                    if sc > best_score and sc >= 65.0:
                        best_score = sc
                        chosen_opt = opt
        if chosen_opt is not None:
            pending_lines[idx].sku = chosen_opt["sku"]
            pending_lines[idx].item_name = chosen_opt["name"]
            pending_lines[idx].catalog_unit = chosen_opt["unit"]
            return _resolve_pending_lines_and_advance(
                conn, customer, pending_lines, config, trace_id,
                existing_order_id=active_order_id, payment_type=payment_type, llm_client=llm_client,
            )
        # Re-try matching using customer's reply directly
        mres = match_item(
            conn, raw_item=raw_text, customer_id=customer.customer_id, trace_id=trace_id, client=llm_client
        )
        if mres.status == "matched" and mres.chosen is not None:
            pending_lines[idx].sku = mres.chosen.sku
            pending_lines[idx].item_name = mres.chosen.name
            pending_lines[idx].catalog_unit = mres.chosen.unit
            return _resolve_pending_lines_and_advance(
                conn, customer, pending_lines, config, trace_id,
                existing_order_id=active_order_id, payment_type=payment_type, llm_client=llm_client,
            )
        return PipelineResponse(
            trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=active_order_id, pending_question=pq
        )

    if qtype == "clarify_unit":
        idx = pq.line_index if pq.line_index is not None else 0
        norm_reply = _norm(raw_text)
        new_unit = normalize_unit(norm_reply)
        if new_unit == "unknown":
            for tok in norm_reply.split():
                cand_u = normalize_unit(tok)
                if cand_u != "unknown":
                    new_unit = cand_u
                    break
        if new_unit == "unknown" and ("egg" in norm_reply or "anda" in norm_reply):
            new_unit = "pcs"
        if new_unit != "unknown":
            pending_lines[idx].unit = new_unit
            pending_lines[idx].unit_raw = raw_text
            # If user also typed a number in their clarification (e.g. "2 dozen" or "250 g")
            nums = re.findall(r"\d+(?:\.\d+)?", norm_reply)
            if len(nums) == 1:
                pending_lines[idx].quantity_value = float(nums[0])
                pending_lines[idx].quantity_raw = nums[0]
            return _resolve_pending_lines_and_advance(
                conn, customer, pending_lines, config, trace_id,
                existing_order_id=active_order_id, payment_type=payment_type, llm_client=llm_client,
            )
        return PipelineResponse(
            trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=active_order_id, pending_question=pq
        )

    if qtype == "clarify_qty":
        idx = pq.line_index if pq.line_index is not None else 0
        suggested = pq.context.get("suggested_qty")
        if suggested is not None and (_is_affirmative(raw_text) or extracted.intent == IntentEnum.CONFIRM):
            pending_lines[idx].quantity_value = float(suggested)
            pending_lines[idx].quantity_raw = str(suggested)
            pending_lines[idx].confidence = 1.0
            return _resolve_pending_lines_and_advance(
                conn, customer, pending_lines, config, trace_id,
                existing_order_id=active_order_id, payment_type=payment_type, llm_client=llm_client,
            )
        nums = re.findall(r"\d+(?:\.\d+)?", _norm(raw_text))
        parsed_q = float(nums[0]) if len(nums) == 1 else resolve_urdu_quantity(raw_text)
        if parsed_q is not None and parsed_q > 0:
            pending_lines[idx].quantity_value = float(parsed_q)
            pending_lines[idx].quantity_raw = str(parsed_q)
            pending_lines[idx].confidence = 1.0
            for tok in _norm(raw_text).split():
                u = normalize_unit(tok)
                if u != "unknown":
                    pending_lines[idx].unit = u
                    pending_lines[idx].unit_raw = tok
                    break
            return _resolve_pending_lines_and_advance(
                conn, customer, pending_lines, config, trace_id,
                existing_order_id=active_order_id, payment_type=payment_type, llm_client=llm_client,
            )
        return PipelineResponse(
            trace_id=trace_id, status="needs_clarification", reply=pq.prompt, order_id=active_order_id, pending_question=pq
        )

    return None


def process_incoming_message(
    conn: sqlite3.Connection,
    raw_sender: str,
    registry: WhatsAppRegistry,
    config: ShopConfig,
    msg_type: str = "text",
    text: str = "",
    media_bytes: bytes | None = None,
    media_path: str | None = None,
    mime_type: str | None = None,
    payment_type: str = "credit",
    llm_client: Any | None = None,
    ws_callback: WsCallback | None = None,
    use_llm_reply: bool = False,
) -> PipelineResponse:
    """Full end-to-end inbound message pipeline (Phase 1-4)."""
    trace_id = new_trace_id()

    # Node 1: Pluggable phone + WhatsApp registry validation (before LLM!)
    sender_res = validate_and_resolve_sender(
        conn, raw_sender=raw_sender, registry=registry, config=config, trace_id=trace_id
    )
    if not sender_res.allowed or sender_res.customer is None:
        return PipelineResponse(
            trace_id=trace_id,
            status="rejected_sender",
            reply=sender_res.polite_reply,
        )

    customer = sender_res.customer
    _save_message(
        conn,
        sender=customer.phone,
        direction="inbound",
        msg_type=msg_type,
        body=text,
        media_path=media_path,
    )

    active_order_id, pending_q, pending_lines, _ = _load_conversation_state(
        conn, customer.customer_id, customer.phone
    )

    # Fast-path deterministic resolution for short replies to an active pending_question
    # without spending unnecessary LLM tokens when text is simple yes/no/number/unit.
    if pending_q is not None and msg_type == "text" and text.strip():
        if _is_affirmative(text) or _is_negative(text):
            quick_intent = IntentEnum.CONFIRM if _is_affirmative(text) else IntentEnum.REJECT
            quick_ext = ExtractionResult(intent=quick_intent, transcript=text.strip())
            handled = _handle_pending_question_reply(
                conn, customer, pending_q, pending_lines, active_order_id,
                text, quick_ext, config, trace_id, payment_type, llm_client, ws_callback,
            )
            if handled is not None:
                _save_message(conn, customer.phone, "outbound", "text", handled.reply, order_id=handled.order_id)
                return handled

    # Node 2: Extraction (term_cache -> Gemini multimodal) + post-LLM validation
    val_ext = extract_message(
        conn,
        trace_id=trace_id,
        msg_type=msg_type,
        text=text,
        media_bytes=media_bytes,
        media_path=media_path,
        mime_type=mime_type,
        customer_id=customer.customer_id,
        order_id=active_order_id,
        client=llm_client,
    )
    ext = val_ext.extraction

    # Store transcript on inbound message if audio/image
    if ext.transcript:
        conn.execute(
            """
            UPDATE messages SET transcript = ?
            WHERE id = (
                SELECT id FROM messages WHERE sender = ? AND direction = 'inbound' ORDER BY id DESC LIMIT 1
            )
            """,
            (ext.transcript, customer.phone),
        )

    # Guard 1: Complaint / Question -> route to owner queue immediately
    g1 = evaluate_guards(
        conn, config=config, customer=customer, intent=ext.intent.value, lines=[], order_total=0.0
    )
    if not g1.passed:
        qid = _enqueue_owner_decision(
            conn,
            customer_id=customer.customer_id,
            order_id=active_order_id,
            queue_type=g1.queue_type or "complaint_or_question",
            reason=f"{ext.intent.value}: {ext.transcript or text}",
            payload={"intent": ext.intent.value, "transcript": ext.transcript or text},
        )
        log_trace(
            conn,
            trace_id=trace_id,
            step_name="guard_check",
            customer_id=customer.customer_id,
            order_id=active_order_id,
            input_data={"intent": ext.intent.value},
            output_data=g1.model_dump(),
            risk_flags=[g1.flag_name] if g1.flag_name else [],
        )
        _emit_ws(ws_callback, {"event": "owner_queue_added", "queue_id": qid})
        _save_message(conn, customer.phone, "outbound", "text", g1.message, order_id=active_order_id)
        return PipelineResponse(
            trace_id=trace_id,
            status="owner_queued",
            reply=g1.message,
            order_id=active_order_id,
            owner_queue_id=qid,
        )

    # Resolve any active pending_question before proceeding
    if pending_q is not None:
        handled = _handle_pending_question_reply(
            conn, customer, pending_q, pending_lines, active_order_id,
            ext.transcript or text, ext, config, trace_id, payment_type, llm_client, ws_callback,
        )
        if handled is not None:
            _save_message(conn, customer.phone, "outbound", "text", handled.reply, order_id=handled.order_id)
            return handled

    # Handle "same as last time" -> SQL lookup + ask "Last time: ... Same?"
    if ext.references_history:
        hist = get_last_confirmed_order(conn, customer.customer_id, trace_id=trace_id)
        if not hist.found:
            _save_message(conn, customer.phone, "outbound", "text", hist.prompt_question)
            return PipelineResponse(
                trace_id=trace_id,
                status="needs_clarification",
                reply=hist.prompt_question,
            )
        pq = PendingQuestion(
            question_type="clarify_history",
            prompt=hist.prompt_question,
            context={"last_order_id": hist.order_id, "items": [i.model_dump() for i in hist.items]},
        )
        _save_conversation_state(
            conn, customer.customer_id, customer.phone, active_order_id, pq, [], "order"
        )
        _save_message(conn, customer.phone, "outbound", "text", pq.prompt, order_id=active_order_id)
        return PipelineResponse(
            trace_id=trace_id,
            status="needs_clarification",
            reply=pq.prompt,
            order_id=active_order_id,
            pending_question=pq,
        )

    # Handle post-confirmation (or active order) edits
    if ext.intent == IntentEnum.EDIT:
        target_row = conn.execute(
            """
            SELECT order_id FROM orders
            WHERE customer_id = ? AND status NOT IN ('cancelled', 'rejected')
            ORDER BY updated_at DESC, rowid DESC LIMIT 1
            """,
            (customer.customer_id,),
        ).fetchone()
        if target_row is None:
            reply = "You don't have an active order to edit yet. Please send your order items."
            _save_message(conn, customer.phone, "outbound", "text", reply)
            return PipelineResponse(trace_id=trace_id, status="needs_clarification", reply=reply)

        actions = ext.edit_actions or [
            EditAction(
                action="set_qty",
                item=l.item,
                quantity_raw=l.quantity_raw,
                quantity_value=l.quantity_value,
                unit_raw=l.unit_raw,
                unit=l.unit,
            )
            for l in ext.lines
        ]
        res = apply_order_edit(
            conn,
            customer=customer,
            order_id=target_row["order_id"],
            edit_actions=actions,
            config=config,
            trace_id=trace_id,
            raw_message=ext.transcript or text,
            ws_callback=ws_callback,
        )
        _save_message(conn, customer.phone, "outbound", "text", res.reply, order_id=res.order_id)
        return res

    # Handle standalone confirm/reject without pending question
    if ext.intent == IntentEnum.CONFIRM:
        target = conn.execute(
            """
            SELECT order_id FROM orders
            WHERE customer_id = ? AND status IN ('new', 'needs_clarification')
            ORDER BY updated_at DESC, rowid DESC LIMIT 1
            """,
            (customer.customer_id,),
        ).fetchone()
        if target is None:
            reply = "There is no pending order to confirm right now."
            _save_message(conn, customer.phone, "outbound", "text", reply)
            return PipelineResponse(trace_id=trace_id, status="needs_clarification", reply=reply)
        res = confirm_order(
            conn, target["order_id"], config=config, trace_id=trace_id, ws_callback=ws_callback
        )
        _save_message(conn, customer.phone, "outbound", "text", res.reply, order_id=res.order_id)
        return res

    # New order flow: convert ExtractedLines into PendingLines and advance
    issue_by_idx = {iss.line_index: iss for iss in val_ext.issues}
    new_pending_lines: list[PendingLine] = []
    for idx, line in enumerate(ext.lines):
        iss = issue_by_idx.get(idx)
        new_pending_lines.append(
            PendingLine(
                raw_item=line.item,
                raw_text=f"{line.quantity_raw} {line.unit_raw} {line.item}".strip(),
                brand=line.brand,
                quantity_raw=line.quantity_raw,
                quantity_value=line.quantity_value,
                unit_raw=line.unit_raw,
                unit=line.unit.value,
                confidence=line.confidence,
                issue_code=iss.code if iss else None,
            )
        )

    res = _resolve_pending_lines_and_advance(
        conn,
        customer=customer,
        lines=new_pending_lines,
        config=config,
        trace_id=trace_id,
        existing_order_id=None,
        payment_type=payment_type,
        delivery_date=ext.delivery_date,
        llm_client=llm_client,
    )
    if use_llm_reply and res.status in {"needs_clarification", "awaiting_confirmation"}:
        res.reply = phrase_reply(
            conn,
            trace_id=trace_id,
            instruction_text=res.reply,
            language=ext.language,
            customer_id=customer.customer_id,
            order_id=res.order_id,
            client=llm_client,
        )
    _save_message(conn, customer.phone, "outbound", "text", res.reply, order_id=res.order_id)
    return res


def transition_order_status(
    conn: sqlite3.Connection,
    order_id: str,
    new_status: str,
    ws_callback: WsCallback | None = None,
) -> dict[str, Any]:
    """Transition order status along new -> needs_clarification -> confirmed -> packed -> delivered."""
    allowed_statuses = {"new", "needs_clarification", "confirmed", "packed", "delivered", "rejected", "cancelled"}
    if new_status not in allowed_statuses:
        raise ValueError(f"Invalid order status: {new_status}")

    order = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    if order is None:
        raise ValueError(f"Order not found: {order_id}")

    now = utc_now_iso()
    with begin_immediate(conn):
        conn.execute(
            "UPDATE orders SET status = ?, updated_at = ? WHERE order_id = ?",
            (new_status, now, order_id),
        )
    _emit_ws(ws_callback, {"event": "order_status_changed", "order_id": order_id, "status": new_status})
    return {"order_id": order_id, "status": new_status}


def resolve_owner_queue_item(
    conn: sqlite3.Connection,
    queue_id: int,
    action: str,  # "approve" | "correct" | "dismiss"
    config: ShopConfig,
    corrected_sku: str | None = None,
    raw_term: str | None = None,
    ws_callback: WsCallback | None = None,
) -> dict[str, Any]:
    """One-tap Approve / Correct / Dismiss on an owner_queue item."""
    row = conn.execute("SELECT * FROM owner_queue WHERE id = ?", (queue_id,)).fetchone()
    if row is None:
        raise ValueError(f"Queue item not found: {queue_id}")

    now = utc_now_iso()
    payload = json.loads(row["payload_json"] or "{}")
    order_id = row["order_id"] or payload.get("order_id")

    if action == "correct":
        if not corrected_sku or not raw_term:
            raise ValueError("corrected_sku and raw_term are required for action='correct'")
        with begin_immediate(conn):
            record_owner_correction(
                conn,
                customer_id=row["customer_id"],
                raw_term=raw_term,
                corrected_sku=corrected_sku,
                source="owner",
                in_existing_tx=True,
            )
            conn.execute(
                """
                UPDATE owner_queue
                SET status = 'corrected', resolution_json = ?, resolved_at = ?
                WHERE id = ?
                """,
                (json.dumps({"corrected_sku": corrected_sku, "raw_term": raw_term}), now, queue_id),
            )
        _emit_ws(ws_callback, {"event": "owner_queue_resolved", "queue_id": queue_id, "action": "correct"})
        return {"queue_id": queue_id, "status": "corrected", "corrected_sku": corrected_sku}

    if action == "approve":
        with begin_immediate(conn):
            conn.execute(
                """
                UPDATE owner_queue
                SET status = 'approved', resolution_json = ?, resolved_at = ?
                WHERE id = ?
                """,
                (json.dumps({"approved": True}), now, queue_id),
            )
        confirm_res = None
        if order_id and row["queue_type"] in {"new_customer_large_credit", "credit_limit_exceeded"}:
            confirm_res = confirm_order(
                conn, order_id, config=config, bypass_credit_check=True, ws_callback=ws_callback
            )
        _emit_ws(ws_callback, {"event": "owner_queue_resolved", "queue_id": queue_id, "action": "approve"})
        return {
            "queue_id": queue_id,
            "status": "approved",
            "order_confirmation": confirm_res.model_dump() if confirm_res else None,
        }

    if action == "dismiss":
        with begin_immediate(conn):
            conn.execute(
                """
                UPDATE owner_queue
                SET status = 'dismissed', resolution_json = ?, resolved_at = ?
                WHERE id = ?
                """,
                (json.dumps({"dismissed": True}), now, queue_id),
            )
        _emit_ws(ws_callback, {"event": "owner_queue_resolved", "queue_id": queue_id, "action": "dismiss"})
        return {"queue_id": queue_id, "status": "dismissed"}

    raise ValueError(f"Unsupported owner queue action: {action}")
