"""Tests for Phase 4 conversation state machine, atomic confirmation, edits, and versioning."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

from google.genai import types

from backend.config import ShopConfig
from backend.llm import lookup_term_cache
from backend.models import (
    EditAction,
    ExtractedLine,
    ExtractionResult,
    IntentEnum,
    UnitEnum,
)
from backend.orders import (
    apply_order_edit,
    confirm_order,
    process_incoming_message,
    resolve_owner_queue_item,
    transition_order_status,
)
from backend.sender import MockRegistry
from backend.stock import get_stock_item
from backend.traces import get_traces


class _FakeModels:
    def __init__(self, responses: list[tuple[ExtractionResult, int, int]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents: list, config: types.GenerateContentConfig):
        self.calls.append({"model": model, "contents": contents, "config": config})
        parsed, tok_in, tok_out = self._responses.pop(0)
        usage = SimpleNamespace(prompt_token_count=tok_in, candidates_token_count=tok_out)
        return SimpleNamespace(parsed=parsed, text=parsed.model_dump_json(), usage_metadata=usage)


class FakeOrderClient:
    def __init__(self, responses: list[tuple[ExtractionResult, int, int]]) -> None:
        self.models = _FakeModels(responses)


def test_single_pending_question_at_a_time_and_atomic_confirmation(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    registry = MockRegistry(numbers={"+923001111111"})
    ws_events: list[dict] = []

    # Message has TWO issues:
    # 1) 500 kg cheeni (Guard 3 qty sanity -> asked FIRST)
    # 2) 2 pack Olper's (out of stock -> Tarang Rs 20 cheaper -> asked SECOND after #1 resolves!)
    ext1 = ExtractionResult(
        intent=IntentEnum.ORDER,
        language="roman_urdu",
        transcript="500 kg cheeni aur 2 pack olpers",
        lines=[
            ExtractedLine(item="cheeni", quantity_raw="500", quantity_value=500.0, unit_raw="kg", unit=UnitEnum.KG, confidence=0.95),
            ExtractedLine(item="olpers", quantity_raw="2", quantity_value=2.0, unit_raw="pack", unit=UnitEnum.PACK, confidence=0.95),
        ],
    )
    client = FakeOrderClient([(ext1, 150, 45)])

    # Turn 1: asks ONLY Guard 3 question (500 kg -> 5 kg?)
    r1 = process_incoming_message(
        conn, "+923001111111", registry, config, text="500 kg cheeni aur 2 pack olpers", llm_client=client
    )
    assert r1.status == "needs_clarification"
    assert r1.pending_question is not None
    assert r1.pending_question.question_type == "clarify_qty"
    assert r1.reply == "That is 500 kg. Did you mean 5 kg?"

    # Turn 2: customer confirms 5 kg ("yes") -> now hits out-of-stock Olper's -> asks substitution!
    r2 = process_incoming_message(
        conn, "+923001111111", registry, config, text="yes", llm_client=client
    )
    assert r2.status == "needs_clarification"
    assert r2.pending_question is not None
    assert r2.pending_question.question_type == "clarify_substitution"
    assert r2.reply == "Olper's is out of stock. Tarang is Rs 20 cheaper. OK?"

    # Turn 3: customer accepts Tarang ("haan") -> awaits final order confirmation
    r3 = process_incoming_message(
        conn, "+923001111111", registry, config, text="haan", llm_client=client
    )
    assert r3.status == "awaiting_confirmation"
    assert r3.pending_question is not None
    assert r3.pending_question.question_type == "confirm_order"
    # 5 * 145 (daily price) + 2 * 270 (Tarang) = 725 + 540 = 1265
    assert r3.order_total == 1265.0

    # Turn 4: customer confirms ("confirm") -> atomic BEGIN IMMEDIATE deduction + balance + version 1 + stats + cache
    r4 = process_incoming_message(
        conn, "+923001111111", registry, config, text="confirm", llm_client=client, ws_callback=ws_events.append
    )
    assert r4.status == "confirmed"
    assert r4.order_version == 1
    assert r4.order_total == 1265.0
    assert any(ev["event"] == "order_confirmed" for ev in ws_events)

    # Stock deducted
    assert get_stock_item(conn, "SUGAR-01")["stock_qty"] == 95.0
    assert get_stock_item(conn, "MILK-TRG")["stock_qty"] == 28.0

    # Customer balance updated (1000 + 1265 = 2265)
    cust = conn.execute("SELECT balance FROM customers WHERE customer_id = 'C1'").fetchone()
    assert cust["balance"] == 2265.0

    # Version 1 saved
    v1 = conn.execute("SELECT * FROM order_versions WHERE order_id = ? AND version = 1", (r4.order_id,)).fetchone()
    assert v1 is not None

    # customer_item_stats updated
    stat = conn.execute("SELECT purchase_count, total_qty FROM customer_item_stats WHERE customer_id='C1' AND sku='SUGAR-01'").fetchone()
    assert stat["purchase_count"] == 1
    assert stat["total_qty"] == 5.0

    # term_cache populated for confirmed terms
    assert lookup_term_cache(conn, "500 kg cheeni") is not None


def test_atomic_confirm_rolls_back_if_stock_depleted_concurrently(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    registry = MockRegistry(numbers={"+923001111111"})

    ext = ExtractionResult(
        intent=IntentEnum.ORDER,
        language="roman_urdu",
        transcript="5 kg cheeni aur 5 pack tarang",
        lines=[
            ExtractedLine(item="cheeni", quantity_raw="5", quantity_value=5.0, unit_raw="kg", unit=UnitEnum.KG, confidence=0.95),
            ExtractedLine(item="tarang", quantity_raw="5", quantity_value=5.0, unit_raw="pack", unit=UnitEnum.PACK, confidence=0.95),
        ],
    )
    client = FakeOrderClient([(ext, 100, 30)])
    r1 = process_incoming_message(conn, "+923001111111", registry, config, text="5 kg cheeni aur 5 pack tarang", llm_client=client)
    assert r1.status == "awaiting_confirmation"
    oid = r1.order_id

    # Simulate another concurrent order depleting MILK-TRG stock down to 1 before customer confirms
    conn.execute("UPDATE stock SET qty = 1 WHERE sku = 'MILK-TRG'")

    r2 = confirm_order(conn, oid, config=config)
    assert r2.status == "needs_clarification"
    # SUGAR-01 MUST NOT be deducted (full rollback!)
    assert get_stock_item(conn, "SUGAR-01")["stock_qty"] == 100.0
    # Customer balance MUST NOT be incremented
    cust = conn.execute("SELECT balance FROM customers WHERE customer_id = 'C1'").fetchone()
    assert cust["balance"] == 1000.0
    # Rollback trace logged
    traces = get_traces(conn, trace_id=r2.trace_id)
    assert any(t["step_name"] == "order_confirm_rollback" for t in traces)


def test_post_confirmation_edit_updates_deltas_balance_and_version_and_blocks_after_packed(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    registry = MockRegistry(numbers={"+923002222222"})  # C2 retailer, balance=10000, limit=50000
    ws_events: list[dict] = []

    ext_order = ExtractionResult(
        intent=IntentEnum.ORDER,
        language="roman_urdu",
        transcript="10 kg cheeni aur 4 pack tarang",
        lines=[
            ExtractedLine(item="cheeni", quantity_raw="10", quantity_value=10.0, unit_raw="kg", unit=UnitEnum.KG, confidence=0.95),
            ExtractedLine(item="tarang", quantity_raw="4", quantity_value=4.0, unit_raw="pack", unit=UnitEnum.PACK, confidence=0.95),
        ],
    )
    ext_edit = ExtractionResult(
        intent=IntentEnum.EDIT,
        language="roman_urdu",
        transcript="tarang hata dein, cheeni 25 kg kar dein, delivery 2026-12-07",
        edit_actions=[
            EditAction(action="remove", item="tarang"),
            EditAction(action="set_qty", item="cheeni", quantity_raw="25", quantity_value=25.0, unit_raw="kg", unit=UnitEnum.KG),
            EditAction(action="change_delivery_date", delivery_date="2026-12-07"),
        ],
    )
    ext_edit_after_pack = ExtractionResult(
        intent=IntentEnum.EDIT,
        language="roman_urdu",
        transcript="cheeni 30 kg kar dein",
        edit_actions=[
            EditAction(action="set_qty", item="cheeni", quantity_raw="30", quantity_value=30.0, unit_raw="kg", unit=UnitEnum.KG),
        ],
    )
    client = FakeOrderClient([(ext_order, 120, 30), (ext_edit, 110, 40), (ext_edit_after_pack, 90, 20)])

    r1 = process_incoming_message(conn, "+923002222222", registry, config, text="10 kg cheeni aur 4 pack tarang", llm_client=client)
    assert r1.status == "awaiting_confirmation"
    r2 = process_incoming_message(conn, "+923002222222", registry, config, text="confirm", llm_client=client)
    assert r2.status == "confirmed"
    oid = r2.order_id
    # Initial total: 10*145 + 4*270 = 1450 + 1080 = 2530
    assert r2.order_total == 2530.0
    assert get_stock_item(conn, "SUGAR-01")["stock_qty"] == 90.0
    assert get_stock_item(conn, "MILK-TRG")["stock_qty"] == 26.0

    # Edit while confirmed (pre-pack)
    r3 = process_incoming_message(
        conn,
        "+923002222222",
        registry,
        config,
        text="tarang hata dein, cheeni 25 kg kar dein, delivery 2026-12-07",
        llm_client=client,
        ws_callback=ws_events.append,
    )
    assert r3.status == "updated"
    assert r3.order_version == 2
    # 25 kg sugar hits bulk price 140 => total = 3500
    assert r3.order_total == 3500.0
    # Tarang returned (+4 => 30), Sugar took +15 more (90 => 75)
    assert get_stock_item(conn, "MILK-TRG")["stock_qty"] == 30.0
    assert get_stock_item(conn, "SUGAR-01")["stock_qty"] == 75.0
    # Balance updated: 10000 + 3500 = 13500
    cust = conn.execute("SELECT balance FROM customers WHERE customer_id = 'C2'").fetchone()
    assert cust["balance"] == 13500.0
    # Version 2 diff saved
    v2 = conn.execute("SELECT diff_json FROM order_versions WHERE order_id = ? AND version = 2", (oid,)).fetchone()
    diff = json.loads(v2["diff_json"])
    assert len(diff["changed_lines"]) == 3
    assert diff["balance_diff"] == 970.0

    # Mark order PACKED -> subsequent edit MUST NOT edit, must queue owner decision!
    transition_order_status(conn, oid, "packed", ws_callback=ws_events.append)
    r4 = process_incoming_message(
        conn, "+923002222222", registry, config, text="cheeni 30 kg kar dein", llm_client=client
    )
    assert r4.status == "blocked_packed"
    assert r4.owner_queue_id is not None
    # Stock & order unchanged
    assert get_stock_item(conn, "SUGAR-01")["stock_qty"] == 75.0
    q_row = conn.execute("SELECT queue_type, status FROM owner_queue WHERE id = ?", (r4.owner_queue_id,)).fetchone()
    assert q_row["queue_type"] == "post_packed_edit"
    assert q_row["status"] == "pending"


def test_same_as_last_time_asks_before_using_and_new_customer_owner_approval(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    registry = MockRegistry(numbers={"+923001111111", "+923005550192"})

    # Seed confirmed past order for C1
    conn.execute(
        """
        INSERT INTO orders (order_id, customer_id, status, current_version, total, created_at, updated_at, confirmed_at)
        VALUES ('ORD-OLD', 'C1', 'confirmed', 1, 290, '2026-12-01T10:00:00+00:00', '2026-12-01T10:00:00+00:00', '2026-12-01T10:05:00+00:00')
        """
    )
    conn.execute(
        """
        INSERT INTO order_items (order_id, sku, item_name, qty, unit, base_unit_price, unit_price, line_total)
        VALUES ('ORD-OLD', 'SUGAR-01', 'White Sugar', 2, 'kg', 145, 145, 290)
        """
    )

    ext_hist = ExtractionResult(
        intent=IntentEnum.ORDER,
        language="roman_urdu",
        transcript="wohi cheeni jo pichli baar liya tha",
        references_history=True,
        lines=[ExtractedLine(item="cheeni", quantity_raw="", quantity_value=1.0, unit=UnitEnum.UNKNOWN, confidence=0.8)],
    )
    # New customer (+923005550192) orders 40 dozen eggs -> 40 * 320 * 0.95 = 12160 >= 5000 threshold -> owner_queue
    ext_new_large = ExtractionResult(
        intent=IntentEnum.ORDER,
        language="roman_urdu",
        transcript="20 pack tarang",
        lines=[ExtractedLine(item="tarang", quantity_raw="20", quantity_value=20.0, unit_raw="pack", unit=UnitEnum.PACK, confidence=0.95)],
    )
    client = FakeOrderClient([(ext_hist, 110, 30), (ext_new_large, 120, 35)])

    # "Same as last time" asks "Last time: ... Same?" first
    r_hist = process_incoming_message(conn, "+923001111111", registry, config, text="wohi jo pichli baar liya tha", llm_client=client)
    assert r_hist.status == "needs_clarification"
    assert r_hist.pending_question is not None
    assert r_hist.pending_question.question_type == "clarify_history"
    assert r_hist.reply == "Last time: 2 kg White Sugar. Same?"

    # Customer says "yes" -> moves to awaiting_confirmation
    r_hist_yes = process_incoming_message(conn, "+923001111111", registry, config, text="yes", llm_client=client)
    assert r_hist_yes.status == "awaiting_confirmation"
    assert r_hist_yes.order_total == 290.0

    # New registered number placing large credit order (20*255 = 5100 >= 5000) -> owner_queue
    r_new = process_incoming_message(conn, "0300 5550192", registry, config, text="20 pack tarang", llm_client=client)
    assert r_new.status == "owner_queued"
    assert r_new.owner_queue_id is not None

    # Owner one-tap approves -> confirms the order
    approved = resolve_owner_queue_item(conn, r_new.owner_queue_id, action="approve", config=config)
    assert approved["status"] == "approved"
    assert approved["order_confirmation"]["status"] == "confirmed"
    assert get_stock_item(conn, "MILK-TRG")["stock_qty"] == 10.0
