"""Tests for pluggable phone validation and WhatsApp registration layer."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from backend.config import ShopConfig
from backend.sender import (
    CloudApiRegistry,
    MockRegistry,
    WhatsAppRegistry,
    validate_and_resolve_sender,
    validate_number,
)
from backend.traces import get_traces, new_trace_id


def test_validate_number_normalizes_pk_formats() -> None:
    assert validate_number("+92-300-5550192") == "+923005550192"
    assert validate_number("0300 5550192") == "+923005550192"
    assert validate_number("923005550192") == "+923005550192"
    assert validate_number("12345") is None
    assert validate_number("not-a-number") is None
    assert validate_number("") is None


def test_mock_registry_loads_json(tmp_path: Path) -> None:
    reg_file = tmp_path / "whatsapp_registry.json"
    reg_file.write_text(json.dumps(["0300 5550192", "+923001111111"]), encoding="utf-8")

    registry = MockRegistry(registry_path=reg_file)
    assert registry.is_registered("+923005550192") is True
    assert registry.is_registered("+923001111111") is True
    assert registry.is_registered("+923009999999") is False


def test_invalid_and_unregistered_senders_rejected_and_traced(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    registry = MockRegistry(numbers={"+923001111111", "+923005550192"})

    # Invalid phone number
    t1 = new_trace_id()
    res_invalid = validate_and_resolve_sender(conn, "bad-phone", registry, config, trace_id=t1)
    assert res_invalid.allowed is False
    assert res_invalid.valid_number is False
    assert res_invalid.rejection_reason == "invalid_phone_number"
    assert res_invalid.polite_reply

    traces1 = get_traces(conn, trace_id=t1)
    assert len(traces1) == 1
    assert traces1[0]["step_name"] == "sender_check"
    assert traces1[0]["risk_flags"] == ["invalid_phone_number"]
    assert traces1[0]["tokens_in"] == 0
    assert traces1[0]["tokens_out"] == 0

    # Valid number, NOT registered on WhatsApp
    t2 = new_trace_id()
    res_unreg = validate_and_resolve_sender(conn, "0300 9998887", registry, config, trace_id=t2)
    assert res_unreg.allowed is False
    assert res_unreg.valid_number is True
    assert res_unreg.registered is False
    assert res_unreg.rejection_reason == "unregistered_whatsapp_number"
    assert res_unreg.polite_reply

    traces2 = get_traces(conn, trace_id=t2)
    assert len(traces2) == 1
    assert traces2[0]["step_name"] == "sender_check"
    assert traces2[0]["risk_flags"] == ["unregistered_whatsapp_number"]


def test_existing_customer_normalized_and_unknown_registered_gets_is_new(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    registry = MockRegistry(numbers={"+923001111111", "+923005550192"})

    # Existing customer C1 (+923001111111) sending in local 0300 format
    t_existing = new_trace_id()
    res_existing = validate_and_resolve_sender(
        conn, "0300 1111111", registry, config, trace_id=t_existing
    )
    assert res_existing.allowed is True
    assert res_existing.customer is not None
    assert res_existing.customer.customer_id == "C1"
    assert res_existing.is_new_customer is False

    # Registered unknown number -> creates customer with is_new=True
    t_new = new_trace_id()
    res_new = validate_and_resolve_sender(
        conn, "+92-300-5550192", registry, config, trace_id=t_new
    )
    assert res_new.allowed is True
    assert res_new.e164 == "+923005550192"
    assert res_new.is_new_customer is True
    assert res_new.customer is not None
    assert res_new.customer.is_new is True

    db_row = conn.execute(
        "SELECT is_new FROM customers WHERE phone = ?", ("+923005550192",)
    ).fetchone()
    assert db_row is not None
    assert db_row["is_new"] == 1

    traces_new = get_traces(conn, trace_id=t_new)
    assert traces_new[0]["step_name"] == "sender_check"
    assert traces_new[0]["risk_flags"] == ["new_customer"]


def test_pluggable_cloud_api_registry_interface(monkeypatch) -> None:
    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"contacts": [{"input": "+923005550192", "status": "valid"}]}

    monkeypatch.setattr("backend.sender.httpx.post", lambda *a, **kw: FakeResp())
    reg: WhatsAppRegistry = CloudApiRegistry(phone_number_id="123", access_token="tok")
    assert reg.is_registered("+923005550192") is True
