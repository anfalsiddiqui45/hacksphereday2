"""Pluggable phone number validation and WhatsApp registration check."""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path

import httpx
import phonenumbers

from backend.config import ShopConfig, get_data_dir
from backend.db import begin_immediate, utc_now_iso
from backend.models import Customer, SenderCheckResult
from backend.traces import log_trace


def validate_number(raw: str, default_region: str = "PK") -> str | None:
    """Validate and normalize a phone number to E.164 (e.g. +923005550192)."""
    if not raw or not str(raw).strip():
        return None
    try:
        n = phonenumbers.parse(str(raw).strip(), default_region)
    except phonenumbers.NumberParseException:
        return None
    if not phonenumbers.is_valid_number(n):
        return None
    return phonenumbers.format_number(n, phonenumbers.PhoneNumberFormat.E164)


class WhatsAppRegistry(ABC):
    """Pluggable interface to check whether an E.164 phone number is on WhatsApp."""

    @abstractmethod
    def is_registered(self, e164: str) -> bool:
        """Return True if the E.164 number is registered on WhatsApp."""


class MockRegistry(WhatsAppRegistry):
    """Simulated WhatsApp registry backed by data/whatsapp_registry.json."""

    def __init__(
        self,
        numbers: set[str] | list[str] | None = None,
        registry_path: str | Path | None = None,
        default_region: str = "PK",
    ) -> None:
        self.default_region = default_region
        if numbers is not None:
            raw_list = list(numbers)
        else:
            path = Path(registry_path) if registry_path else get_data_dir() / "whatsapp_registry.json"
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                raw_list = list(data) if isinstance(data, list) else list(data.get("numbers", []))
            else:
                raw_list = []

        normalized: set[str] = set()
        for num in raw_list:
            e164 = validate_number(str(num), default_region=default_region)
            normalized.add(e164 if e164 else str(num).strip())
        self.numbers = normalized

    def is_registered(self, e164: str) -> bool:
        return e164 in self.numbers


class CloudApiRegistry(WhatsAppRegistry):
    """Optional WhatsApp Cloud API registry check behind the same interface."""

    def __init__(
        self,
        phone_number_id: str,
        access_token: str,
        api_version: str = "v21.0",
        timeout: float = 5.0,
    ) -> None:
        self.phone_number_id = phone_number_id
        self.access_token = access_token
        self.api_version = api_version
        self.timeout = timeout

    def is_registered(self, e164: str) -> bool:
        url = f"https://graph.facebook.com/{self.api_version}/{self.phone_number_id}/contacts"
        headers = {"Authorization": f"Bearer {self.access_token}"}
        payload = {"blocking": "wait", "contacts": [e164], "force_check": True}
        resp = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        contacts = resp.json().get("contacts", [])
        return any(c.get("status") == "valid" for c in contacts)


def _lookup_customer_by_e164(
    conn: sqlite3.Connection,
    e164: str,
    default_region: str,
) -> Customer | None:
    row = conn.execute("SELECT * FROM customers WHERE phone = ?", (e164,)).fetchone()
    if row is None:
        # Fallback in case seed customers.csv used non-E.164 local formatting
        for cand in conn.execute("SELECT * FROM customers").fetchall():
            if validate_number(cand["phone"], default_region=default_region) == e164:
                row = cand
                break
    if row is None:
        return None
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


def validate_and_resolve_sender(
    conn: sqlite3.Connection,
    raw_sender: str,
    registry: WhatsAppRegistry,
    config: ShopConfig,
    trace_id: str,
    default_region: str | None = None,
) -> SenderCheckResult:
    """First pipeline node: validate_number -> is_registered -> customer lookup.

    Runs before extraction so invalid or unregistered senders spend zero LLM tokens.
    Valid + registered + unknown senders are created as new customers (is_new=True).
    """
    region = default_region or config.default_country_region

    # Step 1: Real phone number syntax/validity check
    e164 = validate_number(raw_sender, default_region=region)
    if e164 is None:
        result = SenderCheckResult(
            allowed=False,
            raw_sender=raw_sender,
            e164=None,
            valid_number=False,
            registered=False,
            rejection_reason="invalid_phone_number",
            polite_reply=(
                "Sorry, this phone number does not appear to be valid. "
                "Please message from a valid mobile number."
            ),
        )
        log_trace(
            conn,
            trace_id=trace_id,
            step_name="sender_check",
            input_data={"raw_sender": raw_sender, "region": region},
            output_data=result.model_dump(),
            risk_flags=["invalid_phone_number"],
            tokens_in=0,
            tokens_out=0,
        )
        return result

    # Step 2: Pluggable WhatsApp registration check
    registered = registry.is_registered(e164)
    if not registered:
        result = SenderCheckResult(
            allowed=False,
            raw_sender=raw_sender,
            e164=e164,
            valid_number=True,
            registered=False,
            rejection_reason="unregistered_whatsapp_number",
            polite_reply=(
                "This number is not registered on WhatsApp. "
                "Please contact us from a registered WhatsApp number."
            ),
        )
        log_trace(
            conn,
            trace_id=trace_id,
            step_name="sender_check",
            input_data={"raw_sender": raw_sender, "e164": e164},
            output_data=result.model_dump(),
            risk_flags=["unregistered_whatsapp_number"],
            tokens_in=0,
            tokens_out=0,
        )
        return result

    # Step 3: Customer lookup (auto-create new customer with is_new=True if unknown)
    customer = _lookup_customer_by_e164(conn, e164, default_region=region)
    created_new = False
    if customer is None:
        now = utc_now_iso()
        customer_id = f"CUST-{e164.lstrip('+')}"
        with begin_immediate(conn):
            conn.execute(
                """
                INSERT INTO customers (
                    customer_id, phone, name, name_ur, customer_type,
                    credit_limit, balance, is_new, language_pref, created_at
                ) VALUES (?, ?, ?, '', 'household', ?, 0.0, 1, 'roman_urdu', ?)
                """,
                (customer_id, e164, e164, config.default_new_customer_credit_limit, now),
            )
        customer = Customer(
            customer_id=customer_id,
            phone=e164,
            name=e164,
            name_ur="",
            customer_type="household",
            credit_limit=config.default_new_customer_credit_limit,
            balance=0.0,
            is_new=True,
            language_pref="roman_urdu",
            created_at=now,
        )
        created_new = True

    result = SenderCheckResult(
        allowed=True,
        raw_sender=raw_sender,
        e164=e164,
        valid_number=True,
        registered=True,
        is_new_customer=customer.is_new,
        customer=customer,
    )
    log_trace(
        conn,
        trace_id=trace_id,
        step_name="sender_check",
        customer_id=customer.customer_id,
        input_data={"raw_sender": raw_sender, "e164": e164},
        output_data={
            "allowed": True,
            "e164": e164,
            "valid_number": True,
            "registered": True,
            "customer_id": customer.customer_id,
            "is_new_customer": customer.is_new,
            "created_new_record": created_new,
        },
        risk_flags=["new_customer"] if customer.is_new else [],
        tokens_in=0,
        tokens_out=0,
    )
    return result
