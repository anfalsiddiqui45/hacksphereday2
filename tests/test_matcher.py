"""Tests for matcher.py (exact alias, RapidFuzz, LLM fallback, ranking, price ambiguity, memory)."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest
from google.genai import types

from backend.config import ShopConfig
from backend.llm import lookup_term_cache
from backend.matcher import (
    get_last_confirmed_order,
    match_item,
    record_owner_correction,
    update_customer_item_stats,
)
from backend.models import LLMCandidatePick
from backend.traces import get_traces, new_trace_id


class _FakeMatcherModels:
    def __init__(self, picks: list[tuple[LLMCandidatePick, int, int]]) -> None:
        self._picks = list(picks)
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents: list, config: types.GenerateContentConfig):
        self.calls.append({"model": model, "contents": contents, "config": config})
        parsed, tok_in, tok_out = self._picks.pop(0)
        usage = SimpleNamespace(prompt_token_count=tok_in, candidates_token_count=tok_out)
        return SimpleNamespace(parsed=parsed, text=parsed.model_dump_json(), usage_metadata=usage)


class FakeMatcherClient:
    def __init__(self, picks: list[tuple[LLMCandidatePick, int, int]]) -> None:
        self.models = _FakeMatcherModels(picks)


def _add_rice_and_same_price_milk(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        INSERT INTO catalog (sku, name, name_ur, brand, category, aliases, alias_group, unit, base_price, is_active)
        VALUES
        ('RICE-BAS', 'Super Kernel Basmati Rice', 'باسمتی چاول', 'Guard', 'rice', '["chawal","rice","basmati"]', 'rice_kg', 'kg', 360, 1),
        ('RICE-SEL', 'Sella Rice', 'سیلا چاول', 'Guard', 'rice', '["chawal","rice","sella"]', 'rice_kg', 'kg', 270, 1),
        ('SAME-A', 'Brand A Tea', 'چائے اے', 'BrandA', 'tea', '["chai_same"]', 'tea_same', 'pack', 500, 1),
        ('SAME-B', 'Brand B Tea', 'چائے بی', 'BrandB', 'tea', '["chai_same"]', 'tea_same', 'pack', 500, 1)
        """
    )


def test_exact_alias_and_rapidfuzz_without_llm(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db
    client = FakeMatcherClient([])  # Must NOT be called

    exact = match_item(conn, "cheeni", customer_id="C1", trace_id=new_trace_id(), client=client)
    assert exact.status == "matched"
    assert exact.chosen is not None
    assert exact.chosen.sku == "SUGAR-01"
    assert exact.chosen.match_source == "exact_alias"
    assert len(client.models.calls) == 0

    fuzzy = match_item(conn, "olpar", customer_id="C1", trace_id=new_trace_id(), client=client)
    assert fuzzy.status == "matched"
    assert fuzzy.chosen is not None
    assert fuzzy.chosen.sku == "MILK-OLP"
    assert fuzzy.chosen.match_source == "rapidfuzz"
    assert len(client.models.calls) == 0


def test_llm_fallback_verifies_catalog_skus_and_logs_trace(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db
    pick = LLMCandidatePick(
        candidate_skus=["NONEXISTENT-SKU", "SUGAR-01"],
        reason="Meetha / sweetener matches white sugar",
    )
    client = FakeMatcherClient([(pick, 205, 29)])
    tid = new_trace_id()

    res = match_item(conn, "meetha powder", customer_id="C1", trace_id=tid, client=client)
    assert len(client.models.calls) == 1
    assert res.status == "matched"
    assert res.chosen is not None
    assert res.chosen.sku == "SUGAR-01"
    assert res.tokens_in == 205
    assert res.tokens_out == 29

    traces = get_traces(conn, trace_id=tid)
    llm_tr = [t for t in traces if t["step_name"] == "matcher_llm_fallback"][0]
    assert llm_tr["output"]["verified_skus"] == ["SUGAR-01"]
    assert "hallucinated_sku_filtered" in llm_tr["risk_flags"]


def test_price_aware_ambiguity_silent_when_same_price_asks_when_different(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db
    _add_rice_and_same_price_milk(conn)

    # Same price (500 == 500) -> choose silently!
    same_res = match_item(conn, "chai_same", customer_id="C1")
    assert same_res.status == "matched"
    assert same_res.needs_clarification is False
    assert same_res.chosen is not None
    assert same_res.chosen.sku in {"SAME-A", "SAME-B"}

    # Different prices (360 vs 270) with no history/correction -> must ask!
    diff_res = match_item(conn, "chawal", customer_id="C1")
    assert diff_res.status == "ambiguous"
    assert diff_res.needs_clarification is True
    assert diff_res.chosen is None
    assert "Super Kernel Basmati Rice" in diff_res.question
    assert "Sella Rice" in diff_res.question
    assert "360" in diff_res.question
    assert "270" in diff_res.question


def test_ranking_owner_correction_beats_purchase_count(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db
    _add_rice_and_same_price_milk(conn)

    # Customer C1 bought RICE-BAS 3 times -> "chawal" now resolves silently to RICE-BAS
    update_customer_item_stats(conn, "C1", [("RICE-BAS", 5.0), ("RICE-BAS", 5.0), ("RICE-BAS", 5.0)])
    by_stats = match_item(conn, "chawal", customer_id="C1")
    assert by_stats.status == "matched"
    assert by_stats.chosen is not None
    assert by_stats.chosen.sku == "RICE-BAS"
    assert by_stats.chosen.purchase_count == 3

    # Owner records correction for C1: "chawal" -> RICE-SEL (beats purchase_count=3!)
    record_owner_correction(conn, customer_id="C1", raw_term="chawal", corrected_sku="RICE-SEL")
    by_corr = match_item(conn, "chawal", customer_id="C1")
    assert by_corr.status == "matched"
    assert by_corr.chosen is not None
    assert by_corr.chosen.sku == "RICE-SEL"
    assert by_corr.chosen.correction_priority == 2

    # Also overwrote term_cache
    cached = lookup_term_cache(conn, "chawal")
    assert cached is not None
    assert cached["sku"] == "RICE-SEL"
    assert cached["source"] == "owner_correction"

    # Reject unknown SKU
    with pytest.raises(ValueError):
        record_owner_correction(conn, customer_id="C1", raw_term="x", corrected_sku="NOPE-99")


def test_explicit_brand_overrides_past_purchase_count(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db
    update_customer_item_stats(conn, "C1", [("MILK-OLP", 10.0)])

    # Generic "doodh" picks Olper's via purchase_count
    generic = match_item(conn, "doodh", customer_id="C1")
    assert generic.chosen is not None
    assert generic.chosen.sku == "MILK-OLP"

    # Explicit brand "Tarang" picks Tarang
    explicit = match_item(conn, "doodh", brand="Tarang", customer_id="C1")
    assert explicit.chosen is not None
    assert explicit.chosen.sku == "MILK-TRG"


def test_same_as_last_time_sql_lookup_and_prompt(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db

    # No confirmed order yet
    empty_res = get_last_confirmed_order(conn, "C1", trace_id=new_trace_id())
    assert empty_res.found is False

    # Insert an older confirmed order and a newer unconfirmed ('new') order
    conn.execute(
        """
        INSERT INTO orders (order_id, customer_id, status, total, created_at, updated_at, confirmed_at)
        VALUES
        ('ORD-1', 'C1', 'confirmed', 580, '2026-12-01T10:00:00+00:00', '2026-12-01T10:00:00+00:00', '2026-12-01T10:05:00+00:00'),
        ('ORD-2', 'C1', 'new', 145, '2026-12-04T10:00:00+00:00', '2026-12-04T10:00:00+00:00', NULL)
        """
    )
    conn.execute(
        """
        INSERT INTO order_items (order_id, sku, item_name, qty, unit, base_unit_price, unit_price, line_total)
        VALUES
        ('ORD-1', 'SUGAR-01', 'White Sugar', 2, 'kg', 145, 145, 290),
        ('ORD-1', 'MILK-OLP', 'Olper''s', 1, 'pack', 290, 290, 290),
        ('ORD-2', 'SUGAR-01', 'White Sugar', 1, 'kg', 145, 145, 145)
        """
    )

    tid = new_trace_id()
    last_res = get_last_confirmed_order(conn, "C1", trace_id=tid)
    assert last_res.found is True
    assert last_res.order_id == "ORD-1"
    assert len(last_res.items) == 2
    assert last_res.prompt_question == "Last time: 2 kg White Sugar, 1 pack Olper's. Same?"

    traces = get_traces(conn, trace_id=tid)
    assert traces[0]["step_name"] == "history_lookup"
    assert traces[0]["order_id"] == "ORD-1"
