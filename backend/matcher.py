"""Catalog SKU matching (exact alias, RapidFuzz, LLM fallback) and customer memory."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from typing import Any

from google import genai
from google.genai import types
from rapidfuzz import fuzz

from backend.config import get_llm_model
from backend.db import begin_immediate, utc_now_iso
from backend.llm import overwrite_term_cache_from_correction
from backend.models import (
    LLMCandidatePick,
    LastOrderItem,
    LastOrderResult,
    MatchCandidate,
    MatchResult,
)
from backend.pricing import format_amount, get_effective_base_price
from backend.traces import log_trace

FUZZY_MATCH_THRESHOLD = 70.0
FUZZY_AMBIGUITY_HIGH_CONF = 85.0
CANDIDATE_TIE_EPSILON = 3.0


def _norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _create_genai_client(api_key: str | None = None) -> genai.Client:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if key:
        return genai.Client(api_key=key)
    return genai.Client()


def _load_active_catalog(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT c.sku, c.name, c.name_ur, c.brand, c.category, c.aliases,
               c.alias_group, c.unit, c.base_price, c.daily_price,
               COALESCE(s.qty, 0.0) AS stock_qty
        FROM catalog c
        LEFT JOIN stock s ON s.sku = c.sku
        WHERE c.is_active = 1
        ORDER BY c.sku ASC
        """
    ).fetchall()

    catalog: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        try:
            item["aliases_list"] = [str(a).strip() for a in json.loads(item["aliases"] or "[]") if str(a).strip()]
        except json.JSONDecodeError:
            item["aliases_list"] = []
        item["effective_price"] = get_effective_base_price(item["base_price"], item["daily_price"])
        catalog.append(item)
    return catalog


def _get_customer_stats_map(conn: sqlite3.Connection, customer_id: str | None) -> dict[str, int]:
    if not customer_id:
        return {}
    rows = conn.execute(
        "SELECT sku, purchase_count FROM customer_item_stats WHERE customer_id = ?",
        (customer_id,),
    ).fetchall()
    return {r["sku"]: int(r["purchase_count"]) for r in rows}


def _get_corrections_map(
    conn: sqlite3.Connection,
    customer_id: str | None,
    terms: list[str],
) -> dict[str, int]:
    """Return {sku: priority} where customer correction=2, global correction=1."""
    norm_terms = [_norm(t) for t in terms if _norm(t)]
    if not norm_terms:
        return {}

    placeholders = ",".join("?" for _ in norm_terms)
    result: dict[str, int] = {}

    if customer_id:
        rows = conn.execute(
            f"""
            SELECT corrected_sku
            FROM corrections
            WHERE customer_id = ? AND normalized_term IN ({placeholders})
            ORDER BY id DESC
            """,
            (customer_id, *norm_terms),
        ).fetchall()
        for r in rows:
            result.setdefault(r["corrected_sku"], 2)

    global_rows = conn.execute(
        f"""
        SELECT corrected_sku
        FROM corrections
        WHERE customer_id IS NULL AND normalized_term IN ({placeholders})
        ORDER BY id DESC
        """,
        tuple(norm_terms),
    ).fetchall()
    for r in global_rows:
        result.setdefault(r["corrected_sku"], 1)

    return result


def _brand_matches(item_row: dict[str, Any], brand: str) -> int:
    b = _norm(brand)
    if not b:
        return 0
    item_brand = _norm(item_row.get("brand"))
    item_name = _norm(item_row.get("name"))
    aliases = [_norm(a) for a in item_row.get("aliases_list", [])]
    if item_brand and (b == item_brand or b in item_brand or item_brand in b):
        return 1
    if b in item_name or b in aliases:
        return 1
    return 0


def _ask_llm_catalog_candidates(
    conn: sqlite3.Connection,
    query: str,
    catalog: list[dict[str, Any]],
    trace_id: str | None = None,
    customer_id: str | None = None,
    client: Any | None = None,
) -> tuple[list[str], int, int]:
    """Fallback: ask Gemini to pick candidate SKUs FROM THE CATALOG, then verify SKUs exist."""
    if client is None and not os.environ.get("GEMINI_API_KEY"):
        return [], 0, 0

    valid_skus = {item["sku"] for item in catalog}
    compact_catalog = [
        {
            "sku": item["sku"],
            "name": item["name"],
            "name_ur": item["name_ur"],
            "brand": item["brand"],
            "unit": item["unit"],
            "aliases": item["aliases_list"],
        }
        for item in catalog
    ]

    model_name = get_llm_model()
    genai_client = client or _create_genai_client()
    prompt_text = (
        f"Customer asked for item: {query!r}\n"
        f"Catalog SKUs: {json.dumps(compact_catalog, ensure_ascii=False)}\n"
        "Pick the most plausible matching SKUs strictly from the catalog list above."
    )
    config = types.GenerateContentConfig(
        system_instruction=(
            "You match a customer's grocery item phrase to existing catalog SKUs. "
            "Return ONLY SKUs that appear verbatim in the provided catalog list."
        ),
        response_mime_type="application/json",
        response_schema=LLMCandidatePick,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])]
    response = genai_client.models.generate_content(
        model=model_name,
        contents=contents,
        config=config,
    )

    usage = getattr(response, "usage_metadata", None)
    tok_in = int(getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
    tok_out = int(getattr(usage, "candidates_token_count", 0) or 0) if usage else 0

    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        pick = parsed if isinstance(parsed, LLMCandidatePick) else LLMCandidatePick.model_validate(parsed)
    else:
        raw = getattr(response, "text", "") or "{}"
        pick = LLMCandidatePick.model_validate_json(raw)

    # Code verifies each returned SKU actually exists in catalog
    verified_skus = [sku for sku in pick.candidate_skus if sku in valid_skus]

    if trace_id:
        log_trace(
            conn,
            trace_id=trace_id,
            step_name="matcher_llm_fallback",
            customer_id=customer_id,
            input_data={"query": query, "model": model_name},
            output_data={
                "raw_skus": pick.candidate_skus,
                "verified_skus": verified_skus,
                "reason": pick.reason,
            },
            risk_flags=(
                ["hallucinated_sku_filtered"]
                if len(verified_skus) < len(pick.candidate_skus)
                else []
            ),
            tokens_in=tok_in,
            tokens_out=tok_out,
        )
    return verified_skus, tok_in, tok_out


def match_item(
    conn: sqlite3.Connection,
    raw_item: str,
    brand: str = "",
    customer_id: str | None = None,
    trace_id: str | None = None,
    client: Any | None = None,
    fuzzy_threshold: float = FUZZY_MATCH_THRESHOLD,
    currency: str = "Rs",
) -> MatchResult:
    """Match an extracted item phrase to catalog SKUs.

    Order:
    1. Owner corrections (customer-specific first, then global)
    2. Exact alias / name / SKU match
    3. RapidFuzz over names, Urdu names, and aliases
    4. LLM fallback (only if still ambiguous/unmatched) with strict catalog SKU verification

    Ranking: owner correction -> explicit brand match -> customer purchase_count -> match_score.
    If tied top candidates have the same price, chooses silently. Asks only when price differs.
    """
    item_norm = _norm(raw_item)
    brand_norm = _norm(brand)
    combined_query = _norm(f"{brand} {raw_item}".strip()) if brand_norm else item_norm

    catalog = _load_active_catalog(conn)
    catalog_by_sku = {c["sku"]: c for c in catalog}
    stats_map = _get_customer_stats_map(conn, customer_id)
    corrections_map = _get_corrections_map(
        conn,
        customer_id=customer_id,
        terms=[combined_query, item_norm],
    )

    candidate_scores: dict[str, tuple[float, str]] = {}

    # 1. Owner corrections inject verified catalog SKUs directly
    for corr_sku in corrections_map:
        if corr_sku in catalog_by_sku:
            candidate_scores[corr_sku] = (100.0, "owner_correction")

    # 2. Exact alias / name / SKU match
    exact_hits: list[str] = []
    for prod in catalog:
        targets = {
            _norm(prod["sku"]),
            _norm(prod["name"]),
            _norm(prod["name_ur"]),
            *(_norm(a) for a in prod["aliases_list"]),
        }
        targets.discard("")
        if combined_query in targets or (item_norm and item_norm in targets):
            exact_hits.append(prod["sku"])
            if prod["sku"] not in candidate_scores:
                candidate_scores[prod["sku"]] = (100.0, "exact_alias")

    # 3. RapidFuzz over names and aliases (when no exact hits exist)
    if not exact_hits and item_norm:
        for prod in catalog:
            targets = [
                prod["name"],
                prod["name_ur"],
                f"{prod['brand']} {prod['name']}".strip(),
                *prod["aliases_list"],
            ]
            best = 0.0
            for t in targets:
                t_norm = _norm(t)
                if not t_norm:
                    continue
                score = max(
                    float(fuzz.WRatio(combined_query, t_norm)),
                    float(fuzz.token_set_ratio(combined_query, t_norm)),
                    float(fuzz.WRatio(item_norm, t_norm)),
                )
                if score > best:
                    best = score
            if best >= fuzzy_threshold and prod["sku"] not in candidate_scores:
                candidate_scores[prod["sku"]] = (round(best, 2), "rapidfuzz")

    # 4. LLM fallback ONLY if no candidates found, or fuzzy candidates are genuinely ambiguous
    tok_in = 0
    tok_out = 0
    sorted_fuzzy = sorted(
        (sc for _, (sc, src) in candidate_scores.items() if src == "rapidfuzz"),
        reverse=True,
    )
    fuzzy_is_ambiguous = (
        not exact_hits
        and not corrections_map
        and len(sorted_fuzzy) > 1
        and (sorted_fuzzy[0] - sorted_fuzzy[1]) <= CANDIDATE_TIE_EPSILON
        and sorted_fuzzy[0] < FUZZY_AMBIGUITY_HIGH_CONF
    )
    needs_llm_fallback = (not candidate_scores) or fuzzy_is_ambiguous
    if needs_llm_fallback and combined_query:
        llm_skus, tok_in, tok_out = _ask_llm_catalog_candidates(
            conn,
            query=combined_query,
            catalog=catalog,
            trace_id=trace_id,
            customer_id=customer_id,
            client=client,
        )
        for rank_idx, sku in enumerate(llm_skus):
            if sku not in candidate_scores:
                # Slight descending tie-break preserving LLM preference order
                candidate_scores[sku] = (round(80.0 - rank_idx * 0.5, 2), "llm_fallback")

    # Build and rank MatchCandidate list
    candidates: list[MatchCandidate] = []
    for sku, (score, source) in candidate_scores.items():
        prod = catalog_by_sku[sku]
        candidates.append(
            MatchCandidate(
                sku=sku,
                name=prod["name"],
                name_ur=prod["name_ur"],
                brand=prod["brand"],
                category=prod["category"],
                unit=prod["unit"],
                effective_price=float(prod["effective_price"]),
                stock_qty=float(prod["stock_qty"]),
                correction_priority=corrections_map.get(sku, 0),
                brand_match=_brand_matches(prod, brand),
                purchase_count=stats_map.get(sku, 0),
                match_score=score,
                match_source=source,
            )
        )

    candidates.sort(
        key=lambda c: (
            c.correction_priority,
            c.brand_match,
            c.purchase_count,
            c.match_score,
        ),
        reverse=True,
    )

    if not candidates:
        result = MatchResult(
            raw_item=raw_item,
            brand=brand,
            status="unmatched",
            chosen=None,
            candidates=[],
            needs_clarification=True,
            question=f"Which item did you mean by '{combined_query or raw_item}'?",
            tokens_in=tok_in,
            tokens_out=tok_out,
        )
    else:
        top = candidates[0]
        # Tied competitors: same correction tier, same brand match tier, same purchase_count,
        # and match_score within epsilon.
        tied = [
            c
            for c in candidates
            if c.correction_priority == top.correction_priority
            and c.brand_match == top.brand_match
            and c.purchase_count == top.purchase_count
            and (top.match_score - c.match_score) <= CANDIDATE_TIE_EPSILON
        ]

        distinct_prices = {round(c.effective_price, 2) for c in tied}
        if len(tied) > 1 and len(distinct_prices) > 1:
            options_str = " or ".join(
                f"{c.name} ({currency} {format_amount(c.effective_price)}/{c.unit})"
                for c in tied[:3]
            )
            result = MatchResult(
                raw_item=raw_item,
                brand=brand,
                status="ambiguous",
                chosen=None,
                candidates=tied,
                needs_clarification=True,
                question=f"For '{raw_item}', would you like {options_str}?",
                tokens_in=tok_in,
                tokens_out=tok_out,
            )
        else:
            # Either single winner, or all tied candidates share the exact same price -> choose silently
            result = MatchResult(
                raw_item=raw_item,
                brand=brand,
                status="matched",
                chosen=top,
                candidates=candidates,
                needs_clarification=False,
                tokens_in=tok_in,
                tokens_out=tok_out,
            )

    if trace_id:
        log_trace(
            conn,
            trace_id=trace_id,
            step_name="item_match",
            customer_id=customer_id,
            input_data={"raw_item": raw_item, "brand": brand},
            output_data={
                "status": result.status,
                "chosen_sku": result.chosen.sku if result.chosen else None,
                "candidate_skus": [c.sku for c in result.candidates],
                "question": result.question,
            },
            risk_flags=["ambiguous_price_choice"] if result.status == "ambiguous" else [],
            tokens_in=0,
            tokens_out=0,
        )

    return result


def get_last_confirmed_order(
    conn: sqlite3.Connection,
    customer_id: str,
    trace_id: str | None = None,
) -> LastOrderResult:
    """SQL lookup on the customer's last confirmed order; formats 'Last time: ... Same?'."""
    order_row = conn.execute(
        """
        SELECT order_id, confirmed_at
        FROM orders
        WHERE customer_id = ?
          AND status IN ('confirmed', 'packed', 'delivered')
        ORDER BY COALESCE(confirmed_at, created_at) DESC, rowid DESC
        LIMIT 1
        """,
        (customer_id,),
    ).fetchone()

    if order_row is None:
        res = LastOrderResult(
            found=False,
            prompt_question="I couldn't find a previous confirmed order for you. What would you like to order today?",
        )
    else:
        item_rows = conn.execute(
            """
            SELECT sku, item_name, qty, unit, unit_price, line_total
            FROM order_items
            WHERE order_id = ?
            ORDER BY id ASC
            """,
            (order_row["order_id"],),
        ).fetchall()
        items = [
            LastOrderItem(
                sku=r["sku"],
                item_name=r["item_name"],
                qty=float(r["qty"]),
                unit=r["unit"],
                unit_price=float(r["unit_price"]),
                line_total=float(r["line_total"]),
            )
            for r in item_rows
        ]
        summary = ", ".join(
            f"{format_amount(i.qty)} {i.unit} {i.item_name}" for i in items
        )
        res = LastOrderResult(
            found=True,
            order_id=order_row["order_id"],
            confirmed_at=order_row["confirmed_at"],
            items=items,
            prompt_question=f"Last time: {summary}. Same?",
        )

    if trace_id:
        log_trace(
            conn,
            trace_id=trace_id,
            step_name="history_lookup",
            customer_id=customer_id,
            order_id=res.order_id,
            input_data={"customer_id": customer_id},
            output_data=res.model_dump(),
            tokens_in=0,
            tokens_out=0,
        )
    return res


def update_customer_item_stats(
    conn: sqlite3.Connection,
    customer_id: str,
    items: list[tuple[str, float]],
    in_existing_tx: bool = False,
) -> None:
    """Increment purchase_count and total_qty in customer_item_stats after confirmation."""
    now = utc_now_iso()

    def _run() -> None:
        for sku, qty in items:
            conn.execute(
                """
                INSERT INTO customer_item_stats (customer_id, sku, purchase_count, total_qty, last_purchased_at)
                VALUES (?, ?, 1, ?, ?)
                ON CONFLICT(customer_id, sku) DO UPDATE SET
                    purchase_count = customer_item_stats.purchase_count + 1,
                    total_qty = ROUND(customer_item_stats.total_qty + excluded.total_qty, 6),
                    last_purchased_at = excluded.last_purchased_at
                """,
                (customer_id, sku, float(qty), now),
            )

    if in_existing_tx:
        _run()
        return

    with begin_immediate(conn):
        _run()


def record_owner_correction(
    conn: sqlite3.Connection,
    customer_id: str | None,
    raw_term: str,
    corrected_sku: str,
    source: str = "owner",
    in_existing_tx: bool = False,
) -> None:
    """Write an owner correction to `corrections` and overwrite `term_cache`."""
    cat_row = conn.execute(
        "SELECT sku, name, unit FROM catalog WHERE sku = ? AND is_active = 1",
        (corrected_sku,),
    ).fetchone()
    if cat_row is None:
        raise ValueError(f"Cannot record correction for unknown/inactive SKU: {corrected_sku}")

    norm_term = _norm(raw_term)
    now = utc_now_iso()

    def _run() -> None:
        conn.execute(
            """
            INSERT INTO corrections (customer_id, raw_term, normalized_term, corrected_sku, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (customer_id, raw_term, norm_term, corrected_sku, source, now),
        )
        overwrite_term_cache_from_correction(
            conn,
            raw_term=raw_term,
            corrected_sku=corrected_sku,
            item_name=cat_row["name"],
            unit=cat_row["unit"],
        )

    if in_existing_tx:
        _run()
        return

    with begin_immediate(conn):
        _run()
