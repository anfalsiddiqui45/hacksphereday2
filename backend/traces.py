"""Pipeline trace logging helper for the `traces` SQLite table."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from backend.db import utc_now_iso


def new_trace_id() -> str:
    """Generate a unique trace ID for an inbound message/pipeline execution."""
    return f"TRC-{uuid.uuid4().hex[:12]}"


def log_trace(
    conn: sqlite3.Connection,
    trace_id: str,
    step_name: str,
    input_data: Any,
    output_data: Any,
    risk_flags: list[str] | None = None,
    tokens_in: int = 0,
    tokens_out: int = 0,
    customer_id: str | None = None,
    order_id: str | None = None,
) -> int:
    """Write a pipeline step record to the `traces` table."""
    ts = utc_now_iso()
    in_json = json.dumps(input_data, ensure_ascii=False, default=str)
    out_json = json.dumps(output_data, ensure_ascii=False, default=str)
    flags_json = json.dumps(risk_flags or [], ensure_ascii=False)

    cur = conn.execute(
        """
        INSERT INTO traces (
            trace_id, customer_id, order_id, step_name,
            input_json, output_json, risk_flags,
            tokens_in, tokens_out, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            trace_id,
            customer_id,
            order_id,
            step_name,
            in_json,
            out_json,
            flags_json,
            int(tokens_in),
            int(tokens_out),
            ts,
        ),
    )
    return int(cur.lastrowid)


def get_traces(
    conn: sqlite3.Connection,
    trace_id: str | None = None,
    customer_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Query recorded traces, newest first (or chronological within a trace_id)."""
    clauses: list[str] = []
    params: list[Any] = []
    if trace_id:
        clauses.append("trace_id = ?")
        params.append(trace_id)
    if customer_id:
        clauses.append("customer_id = ?")
        params.append(customer_id)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order = "ORDER BY id ASC" if trace_id else "ORDER BY id DESC"
    params.append(limit)

    rows = conn.execute(
        f"""
        SELECT id, trace_id, customer_id, order_id, step_name,
               input_json, output_json, risk_flags,
               tokens_in, tokens_out, timestamp
        FROM traces
        {where}
        {order}
        LIMIT ?
        """,
        tuple(params),
    ).fetchall()

    results: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["input"] = json.loads(item.pop("input_json"))
        item["output"] = json.loads(item.pop("output_json"))
        item["risk_flags"] = json.loads(item["risk_flags"])
        results.append(item)
    return results
