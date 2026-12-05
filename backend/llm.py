"""Gemini LLM extraction (text, audio, photo), term_cache, and post-LLM validation."""

from __future__ import annotations

import mimetypes
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from backend.config import get_llm_model
from backend.db import begin_immediate, utc_now_iso
from backend.models import (
    ExtractedLine,
    ExtractionResult,
    IntentEnum,
    UnitEnum,
    ValidatedExtraction,
    ValidationIssue,
)
from backend.traces import log_trace
from backend.units import URDU_NUMBER_WORDS, normalize_unit, resolve_urdu_quantity

EXTRACTION_SYSTEM_PROMPT = """You extract structured order information from WhatsApp messages for a Pakistani kiryana/wholesale store.
Messages may be in Roman Urdu, Urdu script, English, mixed language, voice audio, or handwritten list photos.

Rules:
1. Return `intent`: order | edit | confirm | reject | complaint | question | other.
2. Return `language` (e.g. roman_urdu, urdu, english, mixed) and `transcript` (verbatim text or exact transcription of audio/handwritten photo).
3. Set `references_history = true` if the customer asks for "same as last time", "wohi doodh jo pichli baar liya", "the usual", or repeats a past order.
4. For each item in `lines`:
   - `item`: product name without quantity/unit.
   - `quantity_raw`: exact quantity phrase as heard/written (e.g. "dedh", "2", "aadha", "500").
   - `quantity_value`: numeric float. Resolve Urdu words: aadha=0.5, pauna=0.75, sawa=1.25, dedh=1.5, dhai=2.5. If digits appear, match them exactly.
   - `unit_raw`: exact unit word as heard/written (e.g. "darjan", "paao", "kilo", or "" if absent).
   - `unit`: one of kg, g, l, ml, pcs, dozen, pack, paao, unknown. If no unit was stated, use unknown.
   - `brand`: brand name if stated, else "".
   - `confidence`: 0.0 to 1.0 (use < 0.6 when handwriting/audio/meaning is unclear).

5. If `intent == "edit"`, populate `edit_actions` with one or more of:
   - `action="remove"` with `item`
   - `action="set_qty"` with `item`, `quantity_raw`, `quantity_value`, `unit_raw`, `unit`
   - `action="change_delivery_date"` with `delivery_date`

Examples:
- "2 kg cheeni aur dedh darjan anday" -> intent="order", lines=[{item:"cheeni", quantity_raw:"2", quantity_value:2, unit_raw:"kg", unit:"kg", confidence:0.95}, {item:"anday", quantity_raw:"dedh", quantity_value:1.5, unit_raw:"darjan", unit:"dozen", confidence:0.95}]
- "1 paao chai patti Tapal" -> intent="order", lines=[{item:"chai patti", brand:"Tapal", quantity_raw:"1", quantity_value:1, unit_raw:"paao", unit:"paao", confidence:0.95}]
- "wohi doodh jo pichli baar liya tha" -> intent="order", references_history=true, lines=[{item:"doodh", quantity_raw:"", quantity_value:1, unit_raw:"", unit:"unknown", confidence:0.8}]
- "cheeni hata dein aur atta 10 kg kar dein" -> intent="edit", edit_actions=[{action:"remove", item:"cheeni"}, {action:"set_qty", item:"atta", quantity_raw:"10", quantity_value:10, unit_raw:"kg", unit:"kg"}]
- "haan confirm hai bhej dein" -> intent="confirm", lines=[]
- "2 anday dena" -> intent="order", lines=[{item:"anday", quantity_raw:"2", quantity_value:2, unit_raw:"", unit:"unknown", confidence:0.9}]
"""

URDU_DIGITS_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def _normalize_term(term: str) -> str:
    return re.sub(r"\s+", " ", str(term).strip().lower())


_AUDIO_EXT_MIME: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}

_IMAGE_EXT_MIME: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def resolve_media_mime_type(
    msg_type: str,
    media_path: str | Path | None = None,
    mime_type: str | None = None,
) -> str:
    """Resolve MIME type from explicit value or media_path extension."""
    if mime_type:
        norm = mime_type.strip().lower()
        return "audio/wav" if norm == "audio/x-wav" else norm

    if media_path is not None:
        ext = Path(media_path).suffix.lower()
        if msg_type == "audio" and ext in _AUDIO_EXT_MIME:
            return _AUDIO_EXT_MIME[ext]
        if msg_type == "image" and ext in _IMAGE_EXT_MIME:
            return _IMAGE_EXT_MIME[ext]
        guessed, _ = mimetypes.guess_type(str(media_path))
        if guessed:
            return "audio/wav" if guessed == "audio/x-wav" else guessed

    return "audio/ogg" if msg_type == "audio" else "image/jpeg"


def _create_genai_client(api_key: str | None = None) -> genai.Client:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if key:
        return genai.Client(api_key=key)
    return genai.Client()


def _extract_usage_tokens(response: Any) -> tuple[int, int]:
    """Read real prompt/candidate token counts from Gemini usage_metadata."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0
    tokens_in = int(getattr(usage, "prompt_token_count", 0) or 0)
    tokens_out = int(getattr(usage, "candidates_token_count", 0) or 0)
    return tokens_in, tokens_out


def lookup_term_cache(conn: sqlite3.Connection, term: str) -> sqlite3.Row | None:
    """Look up a normalized term in term_cache."""
    norm = _normalize_term(term)
    if not norm:
        return None
    return conn.execute(
        "SELECT * FROM term_cache WHERE normalized_term = ?",
        (norm,),
    ).fetchone()


def save_term_cache(
    conn: sqlite3.Connection,
    raw_term: str,
    sku: str | None,
    item_name: str,
    unit: str,
    quantity_value: float | None = None,
    confidence: float = 1.0,
    source: str = "customer_confirmed",
) -> None:
    """Save a high-confidence resolved term after customer confirmation or correction."""
    norm = _normalize_term(raw_term)
    if not norm:
        return
    now = utc_now_iso()
    in_tx = conn.in_transaction
    if not in_tx:
        with begin_immediate(conn):
            conn.execute(
                """
                INSERT INTO term_cache (
                    normalized_term, raw_term, sku, item_name, unit,
                    quantity_value, confidence, source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(normalized_term) DO UPDATE SET
                    raw_term = excluded.raw_term,
                    sku = excluded.sku,
                    item_name = excluded.item_name,
                    unit = excluded.unit,
                    quantity_value = excluded.quantity_value,
                    confidence = excluded.confidence,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                (norm, raw_term, sku, item_name, unit, quantity_value, confidence, source, now),
            )
    else:
        conn.execute(
            """
            INSERT INTO term_cache (
                normalized_term, raw_term, sku, item_name, unit,
                quantity_value, confidence, source, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(normalized_term) DO UPDATE SET
                raw_term = excluded.raw_term,
                sku = excluded.sku,
                item_name = excluded.item_name,
                unit = excluded.unit,
                quantity_value = excluded.quantity_value,
                confidence = excluded.confidence,
                source = excluded.source,
                updated_at = excluded.updated_at
            """,
            (norm, raw_term, sku, item_name, unit, quantity_value, confidence, source, now),
        )


def overwrite_term_cache_from_correction(
    conn: sqlite3.Connection,
    raw_term: str,
    corrected_sku: str,
    item_name: str,
    unit: str,
) -> None:
    """Owner correction overwrites any previous term_cache entry for this term."""
    save_term_cache(
        conn,
        raw_term=raw_term,
        sku=corrected_sku,
        item_name=item_name,
        unit=unit,
        confidence=1.0,
        source="owner_correction",
    )


def _try_parse_cached_clause(conn: sqlite3.Connection, clause: str) -> ExtractedLine | None:
    """Attempt to resolve a single text clause like '2 kg cheeni' or 'dedh darjan anday' via term_cache."""
    cleaned = clause.strip()
    if not cleaned:
        return None

    # 1. Exact full-clause match in term_cache
    exact = lookup_term_cache(conn, cleaned)
    if exact and exact["confidence"] >= 0.6 and exact["quantity_value"] is not None:
        unit_str = normalize_unit(exact["unit"])
        return ExtractedLine(
            item=exact["item_name"] or exact["raw_term"],
            quantity_raw=str(exact["quantity_value"]),
            quantity_value=float(exact["quantity_value"]),
            unit_raw=exact["unit"],
            unit=UnitEnum(unit_str) if unit_str in UnitEnum._value2member_map_ else UnitEnum.UNKNOWN,
            brand="",
            confidence=float(exact["confidence"]),
        )

    # 2. "<qty_phrase> <optional_unit> <cached_item_term>"
    tokens = cleaned.split()
    if len(tokens) < 2:
        return None

    qty_val: float | None = None
    qty_raw = ""
    rest_idx = 0

    # Check 2-word Urdu numbers like "saadhe teen"
    if len(tokens) >= 3 and f"{tokens[0].lower()} {tokens[1].lower()}" in URDU_NUMBER_WORDS:
        qty_raw = f"{tokens[0]} {tokens[1]}"
        qty_val = URDU_NUMBER_WORDS[qty_raw.lower()]
        rest_idx = 2
    else:
        qty_raw = tokens[0]
        qty_val = resolve_urdu_quantity(qty_raw.translate(URDU_DIGITS_MAP))
        rest_idx = 1

    if qty_val is None or rest_idx >= len(tokens):
        return None

    unit_raw = ""
    unit_val = UnitEnum.UNKNOWN
    candidate_unit = normalize_unit(tokens[rest_idx])
    if candidate_unit != UnitEnum.UNKNOWN.value and rest_idx + 1 < len(tokens):
        unit_raw = tokens[rest_idx]
        unit_val = UnitEnum(candidate_unit)
        item_phrase = " ".join(tokens[rest_idx + 1 :])
    else:
        item_phrase = " ".join(tokens[rest_idx:])

    cached = lookup_term_cache(conn, item_phrase)
    if cached is None or cached["confidence"] < 0.6:
        return None

    if unit_val == UnitEnum.UNKNOWN and cached["unit"] and cached["unit"] != "unknown":
        cached_u = normalize_unit(cached["unit"])
        if cached_u != UnitEnum.UNKNOWN.value:
            unit_val = UnitEnum(cached_u)
            unit_raw = cached["unit"]

    return ExtractedLine(
        item=cached["item_name"] or item_phrase,
        quantity_raw=qty_raw,
        quantity_value=float(qty_val),
        unit_raw=unit_raw,
        unit=unit_val,
        brand="",
        confidence=float(cached["confidence"]),
    )


def try_resolve_text_from_cache(conn: sqlite3.Connection, text: str) -> ExtractionResult | None:
    """Resolve simple order text completely from term_cache before calling Gemini."""
    stripped = text.strip()
    if not stripped:
        return None

    clauses = [c.strip() for c in re.split(r"(?:,|\band\b|\baur\b|اور)+", stripped, flags=re.IGNORECASE) if c.strip()]
    if not clauses:
        return None

    resolved_lines: list[ExtractedLine] = []
    for clause in clauses:
        line = _try_parse_cached_clause(conn, clause)
        if line is None:
            return None
        resolved_lines.append(line)

    return ExtractionResult(
        intent=IntentEnum.ORDER,
        language="roman_urdu",
        transcript=stripped,
        references_history=False,
        lines=resolved_lines,
    )


def _extract_digits_number(quantity_raw: str) -> float | None:
    """If quantity_raw contains numeric digits (or a/b fraction), parse exact float."""
    if not quantity_raw:
        return None
    normalized = quantity_raw.translate(URDU_DIGITS_MAP).strip()

    frac_match = re.fullmatch(r"(\d+)\s*/\s*(\d+)", normalized)
    if frac_match:
        den = float(frac_match.group(2))
        if den != 0:
            return float(frac_match.group(1)) / den

    nums = re.findall(r"\d+(?:\.\d+)?", normalized)
    if len(nums) == 1:
        return float(nums[0])
    return None


def validate_extraction(extraction: ExtractionResult) -> list[ValidationIssue]:
    """Deterministic post-LLM validation checks on extracted lines."""
    issues: list[ValidationIssue] = []

    if extraction.intent not in {IntentEnum.ORDER, IntentEnum.EDIT}:
        return issues

    if extraction.references_history:
        return issues

    for idx, line in enumerate(extraction.lines):
        if line.confidence < 0.6:
            issues.append(
                ValidationIssue(
                    line_index=idx,
                    code="low_confidence",
                    message=f"Could you please clarify '{line.item}' ({line.quantity_raw} {line.unit_raw})?",
                    line=line,
                )
            )
            continue

        if line.quantity_value <= 0:
            issues.append(
                ValidationIssue(
                    line_index=idx,
                    code="invalid_quantity",
                    message=f"What quantity of {line.item} would you like?",
                    line=line,
                )
            )
            continue

        raw_digit_num = _extract_digits_number(line.quantity_raw)
        if raw_digit_num is not None and abs(raw_digit_num - line.quantity_value) > 1e-6:
            issues.append(
                ValidationIssue(
                    line_index=idx,
                    code="quantity_digit_mismatch",
                    message=(
                        f"You wrote '{line.quantity_raw}' for {line.item}. "
                        f"Please confirm the exact quantity."
                    ),
                    line=line,
                )
            )
            continue

        if line.unit == UnitEnum.UNKNOWN:
            issues.append(
                ValidationIssue(
                    line_index=idx,
                    code="unknown_unit",
                    message=f"Which unit for {line.quantity_raw or line.quantity_value} {line.item} (e.g. kg, pack, dozen)?",
                    line=line,
                )
            )

    return issues


def extract_message(
    conn: sqlite3.Connection,
    trace_id: str,
    msg_type: str = "text",
    text: str = "",
    media_bytes: bytes | None = None,
    media_path: str | Path | None = None,
    mime_type: str | None = None,
    customer_id: str | None = None,
    order_id: str | None = None,
    client: Any | None = None,
) -> ValidatedExtraction:
    """Extract structured order intent & lines from text, audio, or image.

    Checks term_cache before calling Gemini for text messages, sends audio/images
    directly to Gemini with ThinkingLevel.LOW and Pydantic structured output,
    logs real token counts to `traces`, and runs deterministic post-validation.
    """
    model_name = get_llm_model()

    # 1. Term cache check before calling LLM (text messages only)
    if msg_type == "text" and text.strip():
        cached_extraction = try_resolve_text_from_cache(conn, text)
        if cached_extraction is not None:
            log_trace(
                conn,
                trace_id=trace_id,
                step_name="term_cache_hit",
                customer_id=customer_id,
                order_id=order_id,
                input_data={"msg_type": msg_type, "text": text},
                output_data=cached_extraction.model_dump(),
                risk_flags=[],
                tokens_in=0,
                tokens_out=0,
            )
            issues = validate_extraction(cached_extraction)
            log_trace(
                conn,
                trace_id=trace_id,
                step_name="llm_post_validation",
                customer_id=customer_id,
                order_id=order_id,
                input_data=cached_extraction.model_dump(),
                output_data={"issues": [i.model_dump() for i in issues]},
                risk_flags=[i.code for i in issues],
                tokens_in=0,
                tokens_out=0,
            )
            return ValidatedExtraction(
                extraction=cached_extraction,
                issues=issues,
                needs_clarification=len(issues) > 0,
                from_cache=True,
                tokens_in=0,
                tokens_out=0,
                model="term_cache",
            )

        log_trace(
            conn,
            trace_id=trace_id,
            step_name="term_cache_lookup",
            customer_id=customer_id,
            order_id=order_id,
            input_data={"text": text},
            output_data={"cache_hit": False},
            tokens_in=0,
            tokens_out=0,
        )

    # 2. Build multimodal user content (no prefilled model turns, no empty turns)
    parts: list[Any] = []
    if msg_type in {"audio", "image"}:
        raw_bytes = media_bytes
        if raw_bytes is None and media_path is not None:
            raw_bytes = Path(media_path).read_bytes()
        if not raw_bytes:
            raise ValueError(f"Missing media payload for msg_type='{msg_type}'")
        resolved_mime = resolve_media_mime_type(msg_type, media_path=media_path, mime_type=mime_type)
        parts.append(types.Part.from_bytes(data=raw_bytes, mime_type=resolved_mime))
        prompt_hint = (
            text.strip()
            or (
                "Transcribe this customer voice note and extract the order details."
                if msg_type == "audio"
                else "Read this handwritten grocery list photo and extract the order details."
            )
        )
        parts.append(types.Part.from_text(text=prompt_hint))
    else:
        if not text.strip():
            raise ValueError("Text message cannot be empty")
        parts.append(types.Part.from_text(text=text.strip()))

    contents = [types.Content(role="user", parts=parts)]

    # Strict Gemini API rules: no temperature/top_p/top_k/candidate_count/penalties, LOW thinking
    config = types.GenerateContentConfig(
        system_instruction=EXTRACTION_SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=ExtractionResult,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )

    genai_client = client or _create_genai_client()
    response = genai_client.models.generate_content(
        model=model_name,
        contents=contents,
        config=config,
    )

    tokens_in, tokens_out = _extract_usage_tokens(response)

    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        extraction = (
            parsed
            if isinstance(parsed, ExtractionResult)
            else ExtractionResult.model_validate(parsed)
        )
    else:
        raw_text = getattr(response, "text", "") or ""
        extraction = ExtractionResult.model_validate_json(raw_text)

    if msg_type == "text" and not extraction.transcript:
        extraction.transcript = text.strip()

    log_trace(
        conn,
        trace_id=trace_id,
        step_name="llm_extract",
        customer_id=customer_id,
        order_id=order_id,
        input_data={
            "msg_type": msg_type,
            "text": text,
            "mime_type": resolved_mime if msg_type in {"audio", "image"} else mime_type,
            "model": model_name,
        },
        output_data=extraction.model_dump(),
        risk_flags=[],
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )

    # 3. Deterministic post-LLM validation
    issues = validate_extraction(extraction)
    log_trace(
        conn,
        trace_id=trace_id,
        step_name="llm_post_validation",
        customer_id=customer_id,
        order_id=order_id,
        input_data={"line_count": len(extraction.lines)},
        output_data={"issues": [i.model_dump() for i in issues]},
        risk_flags=[i.code for i in issues],
        tokens_in=0,
        tokens_out=0,
    )

    return ValidatedExtraction(
        extraction=extraction,
        issues=issues,
        needs_clarification=len(issues) > 0,
        from_cache=False,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        model=model_name,
    )


def phrase_reply(
    conn: sqlite3.Connection,
    trace_id: str,
    instruction_text: str,
    language: str = "roman_urdu",
    customer_id: str | None = None,
    order_id: str | None = None,
    client: Any | None = None,
) -> str:
    """Optionally use Gemini to phrase a natural WhatsApp reply from deterministic content.

    Falls back to deterministic `instruction_text` if no API key/client is available.
    """
    if client is None and not os.environ.get("GEMINI_API_KEY"):
        log_trace(
            conn,
            trace_id=trace_id,
            step_name="reply_template",
            customer_id=customer_id,
            order_id=order_id,
            input_data={"language": language, "text": instruction_text},
            output_data={"reply": instruction_text},
            tokens_in=0,
            tokens_out=0,
        )
        return instruction_text

    model_name = get_llm_model()
    genai_client = client or _create_genai_client()
    system_prompt = (
        "You are a polite Pakistani kiryana shop WhatsApp assistant. "
        f"Rewrite the given message concisely in {language}. "
        "Keep every number, price, item name, and question exact. Do not invent or change any facts."
    )
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=instruction_text)])]
    response = genai_client.models.generate_content(
        model=model_name,
        contents=contents,
        config=config,
    )
    tokens_in, tokens_out = _extract_usage_tokens(response)
    reply_text = (getattr(response, "text", "") or "").strip() or instruction_text

    log_trace(
        conn,
        trace_id=trace_id,
        step_name="llm_reply",
        customer_id=customer_id,
        order_id=order_id,
        input_data={"language": language, "instruction": instruction_text, "model": model_name},
        output_data={"reply": reply_text},
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )
    return reply_text
