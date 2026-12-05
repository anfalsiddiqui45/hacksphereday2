import json
import os
import re
import time
from datetime import datetime
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Dict, List, Optional
from groq import Groq

BASE_DIR = Path(__file__).parent
CATALOG_PATH = BASE_DIR / "catalog.json"
CUSTOMERS_PATH = BASE_DIR / "customers.json"
STATE_PATH = BASE_DIR / "runtime_state.json"

PRIMARY_MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "qwen/qwen3.8-27b"
WHISPER_MODEL = "whisper-large-v3-turbo"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

UNIT_ALIASES = {
    "dedh": 1.5,
    "derh": 1.5,
    "paao": 0.25,
    "pao": 0.25,
    "pav": 0.25,
    "darjan": 12.0,
    "dozen": 12.0,
    "half dozen": 6.0,
    "aadha darjan": 6.0,
}

COMPLAINT_KEYWORDS = [
    "kharab", "badbu", "purana", "expired", "damaged", "complaint",
    "shikayat", "galat bill", "ghalat", "refund", "wapis", "film", "news"
]


def _get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY environment variable is not set.")
    return Groq(api_key=api_key)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def init_state() -> Dict[str, Any]:
    catalog = load_json(CATALOG_PATH, [])
    customers = load_json(CUSTOMERS_PATH, {})
    existing = load_json(STATE_PATH, None)
    if existing:
        return existing

    state = {
        "catalog": catalog,
        "customers": customers,
        "orders": [],
        "ledger": [],
        "decisions_queue": [],
        "flagged_messages": [],
        "trace_calls": [],
        "recent_fingerprints": [],
        "full_run_tokens": 0,
        "latest_update_tokens": 0,
        "order_counter": 100,
    }
    save_json(STATE_PATH, state)
    return state


def _record_trace(
    state: Dict[str, Any],
    model: str,
    area: str,
    input_preview: str,
    output_preview: str,
    usage: Any,
    is_update: bool = False,
) -> None:
    in_tok = getattr(usage, "prompt_tokens", 0) or 0
    out_tok = getattr(usage, "completion_tokens", 0) or 0
    tot_tok = getattr(usage, "total_tokens", 0) or (in_tok + out_tok)

    entry = {
        "callNumber": len(state["trace_calls"]) + 1,
        "model": model,
        "area": area,
        "inputTokens": in_tok,
        "outputTokens": out_tok,
        "totalTokens": tot_tok,
        "inputPreview": input_preview[:140],
        "outputPreview": output_preview[:160],
    }
    state["trace_calls"].append(entry)
    state["full_run_tokens"] += tot_tok
    if is_update:
        state["latest_update_tokens"] += tot_tok


def call_text_llm(state: Dict[str, Any], area: str, prompt: str, is_update: bool = False) -> Dict[str, Any]:
    client = _get_groq_client()
    last_err = None
    for model_name in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract order intent from Urdu/Roman Urdu/English text strictly as JSON. "
                            "Keys: intent ('new_order'|'edit_order'|'complaint_or_other'), "
                            "same_as_last (bool), "
                            "items (list of {item, quantity, unit, brand, confidence}), "
                            "edit_action ({remove_items:[], set_quantities:[], delivery_shift:null}). "
                            "Keep output concise."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            content = resp.choices[0].message.content or "{}"
            _record_trace(state, model_name, area, prompt, content, resp.usage, is_update=is_update)
            return json.loads(content)
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"All text models failed: {last_err}")


def transcribe_audio(state: Dict[str, Any], file_path: str, is_update: bool = False) -> str:
    client = _get_groq_client()
    with open(file_path, "rb") as audio_file:
        resp = client.audio.transcriptions.create(
            file=(Path(file_path).name, audio_file.read()),
            model=WHISPER_MODEL,
            response_format="verbose_json",
        )
    text = getattr(resp, "text", "") or ""
    _record_trace(
        state,
        WHISPER_MODEL,
        "voice_stt",
        f"Audio file: {Path(file_path).name}",
        text,
        getattr(resp, "usage", None),
        is_update=is_update,
    )
    return text


def extract_from_image(state: Dict[str, Any], file_path: str, is_update: bool = False) -> str:
    import base64
    client = _get_groq_client()
    b64 = base64.b64encode(Path(file_path).read_bytes()).decode("utf-8")
    ext = Path(file_path).suffix.lower().lstrip(".") or "jpeg"
    prompt_text = "Read handwritten shopping list items and quantities. Return clear plain lines of items and quantities."
    resp = client.chat.completions.create(
        model=VISION_MODEL,
        temperature=0.1,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}},
                ],
            }
        ],
    )
    text = resp.choices[0].message.content or ""
    _record_trace(state, VISION_MODEL, "image_ocr", prompt_text, text, resp.usage, is_update=is_update)
    return text


def normalize_quantity_and_unit(raw_qty: Any, raw_unit: Optional[str], text_hint: str = "") -> tuple[float, str]:
    combined = f"{raw_unit or ''} {text_hint}".lower()
    for phrase, factor in UNIT_ALIASES.items():
        if re.search(rf"\b{re.escape(phrase)}\b", combined):
            if phrase == "paao":
                base_mult = float(raw_qty) if isinstance(raw_qty, (int, float)) else 1.0
                return round(base_mult * 0.25, 3), "kg"
            if phrase in ("darjan", "dozen"):
                base_mult = float(raw_qty) if isinstance(raw_qty, (int, float)) else 1.0
                return round(base_mult * 12.0, 2), "piece"
            if phrase in ("half dozen", "aadha darjan"):
                return 6.0, "piece"
            if phrase in ("dedh", "derh"):
                return 1.5, (raw_unit or "unit").lower()

    try:
        qty = float(raw_qty)
    except (TypeError, ValueError):
        qty = 1.0

    unit = (raw_unit or "unit").strip().lower()
    if unit in ("dozen", "darjan"):
        return round(qty * 12.0, 2), "piece"
    if unit in ("g", "gram", "grams"):
        return round(qty / 1000.0, 3), "kg"
    return qty, unit


def match_catalog_item(
    catalog: List[Dict[str, Any]],
    customer: Optional[Dict[str, Any]],
    raw_item: str,
    brand_hint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    needle = f"{brand_hint or ''} {raw_item}".strip().lower()
    matches: List[Dict[str, Any]] = []
    preferred = (customer or {}).get("preferred_items", {})

    for prod in catalog:
        aliases = [a.lower() for a in prod.get("aliases", [])] + [prod["name"].lower(), prod["sku"].lower()]
        score = 0
        if any(a in needle or needle in a for a in aliases if len(a) > 2):
            score += 10
        close = get_close_matches(needle, aliases, n=1, cutoff=0.55)
        if close:
            score += 6
        for alias_key, pref_sku in preferred.items():
            if alias_key in needle and prod["sku"] == pref_sku:
                score += 8
        if score > 0:
            matches.append({**prod, "_score": score})

    matches.sort(key=lambda x: x["_score"], reverse=True)
    return matches


def compute_line_price(prod: Dict[str, Any], qty: float, unit: str) -> Dict[str, Any]:
    if prod["unit"] == "dozen" and unit == "piece":
        piece_rate = prod.get("piece_price") or round(prod["price"] / 12.0, 2)
        subtotal = round(qty * piece_rate, 2)
        return {"unit_price": piece_rate, "line_total": subtotal, "discount_applied": False}

    effective_qty = qty
    unit_price = float(prod["price"])
    discount_applied = False

    bulk_min = prod.get("bulk_min_qty")
    bulk_price = prod.get("bulk_price")
    if bulk_min is not None and bulk_price is not None and effective_qty >= float(bulk_min):
        unit_price = float(bulk_price)
        discount_applied = True

    return {
        "unit_price": unit_price,
        "line_total": round(effective_qty * unit_price, 2),
        "discount_applied": discount_applied,
    }


def process_incoming_message(
    state: Dict[str, Any],
    phone: str,
    raw_text: str,
    is_update: bool = False,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    now_ts = now_ts or time.time()
    clean_text = raw_text.strip()
    lower_text = clean_text.lower()

    # 1. Duplicate check within 120 seconds
    fingerprint = f"{phone}::{re.sub(r'\s+', ' ', lower_text)}"
    state["recent_fingerprints"] = [
        fp for fp in state["recent_fingerprints"] if now_ts - fp["ts"] <= 120
    ]
    for fp in state["recent_fingerprints"]:
        if fp["key"] == fingerprint:
            flagged = {
                "id": f"DUP-{len(state['flagged_messages']) + 1}",
                "status": "DUPLICATE",
                "sender": phone,
                "text": clean_text,
                "reason": "Same order sent within 2 minutes (120s window).",
            }
            state["flagged_messages"].append(flagged)
            save_json(STATE_PATH, state)
            return {"status": "flagged", "flagged": flagged}

    state["recent_fingerprints"].append({"key": fingerprint, "ts": now_ts})

    # 2. Complaint / out-of-scope check
    if any(kw in lower_text for kw in COMPLAINT_KEYWORDS) and not any(
        k in lower_text for k in ["chawal", "doodh", "anday", "cheeni", "order"]
    ):
        decision = {
            "id": f"DEC-{len(state['decisions_queue']) + 1}",
            "type": "complaint_or_out_of_scope",
            "sender": phone,
            "message": clean_text,
            "question": "Route complaint/request to owner for resolution?",
        }
        state["decisions_queue"].append(decision)
        flagged = {
            "id": f"OOS-{len(state['flagged_messages']) + 1}",
            "status": "OUT_OF_SCOPE",
            "sender": phone,
            "text": clean_text,
            "reason": "Routed to owner queue (complaint or non-order request).",
        }
        state["flagged_messages"].append(flagged)
        save_json(STATE_PATH, state)
        return {"status": "needs_owner_decision", "decision": decision, "flagged": flagged}

    customer = state["customers"].get(phone)
    is_new_customer = customer is None
    cust_summary = customer or {"name": "New Customer", "type": "household", "credit_limit": 0, "credit_balance": 0}

    extracted = call_text_llm(
        state,
        area="extraction",
        prompt=f"Phone: {phone} | Customer: {json.dumps(cust_summary)} | Message: {clean_text}",
        is_update=is_update,
    )

    # 3. Post-confirmation edit handling
    if extracted.get("intent") == "edit_order" and state["orders"]:
        target_order = next((o for o in reversed(state["orders"]) if o["phone"] == phone), state["orders"][-1])
        if target_order["status"] == "packed":
            alert = {
                "id": f"DEC-{len(state['decisions_queue']) + 1}",
                "type": "packed_order_edit_blocked",
                "sender": phone,
                "order_id": target_order["order_id"],
                "message": clean_text,
                "question": f"Order {target_order['order_id']} is already PACKED. Approve manual re-pack or keep packed?",
            }
            state["decisions_queue"].append(alert)
            save_json(STATE_PATH, state)
            return {"status": "packed_edit_alert", "order": target_order, "decision": alert}

        edit_info = extracted.get("edit_action") or {}
        removed = [r.lower() for r in (edit_info.get("remove_items") or [])]
        updated_lines = []
        changed_skus = set()

        for line in target_order["lines"]:
            if any(r in line["name"].lower() or r in line["sku"].lower() for r in removed):
                changed_skus.add(line["sku"])
                continue
            new_qty = line["qty"]
            for sq in (edit_info.get("set_quantities") or []):
                item_name = (sq.get("item") or "").lower()
                if item_name and (item_name in line["name"].lower() or item_name in line["sku"].lower()):
                    new_qty, _ = normalize_quantity_and_unit(sq.get("quantity"), sq.get("unit"), clean_text)
                    changed_skus.add(line["sku"])
            prod = next((p for p in state["catalog"] if p["sku"] == line["sku"]), None)
            if prod:
                pricing = compute_line_price(prod, new_qty, line["unit"])
                updated_lines.append({**line, "qty": new_qty, **pricing, "changed": line["sku"] in changed_skus})
            else:
                updated_lines.append(line)

        target_order["version"] = target_order.get("version", 1) + 1
        target_order["lines"] = updated_lines
        target_order["total"] = round(sum(l["line_total"] for l in updated_lines), 2)
        target_order["whatsapp_summary"] = (
            f"Updated Order #{target_order['order_id']} (v{target_order['version']}): "
            + ", ".join(f"{l['qty']} {l['unit']} {l['name']} (Rs {l['line_total']})" for l in updated_lines)
            + f" | Total: Rs {target_order['total']}"
        )
        save_json(STATE_PATH, state)
        return {"status": "order_updated_v2", "order": target_order}

    # 4. Build candidate items (including "same as last time")
    raw_items = list(extracted.get("items") or [])
    if extracted.get("same_as_last") and customer and customer.get("last_order"):
        for hist in customer["last_order"].get("items", []):
            raw_items.append({
                "item": hist["name"],
                "quantity": hist["qty"],
                "unit": hist["unit"],
                "brand": hist["name"],
                "confidence": 0.99,
            })

    lines = []
    for entry in raw_items:
        qty, unit = normalize_quantity_and_unit(entry.get("quantity"), entry.get("unit"), clean_text)
        item_label = entry.get("item") or ""

        # Quantity sanity guardrail for household customers
        if cust_summary.get("type") == "household" and unit == "kg" and qty >= 100:
            flagged = {
                "id": f"QTY-{len(state['flagged_messages']) + 1}",
                "status": "QUANTITY_SANITY",
                "sender": phone,
                "text": clean_text,
                "reason": f"Unrealistic household quantity ({qty} kg {item_label}). Ask: did you mean {min(qty / 100, 5)} kg?",
            }
            state["flagged_messages"].append(flagged)
            save_json(STATE_PATH, state)
            return {
                "status": "needs_clarification",
                "question": f"That is {qty:g} kg {item_label}—did you mean {5:g} kg?",
                "flagged": flagged,
            }

        candidates = match_catalog_item(state["catalog"], customer, item_label, entry.get("brand"))
        if not candidates:
            return {
                "status": "needs_clarification",
                "question": f"Which item did you mean for '{item_label}'?",
            }

        chosen = candidates[0]
        # If multiple variants with different prices and no clear brand/history preference
        if len(candidates) > 1 and candidates[0]["_score"] == candidates[1]["_score"] and candidates[0]["price"] != candidates[1]["price"]:
            return {
                "status": "needs_clarification",
                "question": (
                    f"For {item_label}, {candidates[0]['name']} is Rs {candidates[0]['price']} vs "
                    f"{candidates[1]['name']} Rs {candidates[1]['price']}—which one do you prefer?"
                ),
            }

        substitute_note = None
        if chosen["stock"] <= 0:
            alt = next(
                (p for p in state["catalog"] if p["sku"] != chosen["sku"] and p["unit"] == chosen["unit"] and p["stock"] > 0),
                None,
            )
            if alt:
                diff = round(chosen["price"] - alt["price"], 2)
                direction = "cheaper" if diff > 0 else "more expensive"
                substitute_note = (
                    f"{chosen['name']} is out of stock. {alt['name']} is Rs {abs(diff):g} {direction}—OK?"
                )
                chosen = alt

        pricing = compute_line_price(chosen, qty, unit)
        lines.append({
            "sku": chosen["sku"],
            "name": chosen["name"],
            "qty": qty,
            "unit": unit,
            "confidence": entry.get("confidence", 0.9),
            "substitute_note": substitute_note,
            **pricing,
        })

    total = round(sum(l["line_total"] for l in lines), 2)

    # New customer high credit check
    if is_new_customer and total >= 10000:
        decision = {
            "id": f"DEC-{len(state['decisions_queue']) + 1}",
            "type": "new_number_high_credit",
            "sender": phone,
            "amount": total,
            "question": f"New number requesting Rs {total:g} order—approve or hold?",
        }
        state["decisions_queue"].append(decision)
        save_json(STATE_PATH, state)
        return {"status": "needs_owner_decision", "decision": decision, "total": total}

    state["order_counter"] += 1
    order_id = f"ORD-{state['order_counter']}"
    sub_notes = [l["substitute_note"] for l in lines if l.get("substitute_note")]
    order_status = "needs clarification" if sub_notes else "new"

    order = {
        "order_id": order_id,
        "phone": phone,
        "customer_name": cust_summary.get("name", phone),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": order_status,
        "version": 1,
        "lines": lines,
        "total": total,
        "question": sub_notes[0] if sub_notes else None,
        "whatsapp_summary": (
            f"Order #{order_id} ({cust_summary.get('name', phone)}): "
            + ", ".join(f"{l['qty']} {l['unit']} {l['name']} = Rs {l['line_total']}" for l in lines)
            + f" | Total: Rs {total}"
        ),
    }
    state["orders"].append(order)
    state["ledger"].append({
        "order_id": order_id,
        "customer": cust_summary.get("name", phone),
        "phone": phone,
        "amount": total,
        "status": order_status,
        "timestamp": order["created_at"],
    })
    save_json(STATE_PATH, state)
    return {"status": order_status, "order": order}
