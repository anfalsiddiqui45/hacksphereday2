import csv
import io
import shutil
import tempfile
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fpdf import FPDF
from pydantic import BaseModel

import engine

BASE_DIR = Path(__file__).parent
FRONTEND_DIR = BASE_DIR / "Practise" if (BASE_DIR / "Practise").exists() else BASE_DIR

app = FastAPI(title="HackSphere Kiryana & Wholesale Ops API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE = engine.init_state()


class TextMessagePayload(BaseModel):
    phone: str = "+92-300-5550192"
    text: str
    is_update: bool = False


class StatusUpdatePayload(BaseModel):
    order_id: str
    status: str
    decision_id: Optional[str] = None
    learn_preference: Optional[dict] = None


@app.get("/api/state")
def get_state():
    return STATE


@app.post("/api/reset")
def reset_state():
    global STATE
    if engine.STATE_PATH.exists():
        engine.STATE_PATH.unlink()
    STATE = engine.init_state()
    return {"status": "reset", "state": STATE}


@app.post("/api/message")
def handle_text_message(payload: TextMessagePayload):
    result = engine.process_incoming_message(
        STATE,
        phone=payload.phone,
        raw_text=payload.text,
        is_update=payload.is_update,
    )
    return {"result": result, "state": STATE}


@app.post("/api/voice")
async def handle_voice_note(
    file: UploadFile = File(...),
    phone: str = Form("+92-300-5550192"),
    is_update: bool = Form(False),
):
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        transcript = engine.transcribe_audio(STATE, tmp_path, is_update=is_update)
        result = engine.process_incoming_message(
            STATE, phone=phone, raw_text=transcript, is_update=is_update
        )
        return {"transcript": transcript, "result": result, "state": STATE}
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/api/image")
async def handle_image_note(
    file: UploadFile = File(...),
    phone: str = Form("+92-300-5550192"),
    is_update: bool = Form(False),
):
    suffix = Path(file.filename or "list.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        ocr_text = engine.extract_from_image(STATE, tmp_path, is_update=is_update)
        result = engine.process_incoming_message(
            STATE, phone=phone, raw_text=ocr_text, is_update=is_update
        )
        return {"ocr_text": ocr_text, "result": result, "state": STATE}
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/api/order/status")
def update_order_status(payload: StatusUpdatePayload):
    for order in STATE["orders"]:
        if order["order_id"] == payload.order_id:
            if order["status"] != "packed" and payload.status == "packed":
                for line in order["lines"]:
                    for prod in STATE["catalog"]:
                        if prod["sku"] == line["sku"]:
                            deduct = line["qty"] / 12.0 if (prod["unit"] == "dozen" and line["unit"] == "piece") else line["qty"]
                            prod["stock"] = max(0.0, round(float(prod["stock"]) - float(deduct), 3))
            order["status"] = payload.status

    if payload.decision_id:
        STATE["decisions_queue"] = [
            d for d in STATE["decisions_queue"] if d.get("id") != payload.decision_id
        ]

    if payload.learn_preference:
        phone = payload.learn_preference.get("phone")
        alias = payload.learn_preference.get("alias")
        sku = payload.learn_preference.get("sku")
        if phone and alias and sku and phone in STATE["customers"]:
            STATE["customers"][phone].setdefault("preferred_items", {})[alias.lower()] = sku

    engine.save_json(engine.STATE_PATH, STATE)
    return {"status": "ok", "state": STATE}


@app.get("/api/export/pdf/{order_id}")
def export_pdf(order_id: str):
    order = next((o for o in STATE["orders"] if o["order_id"] == order_id), None)
    if not order:
        order = STATE["orders"][-1] if STATE["orders"] else {
            "order_id": "ORD-0",
            "customer_name": "Sample Customer",
            "phone": "+92-300-5550192",
            "version": 1,
            "status": "new",
            "lines": [],
            "total": 0,
        }

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, f"Kiryana & Wholesale Invoice - {order['order_id']} (v{order.get('version', 1)})", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Customer: {order.get('customer_name')} | Phone: {order.get('phone')} | Status: {order.get('status')}", ln=True)
    pdf.ln(4)

    for line in order.get("lines", []):
        tag = " [UPDATED]" if line.get("changed") else ""
        pdf.cell(
            0,
            8,
            f"- {line['name']} ({line['sku']}): {line['qty']} {line['unit']} @ Rs {line['unit_price']} = Rs {line['line_total']}{tag}",
            ln=True,
        )

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, f"Grand Total: Rs {order.get('total', 0)}", ln=True)

    out_path = BASE_DIR / f"invoice_{order['order_id']}.pdf"
    pdf.output(str(out_path))
    return FileResponse(str(out_path), media_type="application/pdf", filename=out_path.name)


@app.get("/api/export/ledger")
def export_ledger():
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Order ID", "Customer", "Phone", "Amount (Rs)", "Status", "Timestamp"])
    for row in STATE.get("ledger", []):
        writer.writerow([
            row.get("order_id"),
            row.get("customer"),
            row.get("phone"),
            row.get("amount"),
            row.get("status"),
            row.get("timestamp"),
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=daily_sales_credit_ledger.csv"},
    )


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
