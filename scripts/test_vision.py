"""CLI helper to test Gemini Vision extraction on any handwritten list image."""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.db import get_connection, init_db
from backend.llm import extract_message
from backend.loaders import load_all_data
from backend.sender import MockRegistry, validate_and_resolve_sender
from backend.traces import get_traces, new_trace_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Test ShopBot Gemini Vision extraction on an image.")
    parser.add_argument("image_path", type=Path, help="Path to the image file (.jpg, .png, .webp)")
    parser.add_argument(
        "--sender",
        default="+923001234567",
        help="WhatsApp sender phone number (default: +923001234567)",
    )
    args = parser.parse_args()

    image_path: Path = args.image_path.expanduser().resolve()
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    mime_type, _ = mimetypes.guess_type(str(image_path))
    if not mime_type or not mime_type.startswith("image/"):
        mime_type = "image/jpeg"

    with tempfile.TemporaryDirectory() as td:
        conn = get_connection(Path(td) / "vision_cli.db")
        try:
            init_db(conn)
            _, config = load_all_data(conn)
            registry = MockRegistry()
            trace_id = new_trace_id()

            sender_res = validate_and_resolve_sender(
                conn,
                raw_sender=args.sender,
                registry=registry,
                config=config,
                trace_id=trace_id,
            )
            if not sender_res.allowed:
                print("SENDER REJECTED:", sender_res.polite_reply)
                print("TRACES:", json.dumps(get_traces(conn, trace_id=trace_id), indent=2, ensure_ascii=False))
                return

            result = extract_message(
                conn,
                trace_id=trace_id,
                msg_type="image",
                media_path=image_path,
                mime_type=mime_type,
                customer_id=sender_res.customer.customer_id if sender_res.customer else None,
            )

            print("\n=== TRANSCRIPT ===")
            print(result.extraction.transcript)
            print("\n=== EXTRACTED ORDER ===")
            print(json.dumps(result.extraction.model_dump(), indent=2, ensure_ascii=False))
            print("\n=== VALIDATION ISSUES ===")
            print(json.dumps([i.model_dump() for i in result.issues], indent=2, ensure_ascii=False))
            print(f"\n=== TOKENS ===\nin={result.tokens_in}, out={result.tokens_out}, model={result.model}")
            print("\n=== TRACES ===")
            print(json.dumps(get_traces(conn, trace_id=trace_id), indent=2, ensure_ascii=False))
        finally:
            conn.close()


if __name__ == "__main__":
    main()
