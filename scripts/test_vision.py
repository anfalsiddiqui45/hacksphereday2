"""CLI helper to test Gemini extraction on any image or audio file."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.db import get_connection, init_db
from backend.llm import extract_message, resolve_media_mime_type
from backend.loaders import load_all_data
from backend.sender import MockRegistry, validate_and_resolve_sender
from backend.traces import get_traces, new_trace_id

AUDIO_EXTENSIONS = {".mp3", ".ogg", ".oga", ".opus", ".wav", ".m4a", ".aac", ".flac", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def _detect_msg_type(media_path: Path, explicit_type: str) -> str:
    if explicit_type in {"audio", "image"}:
        return explicit_type
    ext = media_path.suffix.lower()
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    raise SystemExit(
        f"Unsupported media extension '{ext}'. Pass --type audio or --type image explicitly."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test ShopBot Gemini multimodal extraction on an image or audio file."
    )
    parser.add_argument(
        "media_path",
        type=Path,
        help="Path to the image (.jpg, .png, .webp) or audio (.mp3, .ogg, .wav, .m4a) file",
    )
    parser.add_argument(
        "--type",
        dest="msg_type",
        choices=["auto", "image", "audio"],
        default="auto",
        help="Media type (default: auto-detect from extension)",
    )
    parser.add_argument(
        "--sender",
        default="+923001234567",
        help="WhatsApp sender phone number (default: +923001234567)",
    )
    args = parser.parse_args()

    media_path: Path = args.media_path.expanduser().resolve()
    if not media_path.exists():
        raise SystemExit(f"Media file not found: {media_path}")

    msg_type = _detect_msg_type(media_path, args.msg_type)
    mime_type = resolve_media_mime_type(msg_type, media_path=media_path)

    with tempfile.TemporaryDirectory() as td:
        conn = get_connection(Path(td) / "media_cli.db")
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
                msg_type=msg_type,
                media_path=media_path,
                mime_type=mime_type,
                customer_id=sender_res.customer.customer_id if sender_res.customer else None,
            )

            print(f"\n=== MEDIA ===\ntype={msg_type}, mime_type={mime_type}")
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
