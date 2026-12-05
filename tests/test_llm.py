"""Tests for llm.py extraction (text, voice, photo), Gemini API rules, term_cache, and validation."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

from google.genai import types

from backend.config import ShopConfig
from backend.llm import (
    extract_message,
    lookup_term_cache,
    overwrite_term_cache_from_correction,
    resolve_media_mime_type,
    save_term_cache,
    validate_extraction,
)
from backend.models import EditAction, ExtractedLine, ExtractionResult, IntentEnum, UnitEnum
from backend.sender import MockRegistry, validate_and_resolve_sender
from backend.traces import get_traces, new_trace_id


class _FakeModels:
    def __init__(self, responses: list[tuple[ExtractionResult, int, int]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents: list, config: types.GenerateContentConfig):
        self.calls.append({"model": model, "contents": contents, "config": config})
        parsed, tok_in, tok_out = self._responses.pop(0)
        usage = SimpleNamespace(prompt_token_count=tok_in, candidates_token_count=tok_out)
        return SimpleNamespace(parsed=parsed, text=parsed.model_dump_json(), usage_metadata=usage)


class FakeGenAIClient:
    def __init__(self, responses: list[tuple[ExtractionResult, int, int]]) -> None:
        self.models = _FakeModels(responses)


def _assert_gemini_rules(call: dict) -> None:
    cfg: types.GenerateContentConfig = call["config"]
    assert cfg.temperature is None
    assert cfg.top_p is None
    assert cfg.top_k is None
    assert cfg.candidate_count is None
    assert cfg.frequency_penalty is None
    assert cfg.presence_penalty is None
    assert cfg.thinking_config is not None
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is ExtractionResult

    contents = call["contents"]
    assert len(contents) >= 1
    assert contents[-1].role == "user"
    for turn in contents:
        assert turn.role == "user"
        assert len(turn.parts) > 0


def test_text_extraction_logs_real_tokens_and_enforces_api_rules(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db
    fake_out = ExtractionResult(
        intent=IntentEnum.ORDER,
        language="roman_urdu",
        transcript="wohi doodh jo pichli baar liya tha",
        references_history=True,
        lines=[
            ExtractedLine(
                item="doodh",
                quantity_raw="",
                quantity_value=1.0,
                unit_raw="",
                unit=UnitEnum.UNKNOWN,
                confidence=0.85,
            )
        ],
    )
    client = FakeGenAIClient([(fake_out, 142, 38)])
    tid = new_trace_id()

    res = extract_message(
        conn,
        trace_id=tid,
        msg_type="text",
        text="wohi doodh jo pichli baar liya tha",
        customer_id="C1",
        client=client,
    )

    assert len(client.models.calls) == 1
    _assert_gemini_rules(client.models.calls[0])
    assert res.extraction.references_history is True
    assert res.tokens_in == 142
    assert res.tokens_out == 38
    assert res.needs_clarification is False

    traces = get_traces(conn, trace_id=tid)
    extract_trace = [t for t in traces if t["step_name"] == "llm_extract"][0]
    assert extract_trace["tokens_in"] == 142
    assert extract_trace["tokens_out"] == 38
    assert extract_trace["output"]["transcript"] == "wohi doodh jo pichli baar liya tha"


def test_audio_and_photo_direct_multimodal_extraction_and_trace(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db
    audio_out = ExtractionResult(
        intent=IntentEnum.ORDER,
        language="roman_urdu",
        transcript="dedh darjan anday aur 1 paao cheeni bhej dein",
        references_history=False,
        lines=[
            ExtractedLine(
                item="anday",
                quantity_raw="dedh",
                quantity_value=1.5,
                unit_raw="darjan",
                unit=UnitEnum.DOZEN,
                confidence=0.92,
            ),
            ExtractedLine(
                item="cheeni",
                quantity_raw="1",
                quantity_value=1.0,
                unit_raw="paao",
                unit=UnitEnum.PAAO,
                confidence=0.95,
            ),
        ],
    )
    photo_out = ExtractionResult(
        intent=IntentEnum.ORDER,
        language="urdu",
        transcript="چینی ۲ کلو\nانڈے ۲ درجن",
        references_history=False,
        lines=[
            ExtractedLine(
                item="چینی",
                quantity_raw="۲",
                quantity_value=2.0,
                unit_raw="کلو",
                unit=UnitEnum.KG,
                confidence=0.9,
            )
        ],
    )
    client = FakeGenAIClient([(audio_out, 310, 64), (photo_out, 420, 51)])

    tid_audio = new_trace_id()
    res_audio = extract_message(
        conn,
        trace_id=tid_audio,
        msg_type="audio",
        media_bytes=b"OggS-dummy-audio",
        mime_type="audio/ogg",
        customer_id="C1",
        client=client,
    )
    assert res_audio.needs_clarification is False
    assert res_audio.extraction.transcript == "dedh darjan anday aur 1 paao cheeni bhej dein"
    audio_parts = client.models.calls[0]["contents"][0].parts
    assert audio_parts[0].inline_data.mime_type == "audio/ogg"

    tid_photo = new_trace_id()
    res_photo = extract_message(
        conn,
        trace_id=tid_photo,
        msg_type="image",
        media_bytes=b"\xff\xd8\xff-dummy-jpeg",
        mime_type="image/jpeg",
        customer_id="C1",
        client=client,
    )
    assert res_photo.needs_clarification is False
    photo_parts = client.models.calls[1]["contents"][0].parts
    assert photo_parts[0].inline_data.mime_type == "image/jpeg"

    photo_traces = get_traces(conn, trace_id=tid_photo)
    llm_trace = [t for t in photo_traces if t["step_name"] == "llm_extract"][0]
    assert llm_trace["output"]["transcript"] == "چینی ۲ کلو\nانڈے ۲ درجن"
    assert llm_trace["tokens_in"] == 420
    assert llm_trace["tokens_out"] == 51


def test_post_llm_validation_rules() -> None:
    ext = ExtractionResult(
        intent=IntentEnum.ORDER,
        language="roman_urdu",
        transcript="...",
        lines=[
            ExtractedLine(item="atta", quantity_raw="2", quantity_value=2.0, unit_raw="kg", unit=UnitEnum.KG, confidence=0.45),
            ExtractedLine(item="oil", quantity_raw="0", quantity_value=0.0, unit_raw="l", unit=UnitEnum.L, confidence=0.9),
            ExtractedLine(item="cheeni", quantity_raw="500", quantity_value=5.0, unit_raw="kg", unit=UnitEnum.KG, confidence=0.95),
            ExtractedLine(item="anday", quantity_raw="2", quantity_value=2.0, unit_raw="", unit=UnitEnum.UNKNOWN, confidence=0.95),
        ],
    )
    issues = validate_extraction(ext)
    codes = [i.code for i in issues]
    assert codes == [
        "low_confidence",
        "invalid_quantity",
        "quantity_digit_mismatch",
        "unknown_unit",
    ]


def test_term_cache_skips_llm_and_owner_correction_overwrites(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db
    save_term_cache(
        conn,
        raw_term="cheeni",
        sku="SUGAR-01",
        item_name="White Sugar",
        unit="kg",
        confidence=0.98,
    )
    save_term_cache(
        conn,
        raw_term="anday",
        sku="EGG-01",
        item_name="Farm Eggs",
        unit="dozen",
        confidence=0.95,
    )

    client = FakeGenAIClient([])  # Must NOT be called!
    tid = new_trace_id()
    res = extract_message(
        conn,
        trace_id=tid,
        msg_type="text",
        text="2 kg cheeni aur dedh darjan anday",
        customer_id="C1",
        client=client,
    )

    assert len(client.models.calls) == 0
    assert res.from_cache is True
    assert res.tokens_in == 0
    assert res.tokens_out == 0
    assert len(res.extraction.lines) == 2
    assert res.extraction.lines[0].item == "White Sugar"
    assert res.extraction.lines[0].quantity_value == 2.0
    assert res.extraction.lines[1].item == "Farm Eggs"
    assert res.extraction.lines[1].quantity_value == 1.5
    assert res.extraction.lines[1].unit == UnitEnum.DOZEN

    # Owner correction overwrites existing cache entry
    overwrite_term_cache_from_correction(
        conn,
        raw_term="cheeni",
        corrected_sku="MILK-TRG",
        item_name="Tarang",
        unit="pack",
    )
    row = lookup_term_cache(conn, "cheeni")
    assert row is not None
    assert row["sku"] == "MILK-TRG"
    assert row["source"] == "owner_correction"


def test_invalid_sender_short_circuits_before_llm(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, config = loaded_db
    registry = MockRegistry(numbers={"+923001111111"})
    client = FakeGenAIClient([])
    tid = new_trace_id()

    sender_res = validate_and_resolve_sender(conn, "0300 0000000", registry, config, trace_id=tid)
    assert sender_res.allowed is False
    # Pipeline stops before extraction -> zero LLM calls
    assert len(client.models.calls) == 0


def test_audio_mp3_and_wav_mime_resolution_without_explicit_mime(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
    tmp_path,
) -> None:
    conn, _ = loaded_db
    assert resolve_media_mime_type("audio", "voice.mp3") == "audio/mpeg"
    assert resolve_media_mime_type("audio", "voice.wav") == "audio/wav"
    assert resolve_media_mime_type("audio", "voice.m4a") == "audio/mp4"
    assert resolve_media_mime_type("image", "note.png") == "image/png"

    mp3_file = tmp_path / "order.mp3"
    mp3_file.write_bytes(b"ID3-dummy-mp3-data")

    audio_out = ExtractionResult(
        intent=IntentEnum.ORDER,
        language="roman_urdu",
        transcript="2 kg cheeni",
        lines=[
            ExtractedLine(
                item="cheeni",
                quantity_raw="2",
                quantity_value=2.0,
                unit_raw="kg",
                unit=UnitEnum.KG,
                confidence=0.95,
            )
        ],
    )
    client = FakeGenAIClient([(audio_out, 210, 40)])
    tid = new_trace_id()
    res = extract_message(
        conn,
        trace_id=tid,
        msg_type="audio",
        media_path=mp3_file,
        mime_type=None,
        customer_id="C1",
        client=client,
    )
    assert res.extraction.transcript == "2 kg cheeni"
    sent_part = client.models.calls[0]["contents"][0].parts[0]
    assert sent_part.inline_data.mime_type == "audio/mpeg"


def test_edit_actions_extraction_schema(
    loaded_db: tuple[sqlite3.Connection, ShopConfig],
) -> None:
    conn, _ = loaded_db
    edit_out = ExtractionResult(
        intent=IntentEnum.EDIT,
        language="roman_urdu",
        transcript="cheeni hata dein aur atta 10 kg kar dein",
        edit_actions=[
            EditAction(action="remove", item="cheeni"),
            EditAction(
                action="set_qty",
                item="atta",
                quantity_raw="10",
                quantity_value=10.0,
                unit_raw="kg",
                unit=UnitEnum.KG,
            ),
        ],
    )
    client = FakeGenAIClient([(edit_out, 130, 45)])
    tid = new_trace_id()
    res = extract_message(
        conn,
        trace_id=tid,
        msg_type="text",
        text="cheeni hata dein aur atta 10 kg kar dein",
        customer_id="C1",
        client=client,
    )
    assert res.extraction.intent == IntentEnum.EDIT
    assert len(res.extraction.edit_actions) == 2
    assert res.extraction.edit_actions[0].action == "remove"
    assert res.extraction.edit_actions[1].quantity_value == 10.0
    assert res.needs_clarification is False
