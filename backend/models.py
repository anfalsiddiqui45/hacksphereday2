"""Pydantic v2 domain models for ShopBot."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class UnitEnum(str, Enum):
    KG = "kg"
    G = "g"
    L = "l"
    ML = "ml"
    PCS = "pcs"
    DOZEN = "dozen"
    PACK = "pack"
    PAAO = "paao"
    UNKNOWN = "unknown"


class IntentEnum(str, Enum):
    ORDER = "order"
    EDIT = "edit"
    CONFIRM = "confirm"
    REJECT = "reject"
    COMPLAINT = "complaint"
    QUESTION = "question"
    OTHER = "other"


class OrderStatus(str, Enum):
    NEW = "new"
    NEEDS_CLARIFICATION = "needs_clarification"
    CONFIRMED = "confirmed"
    PACKED = "packed"
    DELIVERED = "delivered"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


class CatalogItem(BaseModel):
    sku: str
    name: str
    name_ur: str = ""
    brand: str = ""
    category: str = ""
    aliases: list[str] = Field(default_factory=list)
    alias_group: str = ""
    unit: str
    base_price: float
    daily_price: float | None = None
    bulk_threshold: float | None = None
    bulk_price: float | None = None
    bulk_discount_pct: float | None = None
    is_active: bool = True


class Customer(BaseModel):
    customer_id: str
    phone: str
    name: str
    name_ur: str = ""
    customer_type: str = "household"
    credit_limit: float = 0.0
    balance: float = 0.0
    is_new: bool = False
    language_pref: str = "roman_urdu"
    created_at: str = ""


class UnitConversionResult(BaseModel):
    ok: bool
    quantity: float
    from_unit: str
    to_unit: str
    conflict: bool = False
    reason: str = ""


class LinePriceResult(BaseModel):
    sku: str
    qty: float
    base_unit_price: float
    effective_unit_price: float
    bulk_applied: bool = False
    discount_amount: float = 0.0
    line_total: float


class OrderTotalsResult(BaseModel):
    lines: list[LinePriceResult]
    subtotal: float
    discount_total: float
    total: float


class CreditCheckResult(BaseModel):
    allowed: bool
    current_balance: float
    order_total: float
    projected_balance: float
    credit_limit: float
    excess: float = 0.0


class SubstitutionOption(BaseModel):
    original_sku: str
    original_name: str
    alternative_sku: str
    alternative_name: str
    alternative_unit: str
    available_qty: float
    original_price: float
    alternative_price: float
    price_diff_per_unit: float
    price_diff_total: float
    message: str


class StockCheckLine(BaseModel):
    sku: str
    name: str
    requested_qty: float
    available_qty: float
    ok: bool
    shortfall: float = 0.0
    alternatives: list[SubstitutionOption] = Field(default_factory=list)


class StockCheckResult(BaseModel):
    all_ok: bool
    lines: list[StockCheckLine]
    shortage_lines: list[StockCheckLine] = Field(default_factory=list)


class GuardCandidateLine(BaseModel):
    sku: str
    name: str = ""
    category: str = ""
    qty: float
    unit: str = ""
    unit_raw: str = ""
    catalog_unit: str = ""
    raw_text: str = ""


class GuardResult(BaseModel):
    passed: bool
    flag_name: str | None = None
    action: str | None = None  # "route_to_owner_queue" | "ask_customer"
    queue_type: str | None = None
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class SenderCheckResult(BaseModel):
    """Result of the pluggable phone + WhatsApp registry validation layer."""

    allowed: bool
    raw_sender: str
    e164: str | None = None
    valid_number: bool = False
    registered: bool = False
    is_new_customer: bool = False
    customer: Customer | None = None
    rejection_reason: str | None = None
    polite_reply: str = ""


class ExtractedLine(BaseModel):
    """Single item line extracted by Gemini (or term_cache)."""

    item: str
    quantity_raw: str = ""
    quantity_value: float = 0.0
    unit_raw: str = ""
    unit: UnitEnum = UnitEnum.UNKNOWN
    brand: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class EditAction(BaseModel):
    """Structured post-confirmation edit action extracted from a customer message."""

    action: Literal["set_qty", "remove", "change_delivery_date"]
    item: str = ""
    quantity_raw: str = ""
    quantity_value: float | None = None
    unit_raw: str = ""
    unit: UnitEnum = UnitEnum.UNKNOWN
    delivery_date: str | None = None


class ExtractionResult(BaseModel):
    """Structured output returned by Gemini for text, audio, and photo messages."""

    intent: IntentEnum
    language: str = "roman_urdu"
    transcript: str = ""
    references_history: bool = False
    delivery_date: str | None = None
    lines: list[ExtractedLine] = Field(default_factory=list)
    edit_actions: list[EditAction] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    """Deterministic post-LLM validation issue requiring clarification."""

    line_index: int
    code: str  # low_confidence | invalid_quantity | unknown_unit | quantity_digit_mismatch
    message: str
    line: ExtractedLine


class ValidatedExtraction(BaseModel):
    """Extraction paired with deterministic code validation and metadata."""

    extraction: ExtractionResult
    issues: list[ValidationIssue] = Field(default_factory=list)
    needs_clarification: bool = False
    from_cache: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""


class MatchCandidate(BaseModel):
    """Ranked catalog SKU candidate for an extracted item."""

    sku: str
    name: str
    name_ur: str = ""
    brand: str = ""
    category: str = ""
    unit: str
    effective_price: float
    stock_qty: float = 0.0
    correction_priority: int = 0  # 2=customer correction, 1=global correction, 0=none
    brand_match: int = 0
    purchase_count: int = 0
    match_score: float = 0.0
    match_source: str = ""  # owner_correction | exact_alias | rapidfuzz | llm_fallback


class MatchResult(BaseModel):
    """Result of matching a single extracted item against the catalog."""

    raw_item: str
    brand: str = ""
    status: Literal["matched", "ambiguous", "unmatched"]
    chosen: MatchCandidate | None = None
    candidates: list[MatchCandidate] = Field(default_factory=list)
    needs_clarification: bool = False
    question: str = ""
    tokens_in: int = 0
    tokens_out: int = 0


class LLMCandidatePick(BaseModel):
    """Structured output for Gemini catalog SKU disambiguation fallback."""

    candidate_skus: list[str] = Field(default_factory=list)
    reason: str = ""


class LastOrderItem(BaseModel):
    """Single item from a customer's last confirmed order."""

    sku: str
    item_name: str
    qty: float
    unit: str
    unit_price: float
    line_total: float


class LastOrderResult(BaseModel):
    """Result of SQL lookup on the customer's last confirmed order."""

    found: bool
    order_id: str | None = None
    confirmed_at: str | None = None
    items: list[LastOrderItem] = Field(default_factory=list)
    prompt_question: str = ""


class PendingLine(BaseModel):
    """In-progress order line held in conversation_state until confirmed."""

    raw_item: str
    raw_text: str = ""
    brand: str = ""
    quantity_raw: str = ""
    quantity_value: float = 0.0
    unit_raw: str = ""
    unit: str = "unknown"
    confidence: float = 1.0
    sku: str | None = None
    item_name: str = ""
    category: str = ""
    catalog_unit: str = ""
    converted_qty: float | None = None
    base_unit_price: float | None = None
    unit_price: float | None = None
    bulk_applied: bool = False
    line_total: float | None = None
    resolution_status: str = "pending"
    issue_code: str | None = None
    options: list[dict[str, Any]] = Field(default_factory=list)


class PendingQuestion(BaseModel):
    """Single active question awaiting customer reply (one at a time)."""

    question_type: Literal[
        "clarify_history",
        "clarify_sku",
        "clarify_unit",
        "clarify_qty",
        "clarify_substitution",
        "confirm_duplicate",
        "confirm_order",
    ]
    prompt: str
    line_index: int | None = None
    options: list[dict[str, Any]] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)


class PipelineResponse(BaseModel):
    """Result returned after processing one inbound customer message."""

    trace_id: str
    status: str  # rejected_sender | needs_clarification | awaiting_confirmation | confirmed | owner_queued | updated | blocked_packed | cancelled | ignored
    reply: str
    order_id: str | None = None
    order_version: int | None = None
    order_total: float | None = None
    pending_question: PendingQuestion | None = None
    owner_queue_id: int | None = None
    low_stock_alerts: list[dict[str, Any]] = Field(default_factory=list)
    diff: dict[str, Any] | None = None
    whatsapp_text: str = ""

