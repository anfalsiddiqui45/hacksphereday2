"""Deterministic pricing, bulk discounts, credit checks, and substitution diffs."""

from __future__ import annotations

from backend.models import (
    CatalogItem,
    CreditCheckResult,
    LinePriceResult,
    OrderTotalsResult,
)


def format_amount(value: float) -> str:
    """Format currency cleanly (integer when exact whole number, else 2 decimals)."""
    rounded = round(float(value), 2)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:.2f}"


def get_effective_base_price(base_price: float, daily_price: float | None = None) -> float:
    """Use daily_price if set (> 0), otherwise catalog base_price."""
    if daily_price is not None and daily_price > 0:
        return round(float(daily_price), 2)
    return round(float(base_price), 2)


def calculate_line_price(
    sku: str,
    qty: float,
    base_price: float,
    daily_price: float | None = None,
    bulk_threshold: float | None = None,
    bulk_price: float | None = None,
    bulk_discount_pct: float | None = None,
) -> LinePriceResult:
    """Calculate deterministic line price with daily price and bulk discount rules."""
    if qty <= 0:
        raise ValueError(f"Quantity must be positive for SKU {sku}, got {qty}")

    reference_unit_price = get_effective_base_price(base_price, daily_price)
    effective_unit_price = reference_unit_price
    bulk_applied = False

    if bulk_threshold is not None and bulk_threshold > 0 and qty >= bulk_threshold:
        if bulk_price is not None and bulk_price > 0 and bulk_price < reference_unit_price:
            effective_unit_price = round(float(bulk_price), 2)
            bulk_applied = True
        elif bulk_discount_pct is not None and bulk_discount_pct > 0:
            discounted = reference_unit_price * (1.0 - float(bulk_discount_pct) / 100.0)
            effective_unit_price = round(discounted, 2)
            bulk_applied = effective_unit_price < reference_unit_price

    line_total = round(effective_unit_price * float(qty), 2)
    full_total = round(reference_unit_price * float(qty), 2)
    discount_amount = round(max(0.0, full_total - line_total), 2)

    return LinePriceResult(
        sku=sku,
        qty=float(qty),
        base_unit_price=reference_unit_price,
        effective_unit_price=effective_unit_price,
        bulk_applied=bulk_applied,
        discount_amount=discount_amount,
        line_total=line_total,
    )


def calculate_line_price_for_item(item: CatalogItem, qty: float) -> LinePriceResult:
    """Convenience wrapper using a CatalogItem model."""
    return calculate_line_price(
        sku=item.sku,
        qty=qty,
        base_price=item.base_price,
        daily_price=item.daily_price,
        bulk_threshold=item.bulk_threshold,
        bulk_price=item.bulk_price,
        bulk_discount_pct=item.bulk_discount_pct,
    )


def calculate_order_totals(lines: list[LinePriceResult]) -> OrderTotalsResult:
    """Aggregate deterministic subtotal, discount_total, and final order total."""
    subtotal = round(sum(line.base_unit_price * line.qty for line in lines), 2)
    discount_total = round(sum(line.discount_amount for line in lines), 2)
    total = round(sum(line.line_total for line in lines), 2)
    return OrderTotalsResult(
        lines=lines,
        subtotal=subtotal,
        discount_total=discount_total,
        total=total,
    )


def check_credit_limit(
    balance: float,
    order_total: float,
    credit_limit: float,
) -> CreditCheckResult:
    """Deterministic credit check: balance + order_total <= credit_limit."""
    cur_bal = round(float(balance), 2)
    ord_tot = round(float(order_total), 2)
    limit = round(float(credit_limit), 2)
    projected = round(cur_bal + ord_tot, 2)
    allowed = projected <= limit
    excess = round(max(0.0, projected - limit), 2)

    return CreditCheckResult(
        allowed=allowed,
        current_balance=cur_bal,
        order_total=ord_tot,
        projected_balance=projected,
        credit_limit=limit,
        excess=excess,
    )


def format_substitution_message(
    original_name: str,
    original_unit_price: float,
    alternative_name: str,
    alternative_unit_price: float,
    qty: float = 1.0,
    currency: str = "Rs",
) -> tuple[float, float, str]:
    """Compute exact unit/total price difference and format substitution prompt."""
    diff_per_unit = round(float(alternative_unit_price) - float(original_unit_price), 2)
    diff_total = round(diff_per_unit * float(qty), 2)

    abs_diff = abs(diff_per_unit)
    if abs_diff < 0.01:
        comparison = "the same price"
    elif diff_per_unit < 0:
        comparison = f"{currency} {format_amount(abs_diff)} cheaper"
    else:
        comparison = f"{currency} {format_amount(abs_diff)} more expensive"

    message = f"{original_name} is out of stock. {alternative_name} is {comparison}. OK?"
    return diff_per_unit, diff_total, message
