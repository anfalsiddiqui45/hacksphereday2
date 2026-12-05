"""Configuration management for ShopBot."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class CustomerTypeQuantityLimits(BaseModel):
    """Maximum allowed quantity per SKU for a customer type."""

    by_sku: dict[str, float] = Field(default_factory=dict)
    by_category: dict[str, float] = Field(default_factory=dict)
    default_max: float =  50.0


class ShopConfig(BaseModel):
    """Runtime guardrails and shop configuration loaded from data/config.json."""

    shop_name: str = "Bismillah Kiryana & Wholesale"
    shop_name_ur: str = "بسم اللہ کریانہ اینڈ ہول سیل"
    currency: str = "Rs"
    default_country_region: str = "PK"
    default_new_customer_credit_limit: float = 10000.0
    duplicate_window_seconds: int = 120
    new_customer_large_credit_threshold: float = 5000.0
    default_low_stock_threshold: float = 5.0
    egg_implausible_count_threshold: float = 12.0
    quantity_limits: dict[str, CustomerTypeQuantityLimits] = Field(default_factory=dict)


def get_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve the data directory from argument, env var, or project default."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("SHOPBOT_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    local_data = BASE_DIR / "data"
    if local_data.exists():
        return local_data
    root_data = Path("/data")
    if root_data.exists():
        return root_data
    return local_data


def get_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database file path."""
    if db_path is not None:
        return Path(db_path)
    return Path(os.environ.get("SHOPBOT_DB_PATH", str(BASE_DIR / "shopbot.db")))


def get_llm_model() -> str:
    """Return the Gemini model name from environment."""
    return os.environ.get("LLM_MODEL", "gemini-3.8-flash")


def load_shop_config(data_dir: str | Path | None = None) -> ShopConfig:
    """Load ShopConfig from config.json in data_dir, or defaults if absent."""
    resolved = get_data_dir(data_dir)
    config_file = resolved / "config.json"
    if not config_file.exists():
        return ShopConfig()
    raw: dict[str, Any] = json.loads(config_file.read_text(encoding="utf-8"))
    return ShopConfig.model_validate(raw)
