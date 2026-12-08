"""Environment-driven settings for docintell (DESIGN.md §4.10).

All configuration is read from environment variables (BYO OpenAI-compatible LLM
endpoint + optional self-deployed VLM OCR endpoint). Plain stdlib ``os.environ``
access — no pydantic-settings dependency, keeping the config surface minimal.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Immutable settings snapshot loaded from the environment."""

    llm_base_url: str
    llm_model: str
    llm_api_key: str
    db_path: str
    confidence_threshold: float
    ocr_base_url: str
    ocr_model: str
    ocr_api_key: str
    pii_llm_enabled: bool = False  # PII_LLM=1 enables the LLM redaction channel

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``env`` (defaults to ``os.environ``).

        Raises:
            ValueError: if ``CONFIDENCE_THRESHOLD`` is not a float in [0, 1].
        """
        source = os.environ if env is None else env

        raw_threshold = source.get("CONFIDENCE_THRESHOLD", "0.75")
        try:
            confidence_threshold = float(raw_threshold)
        except ValueError as exc:
            raise ValueError(
                f"CONFIDENCE_THRESHOLD must be a float in [0, 1], got {raw_threshold!r}"
            ) from exc
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(
                f"CONFIDENCE_THRESHOLD must be in [0, 1], got {confidence_threshold}"
            )

        return cls(
            llm_base_url=source.get("LLM_BASE_URL", ""),
            llm_model=source.get("LLM_MODEL", ""),
            llm_api_key=source.get("LLM_API_KEY", ""),
            db_path=source.get("DB_PATH", "data/docintell.db"),
            confidence_threshold=confidence_threshold,
            ocr_base_url=source.get("OCR_BASE_URL", ""),
            ocr_model=source.get("OCR_MODEL", ""),
            ocr_api_key=source.get("OCR_API_KEY", ""),
            pii_llm_enabled=source.get("PII_LLM", "").strip().lower()
            in ("1", "true", "yes", "on"),
        )
