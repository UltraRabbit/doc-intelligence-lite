"""Tests for docintell.config (DESIGN.md §4.10 config surface). No network."""

import pytest

from docintell.config import Settings


def test_from_env_defaults() -> None:
    settings = Settings.from_env({})
    assert settings.llm_base_url == ""
    assert settings.llm_model == ""
    assert settings.llm_api_key == ""
    assert settings.db_path == "data/docintell.db"
    assert settings.confidence_threshold == 0.75
    assert settings.ocr_base_url == ""
    assert settings.ocr_model == ""
    assert settings.ocr_api_key == ""


def test_from_env_reads_all_vars() -> None:
    env = {
        "LLM_BASE_URL": "http://localhost:8000/v1",
        "LLM_MODEL": "qwen4-35b",
        "LLM_API_KEY": "sk-test",
        "DB_PATH": "/tmp/custom.db",
        "CONFIDENCE_THRESHOLD": "0.9",
        "OCR_BASE_URL": "http://10.0.0.5:9000/v1",
        "OCR_MODEL": "baidu/Unlimited-OCR-2",
        "OCR_API_KEY": "ocr-key",
    }
    settings = Settings.from_env(env)
    assert settings.llm_base_url == "http://localhost:8000/v1"
    assert settings.llm_model == "qwen4-35b"
    assert settings.llm_api_key == "sk-test"
    assert settings.db_path == "/tmp/custom.db"
    assert settings.confidence_threshold == 0.9
    assert settings.ocr_base_url == "http://10.0.0.5:9000/v1"
    assert settings.ocr_model == "baidu/Unlimited-OCR-2"
    assert settings.ocr_api_key == "ocr-key"


def test_from_env_uses_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.6")
    settings = Settings.from_env()
    assert settings.confidence_threshold == 0.6


@pytest.mark.parametrize("bad", ["1.5", "-0.1", "abc"])
def test_from_env_rejects_invalid_threshold(bad: str) -> None:
    with pytest.raises(ValueError):
        Settings.from_env({"CONFIDENCE_THRESHOLD": bad})


def test_from_env_threshold_boundaries_ok() -> None:
    assert Settings.from_env({"CONFIDENCE_THRESHOLD": "0"}).confidence_threshold == 0.0
    assert Settings.from_env({"CONFIDENCE_THRESHOLD": "1"}).confidence_threshold == 1.0
