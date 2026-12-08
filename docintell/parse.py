"""Parsing layer (DESIGN.md §4.1 parse box, §4.4).

Responsibility: PDF → text.

- **Text-layer PDFs** → pymupdf text extraction (deterministic, zero external
  dependencies — the primary path, §4.4).
- **Scanned / image-only PDFs** → VLM OCR over an OpenAI-compatible
  ``/chat/completions`` endpoint (self-deployed, e.g. Unlimited-OCR-2; config
  ``OCR_BASE_URL`` / ``OCR_MODEL`` / ``OCR_API_KEY``). Pages are rasterized
  with pymupdf at ~150 dpi and sent as base64 ``image_url`` content.
- **Graceful degradation (§4.4):** when the OCR endpoint is unconfigured, or
  the OCR request fails (timeout / HTTP error / unusable response), the
  document degrades to ``parse_error`` with a human-readable reason instead of
  crashing — the review queue (M4) surfaces the reason. Tests use
  ``MockOcrClient``; no endpoint needed.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
import pymupdf

from docintell.config import Settings

# Rasterization resolution for the OCR path (scan-like, §4.4; matches datagen).
OCR_DPI = 150

OCR_PROMPT = (
    "You are a document OCR engine. Transcribe ALL text from the provided page "
    "image(s) of this claim document, preserving the field labels and reading "
    "order. Output only the transcribed text."
)


class OcrError(Exception):
    """Raised when the OCR endpoint returns an unusable response."""


@dataclass(frozen=True)
class ParseResult:
    """Outcome of parsing one document.

    ``status`` is ``"parsed"`` (``text`` holds the extracted/OCR'd text) or
    ``"parse_error"`` (``reason`` explains why — e.g. "OCR endpoint not
    configured"; the document goes to the review queue, it is not a crash).
    """

    status: str  # "parsed" | "parse_error"
    text: str = ""
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "parsed"


class OcrClient(Protocol):
    """OCR backend for scanned documents (DESIGN.md §4.4)."""

    def ocr_pdf(self, path: str | Path) -> str:
        """Return the transcribed text of a (scanned) PDF. Raises on failure."""
        ...


# --- pymupdf helpers ----------------------------------------------------------


def extract_text(path: str | Path) -> str:
    """Extract the text layer of a PDF with pymupdf (all pages, newline-joined)."""
    with pymupdf.open(str(path)) as doc:
        pages = [page.get_text() for page in doc]
    return "\n".join(pages)


def rasterize_pages(path: str | Path, dpi: int = OCR_DPI) -> list[bytes]:
    """Rasterize every page to PNG bytes at ``dpi`` (grayscale, scan-like)."""
    images: list[bytes] = []
    with pymupdf.open(str(path)) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            images.append(pix.tobytes("png"))
    return images


# --- OCR clients ---------------------------------------------------------------


class HttpOcrClient:
    """Real VLM OCR client: OpenAI-compatible ``/chat/completions`` with image_url.

    Rasterizes the PDF pages at ~150 dpi and sends them as base64 data URLs.
    Any transport/HTTP/parse failure raises ``OcrError``/httpx errors — the
    caller (``parse_pdf``) converts them to the graceful ``parse_error`` path.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 120.0,
        dpi: int = OCR_DPI,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.dpi = dpi
        self._transport = transport

    def ocr_pdf(self, path: str | Path) -> str:
        images = rasterize_pages(path, dpi=self.dpi)
        if not images:
            raise OcrError("PDF has no pages to rasterize")
        content: list[dict] = [{"type": "text", "text": OCR_PROMPT}]
        for png in images:
            data_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.base_url}/chat/completions"
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise OcrError(f"unexpected OCR response shape: {data!r:.200}") from exc
        if not isinstance(text, str) or not text.strip():
            raise OcrError("OCR response contained no text")
        return text


class MockOcrClient:
    """Test double: returns canned text (or raises a canned error), records calls."""

    def __init__(
        self,
        text: str = "Mock OCR: transcribed text of the scanned document.",
        error: Exception | None = None,
    ) -> None:
        self.text = text
        self.error = error
        self.calls: list[str] = []

    def ocr_pdf(self, path: str | Path) -> str:
        self.calls.append(str(path))
        if self.error is not None:
            raise self.error
        return self.text


def make_ocr_client(settings: Settings) -> OcrClient | None:
    """Build the OCR client from settings; ``None`` when OCR is unconfigured.

    Unconfigured (``OCR_BASE_URL`` empty) → ``None`` → ``parse_pdf`` degrades
    scanned documents to ``parse_error`` with reason "OCR endpoint not
    configured" (§4.4 graceful degradation).
    """
    if not settings.ocr_base_url:
        return None
    return HttpOcrClient(
        base_url=settings.ocr_base_url,
        model=settings.ocr_model or "ocr-model",
        api_key=settings.ocr_api_key,
    )


# --- parse entry point ----------------------------------------------------------


def parse_pdf(
    path: str | Path,
    *,
    scanned: bool = False,
    ocr_client: OcrClient | None = None,
) -> ParseResult:
    """Parse one PDF to text (DESIGN.md §4.4).

    - ``scanned=False``: pymupdf text-layer extraction. Empty extraction →
      ``parse_error`` ("no extractable text layer") — never a crash.
    - ``scanned=True``: route to ``ocr_client``. ``ocr_client is None``
      (OCR unconfigured) → ``parse_error`` with reason "OCR endpoint not
      configured". Any OCR failure (timeout / HTTP error / bad response) →
      ``parse_error`` with the failure reason.
    """
    path = Path(path)
    if not path.exists():
        return ParseResult("parse_error", reason=f"file not found: {path}")

    if not scanned:
        try:
            text = extract_text(path)
        except Exception as exc:  # unreadable/corrupt PDF → graceful degradation
            return ParseResult("parse_error", reason=f"text extraction failed: {exc}")
        if not text.strip():
            return ParseResult("parse_error", reason="no extractable text layer in PDF")
        return ParseResult("parsed", text=text)

    # Scanned subset → VLM OCR path.
    if ocr_client is None:
        return ParseResult(
            "parse_error",
            reason="OCR endpoint not configured (set OCR_BASE_URL) — "
            "scanned document degraded to review queue",
        )
    try:
        text = ocr_client.ocr_pdf(path)
    except Exception as exc:
        return ParseResult(
            "parse_error", reason=f"OCR request failed: {type(exc).__name__}: {exc}"
        )
    if not text.strip():
        return ParseResult("parse_error", reason="OCR returned empty text")
    return ParseResult("parsed", text=text)
