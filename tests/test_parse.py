"""M2 parse-layer tests (DESIGN.md §4.4): text extraction, OCR clients, graceful degradation.

No network: the HTTP OCR client is exercised through ``httpx.MockTransport``;
the unconfigured/failing OCR paths use ``MockOcrClient``. Real generated PDFs
from ``data/docs`` are used when present, else tiny fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pymupdf
import pytest
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from docintell.parse import (
    HttpOcrClient,
    MockOcrClient,
    OcrError,
    parse_pdf,
    rasterize_pages,
)

REAL_DOCS = Path("data/docs")


def _make_text_pdf(path: Path, lines: list[str]) -> Path:
    """Tiny one-page text-layer PDF fixture."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "", 11)
    for line in lines:
        pdf.cell(0, 8, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    path.write_bytes(bytes(pdf.output()))
    return path


def _make_scanned_pdf(path: Path, source_lines: list[str]) -> Path:
    """Image-only (simulated scan) PDF rasterized from a text PDF."""
    src = _make_text_pdf(path.with_name(path.stem + "_src.pdf"), source_lines)
    src_doc = pymupdf.open(src)
    pix = src_doc[0].get_pixmap(dpi=100, colorspace=pymupdf.csGRAY)
    png = pix.tobytes("png")
    out = pymupdf.open()
    page = out.new_page(width=src_doc[0].rect.width, height=src_doc[0].rect.height)
    page.insert_image(page.rect, stream=png)
    out.save(path)
    src_doc.close()
    out.close()
    src.unlink()
    return path


def _sample_text_pdf(tmp_path: Path) -> Path:
    """A real generated text PDF if the datagen artifacts exist, else a fixture."""
    real = sorted(REAL_DOCS.glob("CF-0000*.pdf"))
    real = [p for p in real if not p.name.endswith("_scan.pdf")]
    if real:
        return real[0]
    return _make_text_pdf(
        tmp_path / "fixture.pdf",
        ["CLAIM FORM", "Patient Name:", "Alice Smith", "Date of Birth:", "1990-01-01"],
    )


# --- text-layer path ------------------------------------------------------------


def test_text_pdf_extraction(tmp_path: Path) -> None:
    path = _sample_text_pdf(tmp_path)
    result = parse_pdf(path, scanned=False)
    assert result.status == "parsed"
    assert result.ok
    assert result.text.strip()
    if path.parent == tmp_path:  # fixture path: exact expectations
        assert "Alice Smith" in result.text
        assert "1990-01-01" in result.text


def test_missing_file_degrades(tmp_path: Path) -> None:
    result = parse_pdf(tmp_path / "nope.pdf")
    assert result.status == "parse_error"
    assert "file not found" in result.reason


def test_no_text_layer_degrades(tmp_path: Path) -> None:
    pdf = FPDF()
    pdf.add_page()
    path = tmp_path / "empty.pdf"
    path.write_bytes(bytes(pdf.output()))
    result = parse_pdf(path, scanned=False)
    assert result.status == "parse_error"
    assert "text layer" in result.reason


# --- scanned / OCR path ----------------------------------------------------------


def test_scanned_ocr_unconfigured_degrades(tmp_path: Path) -> None:
    path = _make_scanned_pdf(tmp_path / "scan.pdf", ["Patient Name:", "Alice Smith"])
    result = parse_pdf(path, scanned=True, ocr_client=None)
    assert result.status == "parse_error"
    assert "OCR endpoint not configured" in result.reason


def test_scanned_mock_ocr_parsed(tmp_path: Path) -> None:
    path = _make_scanned_pdf(tmp_path / "scan.pdf", ["Patient Name:", "Alice Smith"])
    mock = MockOcrClient(text="Patient Name: Alice Smith")
    result = parse_pdf(path, scanned=True, ocr_client=mock)
    assert result.status == "parsed"
    assert result.text == "Patient Name: Alice Smith"
    assert mock.calls == [str(path)]


def test_scanned_ocr_failure_degrades(tmp_path: Path) -> None:
    path = _make_scanned_pdf(tmp_path / "scan.pdf", ["x"])
    mock = MockOcrClient(error=OcrError("endpoint exploded"))
    result = parse_pdf(path, scanned=True, ocr_client=mock)
    assert result.status == "parse_error"
    assert "OCR request failed" in result.reason
    assert "endpoint exploded" in result.reason


def test_http_ocr_client_request_shape(tmp_path: Path) -> None:
    """HttpOcrClient posts an OpenAI-compatible chat/completions with image_url."""
    path = _make_scanned_pdf(tmp_path / "scan.pdf", ["Patient Name:", "Alice Smith"])
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "OCR TEXT"}}]}
        )

    client = HttpOcrClient(
        base_url="http://ocr.test/v1/",
        model="baidu/Unlimited-OCR-2",
        api_key="k",
        transport=httpx.MockTransport(handler),
    )
    assert client.ocr_pdf(path) == "OCR TEXT"

    req = captured[0]
    assert req.url.path == "/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer k"
    body = json.loads(req.content)
    assert body["model"] == "baidu/Unlimited-OCR-2"
    assert body["temperature"] == 0
    content = body["messages"][0]["content"]
    assert content[0]["type"] == "text"
    image_parts = [c for c in content if c.get("type") == "image_url"]
    assert image_parts, "expected rasterized page as image_url content"
    assert image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_http_ocr_client_bad_response_raises(tmp_path: Path) -> None:
    path = _make_scanned_pdf(tmp_path / "scan.pdf", ["x"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    client = HttpOcrClient(
        base_url="http://ocr.test/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(OcrError):
        client.ocr_pdf(path)


def test_http_ocr_client_http_error_degrades_in_parse(tmp_path: Path) -> None:
    path = _make_scanned_pdf(tmp_path / "scan.pdf", ["x"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    client = HttpOcrClient(
        base_url="http://ocr.test/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    result = parse_pdf(path, scanned=True, ocr_client=client)
    assert result.status == "parse_error"
    assert "OCR request failed" in result.reason


def test_rasterize_pages_png(tmp_path: Path) -> None:
    path = _make_text_pdf(tmp_path / "t.pdf", ["hello"])
    images = rasterize_pages(path)
    assert len(images) == 1
    assert images[0].startswith(b"\x89PNG")
