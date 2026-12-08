"""Parsing layer (DESIGN.md §4.1 parse box, §4.4).

Responsibility: PDF → text. Text-layer PDFs go through pymupdf extraction;
scanned subsets go through a VLM OCR model over an OpenAI-compatible
``/chat/completions`` endpoint (self-deployed, e.g. Unlimited-OCR-2).
When the OCR endpoint is unconfigured or fails, the document degrades
gracefully to ``parse_error`` → review queue instead of crashing.
Implementation lands in milestone M2.
"""

from __future__ import annotations


def parse_document(doc_id: str) -> str:
    """Extract text from a document (pymupdf, or VLM OCR for scans). Placeholder — M2."""
    raise NotImplementedError("parse lands in milestone M2 (DESIGN.md §4.4, §8)")
