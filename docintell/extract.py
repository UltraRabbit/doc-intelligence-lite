"""Extraction / classification / summary stage (DESIGN.md §4.1, §4.2, §4.6).

Responsibility: a single LLM structured-output call (OpenAI-compatible,
temperature=0) returning ``{doc_type, fields, summary, self_confidence}`` for
the three claim document types (§4.2), validated server-side with pydantic;
schema violations are rejected and retried (≤2), then routed to review.
Implementation lands in milestone M3.
"""

from __future__ import annotations


def extract_fields(redacted_text: str) -> dict:
    """One structured-output LLM call: classify + extract + summarize. Placeholder — M3."""
    raise NotImplementedError("extraction lands in milestone M3 (DESIGN.md §4.6, §8)")
