"""PII redaction stage (DESIGN.md §4.1 redaction box, §4.5).

Responsibility: dual-channel detection (rule channel: regex + dictionaries;
LLM channel: free-text fields) merged as a union, replaced with typed tokens
(``[NAME]`` / ``[DOB]`` / ``[ID-NO]`` …) BEFORE any LLM extraction call, with
full request-payload logging for the zero-leak assertion. Implementation
lands in milestone M2.
"""

from __future__ import annotations


def redact_pii(text: str) -> str:
    """Redact PII from text via the dual-channel union. Placeholder — M2."""
    raise NotImplementedError("PII redaction lands in milestone M2 (DESIGN.md §4.5, §8)")
