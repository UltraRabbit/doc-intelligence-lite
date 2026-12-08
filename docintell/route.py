"""Confidence router (DESIGN.md §4.1 router box, §4.7).

Responsibility: dual-channel confidence — LLM self-assessment combined with
rule-based forced downgrades (missing fields, format anomalies, cross-field
contradictions, OCR failures) — then threshold split (default 0.75, env
configurable): merged score ≥ threshold → auto-pass; otherwise → human review
queue with the degrade-reason list attached. Implementation lands in
milestone M4.
"""

from __future__ import annotations


def route_decision(self_confidence: float, degrade_reasons: list[str]) -> str:
    """Merge confidence channels and split auto-pass vs review. Placeholder — M4."""
    raise NotImplementedError("confidence routing lands in milestone M4 (DESIGN.md §4.7, §8)")
