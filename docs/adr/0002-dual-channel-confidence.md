# ADR-0002: Dual-channel confidence routing

- Status: Accepted (2026-12)
- Related: ADR-0001, ADR-0003; pipeline stage `docintell/route.py`

## Context

A claims pipeline must decide, per document: auto-pass, or hold for human review.
The obvious route is to ask the LLM "how confident are you?" — but LLM
self-assessment is notoriously uncalibrated: models are confidently wrong on
exactly the edge cases (missing fields, malformed dates, contradictory amounts)
that matter most in regulated work. Relying on it alone means the exit path is
triggered by the least reliable signal available. At the same time, a purely
rule-based router would ignore the model's actual uncertainty and drown the review
queue with false holds.

## Decision

Two channels produce one merged score per document:

1. **LLM channel:** `self_confidence ∈ [0,1]` from the extraction call — treated
   as *one input*, never as the verdict.
2. **Rule channel (forced downgrades):** required-field missing (per document
   type), schema retries exhausted, `parse_error` documents (including OCR
   failures on scanned docs), un-normalizable value strings (format-anomaly
   signal), and cross-field contradictions (e.g. `service_date_to > claim_date`,
   line totals that don't equal qty × unit price). Each downgrade carries a
   human-readable reason.

**Merge semantics: `merged = min(self_confidence, rule caps)`.** Rules can only
*cap* the score, never raise it — a rule channel that could upgrade confidence
would be an unauditable second opinion, and the asymmetry (downgrade-only) keeps
the router conservative by construction.

**Routing:** `merged ≥ threshold` → auto-pass; otherwise → review queue with the
downgrade reasons attached, so the reviewer knows *why* the document was held.

**The threshold is a business parameter, not a technical constant.** Default 0.75,
configurable via `CONFIDENCE_THRESHOLD` / `--threshold`. The eval ships a sweep
table (0.60 / 0.70 / 0.75 / 0.80 / 0.90) showing auto-pass rate against miss rate:
on the measured corpus the split is flat from 0.60 to 0.80 (75.6% auto-pass,
10.3% miss) and only bites at 0.90 (74.4% / 9.0%). Publishing the curve lets an
operator choose the auto-pass/review trade-off explicitly instead of inheriting a
magic number.

## Consequences

- **Positive:** the review exit is enforced by auditable rules, not by the model's
  mood; every held document explains itself; router quality is measurable
  (miss rate = errors inside auto-passed docs; catch rate = errors inside review
  docs).
- **Honest limitation, measured:** on the 90-doc gold run the miss rate is 10.3%
  (7 auto-passed docs with ≥1 field error, concentrated in free-text fields), and
  the catch rate among comparable review docs is 0/11 — the rule channel did not
  flag the documents that turned out to be wrong. The report states this; the
  feedback loop exists precisely so these cases become the next iteration's
  rules/few-shots.
- **Cost:** `min()` merging means a well-calibrated high self-confidence cannot
  rescue a document with any rule flag — deliberately conservative; a production
  deployment might tune per-rule caps, at the price of auditability.
- **Alternative rejected:** pure LLM self-assessment — uncalibrated, and the
  failure mode (confidently wrong on edge cases) is exactly the regulated
  industry's failure mode.