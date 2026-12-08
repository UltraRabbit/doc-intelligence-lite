# Architecture Decision Records

This directory collects system-design ADRs for Doc Intelligence Lite. Only
design-level decisions belong here; platform/language selection and demo-distribution
decisions are recorded in the internal design document and intentionally not
published.

ADRs (finalized 2026-12; all three statuses: **Accepted** — descriptions verified
against the implemented code and the M5 evaluation run):

1. **ADR-0001 — PII redaction before any LLM call.**
   Dual-channel redaction (rule + LLM, union) with typed tokens, a registry-guided
   deterministic backstop, and an assertion-verified zero-leak check on every logged
   LLM payload. Includes the M4.5 lesson: provider/facility names are business data
   and were excluded from the redaction scope.
2. **ADR-0002 — Dual-channel confidence routing.**
   LLM self-assessment capped by rule-enforced downgrades (`min` merge, rules cap
   but never raise); the threshold is a published business parameter with a sweep
   table, not a tuned constant.
3. **ADR-0003 — Evaluation via the generator registry as ground truth.**
   The datagen auto-registers field truths and PII spans, enabling zero-annotation,
   field-/span-level scoring and the zero-leak assertion — with the synthetic-exactness
   limitation disclosed.