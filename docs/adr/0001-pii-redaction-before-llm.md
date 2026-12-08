# ADR-0001: PII redaction before any LLM call

- Status: Accepted (2026-12)
- Related: ADR-0002, ADR-0003; pipeline stage `docintell/pii.py`, `docintell/extract.py`

## Context

The scenario is health-insurance claims review: documents carry patient names,
dates of birth, ID numbers, MRNs, phone numbers, emails and addresses. Any LLM
endpoint the pipeline calls is an external data processor, and in a regulated
industry "filter PII out of the model's *answer*" is not a control — the data has
already left the boundary in the *request*. Two routes were considered:

1. **Post-hoc filtering:** send raw text to the LLM, redact/scrub the response.
   Simple, but unverifiable: nothing stops a value from appearing in the payload,
   and the claim "no PII reached the model" cannot be asserted, only hoped.
2. **Pre-LLM redaction (this decision):** every document is redacted before any
   model call, and the redaction claim is turned into an executable assertion.

## Decision

Redaction happens **before any LLM call**, with no code path that can bypass it:

- **Dual channel, union merge.** A rule channel (regex + a fictional-name/PII
  dictionary) always runs; an LLM channel (opt-in, `PII_LLM=1` / `--llm`) targets
  free-text fields where PII hides in prose. A value is redacted if *either*
  channel hits it.
- **Typed tokens.** Hits are replaced by `[NAME]`, `[DOB]`, `[ID-NO]`, `[MRN]`,
  `[PHONE]`, `[EMAIL]`, `[ADDRESS]` — downstream stages keep the *type* without
  the *value*, so extraction can still return a placeholder for a PII field and
  the evaluator can compare it correctly.
- **Registry-guided final pass.** After both channels, every value registered for
  the document in the PII registry is deterministically redacted if still present.
  This makes zero-leak a guarantee for *known* registered values, not a statistic.
- **Zero-leak assertion (hard acceptance line).** The pipeline logs every LLM
  request payload; evaluation asserts that no unredacted registry value survives
  in any payload (`docintell.pii.assert_no_leak`, whitespace-insensitive because
  PDF line wrapping splits values). Measured result: **0 leaks across 79 docs,
  verdict PASS**, plus an independent payload re-check.
- **Structural enforcement.** The extraction stage reads `redacted_text` only and
  raises `RedactionNotAppliedError` if asked to build a prompt from text that
  still contains registered PII — the ordering is enforced by code, not convention.

**M4.5 refinement (lesson learned):** the first redaction pass also flagged
provider and facility names. Those are *business data* — extraction targets needed
for claims processing — not patient PII. Redacting them destroys the document's
business value and inflates the over-redaction metric. The redaction scope was
corrected to patient PII only (NAME/DOB/ID_NO/MRN/PHONE/EMAIL/ADDRESS); measured
over-redaction is now **0.0% (0/147 rule hits unmatched)**. The general lesson:
the redaction boundary must be drawn against a *data-category* definition
(patient-identifying vs business-identifying), not against "any capitalized name".

## Consequences

- **Positive:** the privacy claim is auditable (payload logs + assertion), the
  extractor and evaluator share one redaction view (typed tokens are the correct
  value for registered PII fields), and over-redaction is measured, not assumed.
- **Cost:** redaction recall on synthetic data is 100% *by construction* because
  the registry-guided pass stands in for an insurer's member/claims records. This
  is disclosed in the eval report: the honest signal is the rule/LLM channel hit
  counts and unmatched-LLM-value counts, not the recall figure alone. In
  production the registry would be replaced by real member/claims lookups, and the
  recall number would lose its constructive guarantee.
- **Cost:** the LLM channel is opt-in by default so local runs need no endpoint;
  a deployment that never enables it relies on rules + registry only, which is
  weaker against PII variants the rule channel does not know. The union design and
  the disclosure make that trade visible.
- **Alternative rejected:** post-hoc filtering — unverifiable, and the payload has
  already crossed the boundary. No assertion could be written against it after the
  fact.