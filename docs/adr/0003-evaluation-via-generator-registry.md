# ADR-0003: Evaluation via the generator registry as ground truth

- Status: Accepted (2026-12)
- Related: ADR-0001, ADR-0002; stages `datagen/`, `eval/`

## Context

Measuring this pipeline honestly requires ground truth for three things: expected
field values per document, injected PII spans (for redaction recall and the
zero-leak assertion), and document types (for classification accuracy). The usual
routes are manual annotation (slow, expensive, and the annotation itself becomes
an error source) or LLM-as-judge (non-deterministic, and circular when the judge
and the pipeline share a model family). Neither fits a reproducible portfolio
system, and neither can express "this exact value must not appear in that request
payload".

## Decision

**The datagen registers its own output as ground truth.** Every synthetic document
is created from known field values and injected PII spans, and each injection is
recorded at generation time: `(doc_id, field/span, pii_type, value, position)` →
`pii_registry`, plus the field truths → a 90-doc gold set (30 per type) with a
manifest. Consequences for the eval design:

- **Auto-labeled, zero annotation cost.** Ground truth exists before any document
  is processed; re-running the fixed seed reproduces it byte-for-byte.
- **Field- and span-level granularity.** Extraction is scored per field per type
  (precision/recall/F1 after the shared `docintell.normalize` — dates → ISO,
  amounts → plain floats, codes uppercased); PII is scored per registered span
  (recall by span type: NAME/DOB/ID_NO/MRN/PHONE/EMAIL/ADDRESS).
- **The zero-leak assertion becomes possible.** Because the registry knows every
  injected value and where it went, the eval can assert against logged LLM request
  payloads that no unredacted value survived — a pass/fail *check* (measured:
  0 leaks / 79 docs, PASS), not an estimate.
- **Token-aware comparison.** Gold PII fields are mapped through the registry into
  the redaction view the extractor actually saw — typed tokens are the *correct*
  value for registered PII fields — so extraction of `[NAME]`-style placeholders
  scores as correct, matching what the pipeline was designed to produce.
- **Deterministic scoring, no LLM judge.** Field comparison is exact-after-
  normalization; summaries are narrative and deliberately not scored quantitatively
  (shown in the review queue instead).

## Consequences

- **Positive:** the whole eval is reproducible from the repo (fixed seed → same
  gold → same reports), costs nothing to relabel, and supports the strongest claim
  in the project (assertion-verified zero leaks).
- **Disclosed limitation — synthetic ground truth is exact by construction.** Real
  claims data is messy in ways the generator does not fully model; a 100% redaction
  recall figure is partly constructive (the registry-guided guard, ADR-0001), and
  field F1 numbers describe *this* generator's distribution on *this* endpoint.
  The eval report states both limits verbatim rather than letting the numbers imply
  more.
- **Cost:** the registry doubles as both ground truth and (in the M5 run) part of
  the redaction mechanism — a circularity that is disclosed and mitigated by
  reporting rule/LLM channel hit counts separately from the registry-guided pass.
- **Alternative rejected:** manual annotation — expensive, non-reproducible across
  re-seeding, and introduces annotator error into the very metrics meant to prove
  discipline. LLM-as-judge — non-deterministic and circular; rejected for a system
  whose selling point is measurable accuracy.