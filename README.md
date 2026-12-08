# Doc Intelligence Lite

Sample portfolio project — a document-intelligence pipeline for a **fictional**
health-insurance claims scenario (claim forms, medical receipts, diagnosis summaries).
All data is synthetic; no real patient information.

**Status: M2 — parse layer + dual-channel PII redaction.** Ingest → parse →
PII redaction are implemented; extraction/classification/summary → confidence
routing → review queue → feedback land in later milestones (see DESIGN.md §8,
kept private). Measured numbers land with M5.

## Quickstart (dev)

```bash
uv sync                # Python 3.12 managed by uv
cp .env.example .env   # fill in your own LLM endpoint (BYO)
uv run pytest
uv run ruff check .
```

Config is env-driven (`.env.example`); LLM access is BYO via an OpenAI-compatible
endpoint. OCR for scanned documents goes through a separate self-deployed VLM
endpoint and degrades gracefully when unset.

## Synthetic data (datagen, M1)

Generate the synthetic claims corpus (3 types × 100 docs, text-layer PDFs plus a
~10% image-only "scanned" subset), the PII injection registry (in SQLite), and
the gold evaluation set — all deterministic for a fixed seed:

```bash
uv run python -m datagen.generate            # seed=42, anchor=2026-12-01 defaults
uv run python -m datagen.verify             # acceptance checks, exits 0 on success
```

Outputs land in gitignored dirs: `data/docs/` (PDFs), `data/docintell.db`
(documents + `pii_registry` tables), `eval/gold/` (per-type gold JSON + manifest).
Re-run with `--seed/--count/--anchor-date/--out/--db/--gold-dir`; the anchor date
pins all "today"-relative dates for reproducibility.

## Parse + PII redaction (M2)

```bash
uv run python -m docintell.ingest --no-llm   # rule-channel redaction only, no endpoint needed
uv run python -m docintell.ingest --llm      # add the LLM redaction channel (union)
uv run python -m docintell.ingest --redact-only  # M4.5: re-redact stored docs (no re-parsing)
```

M4.5: provider/facility names (`provider_name`/`facility_name`) are business
data (extraction targets, DESIGN.md §4.2), **not** patient PII — they are no
longer redacted; patient PII (NAME/DOB/ID_NO/MRN/PHONE/EMAIL/ADDRESS) is.

- **Parse layer:** text-layer PDFs → pymupdf extraction; image-only "scanned"
  PDFs → VLM OCR over an OpenAI-compatible endpoint (`OCR_BASE_URL`/`OCR_MODEL`,
  pages rasterized at ~150 dpi). OCR unconfigured or failing → the doc degrades
  to `parse_error` with a reason (review queue), never a crash.
- **PII redaction (DESIGN.md §4.5):** rule channel (regex + a small fictional-name
  dictionary, `docintell/names.py`) union a LLM channel (`--llm` / `PII_LLM=1`,
  default OFF), replaced with typed tokens (`[NAME]`, `[DOB]`, `[ID-NO]`, …).
  Matching is whitespace-insensitive (PDF line wrapping splits values). Per-doc
  redaction reports live in the `doc_text` table (counts by channel/span type,
  no values); the ORIGINAL extracted text is retained there too — local SQLite
  only; the review queue (M4) displays the REDACTED text (privacy-first).
- **Zero-leak assertion:** `docintell.pii.assert_no_leak(payload, registry_values)`
  — whitespace-insensitive check that no unredacted registry value survives;
  M3 wraps LLM request payloads with it, M5 reports it as a metric.