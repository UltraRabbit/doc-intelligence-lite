# Doc Intelligence Lite

Sample portfolio project — a document-intelligence pipeline for a **fictional**
health-insurance claims scenario (claim forms, medical receipts, diagnosis summaries).
All data is synthetic; no real patient information.

**Status: M0 — repo skeleton.** Pipeline stages (ingest → parse → PII redaction →
extraction/classification/summary → confidence routing → review queue → feedback)
are stubbed; the full case study, measured eval numbers, and screenshots land in
later milestones (see DESIGN.md §8, kept private).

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