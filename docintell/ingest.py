"""Document ingestion runner (DESIGN.md §4.1 first pipeline boxes, M2).

Processes documents with ``parse_status='pending'``:

    parse (pymupdf / VLM OCR with graceful degradation)
      → PII redaction (rule channel always; LLM channel via --llm / PII_LLM=1,
        default OFF so local runs need no endpoint; registry-guided final pass
        always — deterministic zero-leak guarantee for the document's known
        registered values, M5 / DESIGN.md §4.5)
      → persist raw + redacted text + redaction report (``doc_text`` table)
      → update ``documents.parse_status`` ('parsed' | 'parse_error' + reason)

Idempotent: already-parsed documents are skipped (only 'pending' is selected).
Zero crashes: OCR-unconfigured / OCR-failed / corrupt PDFs degrade to
``parse_error`` with a reason (review queue, §4.4) — the runner always exits 0.

``--redact-only`` (M4.5) skips parsing entirely: every stored ``doc_text`` row
is re-redacted from its stored ``raw_text`` (updated: ``redacted_text``,
``redaction_report_json``, ``redacted_at``), e.g. after a redaction-policy
change. Idempotent; ``documents.parse_status`` and the PDFs are untouched.

``--gold`` (M5) restricts the run to the gold-manifest doc_ids (eval/gold/,
via ``docintell.goldset``) — e.g. ``--redact-only --llm --gold`` re-runs the
redaction WITH the LLM channel for exactly the evaluation set, closing the
rule-channel-only NAME gap for gold docs before extraction.

Usage:
    uv run python -m docintell.ingest [--limit N] [--doc-type CLAIM_FORM]
                                      [--llm | --no-llm] [--redact-only]
                                      [--gold [--gold-dir PATH]] [--db PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from docintell import goldset, parse, pii, store
from docintell.config import Settings


def run_ingest(
    conn,
    *,
    ocr_client: parse.OcrClient | None = None,
    pii_llm_client: pii.PiiLlmClient | None = None,
    limit: int | None = None,
    doc_type: str | None = None,
) -> dict:
    """Parse + redact all pending documents; returns a summary dict."""
    pending = store.list_pending_documents(conn, limit=limit, doc_type=doc_type)
    summary: dict = {
        "processed": 0,
        "parsed": 0,
        "parse_error": 0,
        "parse_error_reasons": {},
        "redaction": {
            "docs": 0,
            "total_hits": 0,
            "by_channel": {"rule": 0, "llm": 0, "registry_guard": 0},
            "by_span_type": {},
            "llm_values_unmatched": 0,
        },
    }
    for row in pending:
        summary["processed"] += 1
        result = parse.parse_pdf(
            Path(row["file_path"]),
            scanned=bool(row["is_scanned"]),
            ocr_client=ocr_client,
        )
        if not result.ok:
            store.update_parse_result(conn, row["doc_id"], "parse_error", result.reason)
            summary["parse_error"] += 1
            reasons = summary["parse_error_reasons"]
            reasons[result.reason] = reasons.get(result.reason, 0) + 1
            continue

        registry_values = [
            (r["span_type"], r["value"])
            for r in store.get_pii_registry_for_doc(conn, row["doc_id"])
        ]
        redaction = pii.redact_text(
            result.text, llm_client=pii_llm_client, registry_values=registry_values
        )
        report = redaction.report(
            channels={
                "rule": True,
                "llm": pii_llm_client is not None,
                "registry_guard": bool(registry_values),
            }
        )
        store.upsert_doc_text(
            conn,
            row["doc_id"],
            raw_text=result.text,
            redacted_text=redaction.redacted_text,
            redaction_report_json=json.dumps(report),
        )
        store.update_parse_result(conn, row["doc_id"], "parsed", "")
        summary["parsed"] += 1

        red = summary["redaction"]
        red["docs"] += 1
        red["total_hits"] += report["hits_total"]
        for channel, count in report["by_channel"].items():
            red["by_channel"][channel] = red["by_channel"].get(channel, 0) + count
        for span_type, count in report["by_span_type"].items():
            red["by_span_type"][span_type] = red["by_span_type"].get(span_type, 0) + count
        red["llm_values_unmatched"] += report["llm_values_unmatched"]
    return summary


def run_redact_only(
    conn,
    *,
    pii_llm_client: pii.PiiLlmClient | None = None,
    limit: int | None = None,
    doc_type: str | None = None,
    doc_ids: Sequence[str] | None = None,
) -> dict:
    """Re-redact stored ``doc_text.raw_text`` for all parsed docs — NO re-parsing.

    M4.5: after a redaction-policy change (e.g. provider/facility business
    names excluded from redaction), re-run redaction from the stored ORIGINAL
    text instead of re-parsing PDFs. Updates ``redacted_text``,
    ``redaction_report_json`` and ``redacted_at`` per doc;
    ``documents.parse_status`` is untouched. Idempotent.

    M5: ``doc_ids`` restricts the re-redaction to a subset (the ``--gold``
    flag passes the gold-manifest doc_ids) — e.g. closing the LLM-channel gap
    for exactly the evaluation set without touching the other 210+ docs. Each
    doc's ``pii_registry`` rows feed the registry-guided final pass, so the
    re-redaction closes the §4.5 zero-leak line deterministically.
    """
    rows = store.list_doc_text(conn, limit=limit, doc_type=doc_type)
    if doc_ids is not None:
        wanted = set(doc_ids)
        rows = [row for row in rows if row["doc_id"] in wanted]
    summary: dict = {
        "processed": len(rows),
        "redaction": {
            "docs": 0,
            "total_hits": 0,
            "by_channel": {"rule": 0, "llm": 0, "registry_guard": 0},
            "by_span_type": {},
            "llm_values_unmatched": 0,
        },
    }
    for row in rows:
        registry_values = [
            (r["span_type"], r["value"])
            for r in store.get_pii_registry_for_doc(conn, row["doc_id"])
        ]
        redaction = pii.redact_text(
            row["raw_text"], llm_client=pii_llm_client, registry_values=registry_values
        )
        report = redaction.report(
            channels={
                "rule": True,
                "llm": pii_llm_client is not None,
                "registry_guard": bool(registry_values),
            }
        )
        store.upsert_doc_text(
            conn,
            row["doc_id"],
            raw_text=row["raw_text"],
            redacted_text=redaction.redacted_text,
            redaction_report_json=json.dumps(report),
        )
        red = summary["redaction"]
        red["docs"] += 1
        red["total_hits"] += report["hits_total"]
        for channel, count in report["by_channel"].items():
            red["by_channel"][channel] = red["by_channel"].get(channel, 0) + count
        for span_type, count in report["by_span_type"].items():
            red["by_span_type"][span_type] = red["by_span_type"].get(span_type, 0) + count
        red["llm_values_unmatched"] += report["llm_values_unmatched"]
    return summary


def _print_summary(summary: dict) -> None:
    print(
        f"Processed {summary['processed']} docs: "
        f"parsed={summary['parsed']}, parse_error={summary['parse_error']}"
    )
    for reason, count in sorted(summary["parse_error_reasons"].items()):
        print(f"  parse_error reason: {reason} — {count}")
    red = summary["redaction"]
    print(
        f"Redaction: {red['docs']} docs, {red['total_hits']} hits "
        f"(by channel: {red['by_channel']}; unmatched LLM values: "
        f"{red['llm_values_unmatched']})"
    )
    print(f"Redaction hits by span type: {red['by_span_type']}")


def _print_redact_summary(summary: dict) -> None:
    print(f"Re-redacted {summary['processed']} stored doc_text rows (no re-parsing)")
    red = summary["redaction"]
    print(
        f"Redaction: {red['docs']} docs, {red['total_hits']} hits "
        f"(by channel: {red['by_channel']}; unmatched LLM values: "
        f"{red['llm_values_unmatched']})"
    )
    print(f"Redaction hits by span type: {red['by_span_type']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse + PII-redact pending documents.")
    parser.add_argument("--db", default=None, help="SQLite path (default: settings DB_PATH)")
    parser.add_argument("--limit", type=int, default=None, help="max documents to process")
    parser.add_argument(
        "--doc-type",
        default=None,
        help="filter on documents.doc_type (NULL by design at intake — see store.py)",
    )
    llm_group = parser.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--llm", action="store_true", default=None, help="enable the LLM redaction channel"
    )
    llm_group.add_argument(
        "--no-llm", action="store_true", default=None, help="force the LLM channel OFF"
    )
    parser.add_argument(
        "--redact-only",
        action="store_true",
        help="re-redact stored doc_text rows from raw_text (no re-parsing; M4.5)",
    )
    parser.add_argument(
        "--gold",
        action="store_true",
        help="restrict the run to the gold-manifest doc_ids (eval/gold/; M5)",
    )
    parser.add_argument(
        "--gold-dir",
        default=goldset.DEFAULT_GOLD_DIR,
        help="gold-set directory (default: eval/gold)",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    db_path = args.db or settings.db_path
    if not Path(db_path).exists():
        print(f"error: database not found: {db_path} (run datagen first)", file=sys.stderr)
        return 1

    llm_enabled = settings.pii_llm_enabled
    if args.no_llm:
        llm_enabled = False
    if args.llm:
        llm_enabled = True

    pii_llm_client: pii.PiiLlmClient | None = None
    if llm_enabled:
        if settings.llm_base_url:
            pii_llm_client = pii.HttpPiiLlmClient(
                base_url=settings.llm_base_url,
                model=settings.llm_model,
                api_key=settings.llm_api_key,
            )
        else:
            print("warning: PII_LLM enabled but LLM_BASE_URL unset — rule channel only")

    gold_doc_ids: list[str] | None = None
    if args.gold:
        gold_doc_ids = goldset.load_gold_doc_ids(args.gold_dir)
        print(f"gold targeting: {len(gold_doc_ids)} doc_ids from {args.gold_dir}")

    conn = store.init_db(db_path)
    if args.redact_only:
        # M4.5: re-redaction path — no parsing, no OCR client needed.
        try:
            summary = run_redact_only(
                conn,
                pii_llm_client=pii_llm_client,
                limit=args.limit,
                doc_type=args.doc_type,
                doc_ids=gold_doc_ids,
            )
        finally:
            conn.close()
        _print_redact_summary(summary)
        return 0

    ocr_client = parse.make_ocr_client(settings)
    if ocr_client is None:
        print("note: OCR_BASE_URL unset — scanned documents will degrade to parse_error")

    try:
        summary = run_ingest(
            conn,
            ocr_client=ocr_client,
            pii_llm_client=pii_llm_client,
            limit=args.limit,
            doc_type=args.doc_type,
        )
    finally:
        conn.close()
    _print_summary(summary)
    return 0  # graceful degradation: parse errors are outcomes, not crashes


if __name__ == "__main__":
    sys.exit(main())
