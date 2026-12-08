"""M5 evaluation runner (DESIGN.md §4.9) — scores a live pipeline run.

Runs the gold set (90 docs, ``eval/gold/``) against the pipeline's SQLite
state (``data/docintell.db``): extraction P/R/F1 per type and field,
classification accuracy + confusion matrix, PII redaction recall /
over-redaction / zero-leak assertion, routing quality (auto-pass/review
rates, miss rate, catch rate, threshold sweep) and robustness counts.
Writes ``eval/reports/eval_report.md`` + ``eval_report.json``.

Both sides of every comparison go through ``docintell.normalize`` (the same
normalization M3 persists with) and the token-aware gold mapping of
``eval/metrics.py`` (redacted-before-LLM: typed tokens ARE the correct
extracted value for registered PII fields).

Usage:
    uv run python -m eval.run_eval [--db PATH] [--gold-dir PATH]
                                   [--reports-dir PATH] [--threshold 0.75]
                                   [--note TEXT] [--check-zero-leak]

``--check-zero-leak`` exits non-zero when ``leaks_found > 0`` (CI gate;
usable against any fixture DB via ``--db``/``--gold-dir``).

The runner needs NO network: the live LLM work happens in the ingest/extract
runners; evaluation only reads the persisted state.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

if __package__ in (None, ""):  # `python eval/run_eval.py` from the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docintell import goldset, pii, route, store
from docintell.config import Settings
from eval import metrics

DEFAULT_REPORTS_DIR = "eval/reports"
DEFAULT_SWEEP = (0.60, 0.70, 0.75, 0.80, 0.90)

EXTRACTION_STATUSES = ("extracted", "schema_error", "skipped")


# --- collection -------------------------------------------------------------------------


def collect_gold_state(conn, gold_docs: dict[str, dict]) -> dict[str, dict]:
    """Per-gold-doc pipeline state: document, doc_text, extraction, registry."""
    state: dict[str, dict] = {}
    for doc_id in sorted(gold_docs):
        gold = gold_docs[doc_id]
        extraction = store.get_extraction(conn, doc_id)
        doc_text = store.get_doc_text(conn, doc_id)
        registry_rows = store.get_pii_registry_for_doc(conn, doc_id)
        state[doc_id] = {
            "gold": gold,
            "document": store.get_document(conn, doc_id),
            "doc_text": doc_text,
            "extraction": extraction,
            "registry": [(r["span_type"], r["value"]) for r in registry_rows],
        }
    return state


# --- report computation -------------------------------------------------------------------


def compute_report(
    conn,
    *,
    gold_dir: str = goldset.DEFAULT_GOLD_DIR,
    threshold: float = 0.75,
    sweep_thresholds: tuple[float, ...] = DEFAULT_SWEEP,
    note: str = "",
) -> dict:
    """Compute the full evaluation report dict (pure over DB + gold files)."""
    gold_docs = goldset.load_gold_docs(gold_dir)
    state = collect_gold_state(conn, gold_docs)

    # --- per-doc comparison + routing inputs -------------------------------------
    doc_comparison: dict[str, dict] = {}
    doc_routing: list[dict] = []
    sweep_rows: list[dict] = []
    classification_rows: list[dict] = []
    extraction_entries: list[dict] = []
    status_counts = {s: 0 for s in EXTRACTION_STATUSES}
    parse_error_count = 0
    no_extraction_count = 0

    for doc_id, entry in state.items():
        gold = entry["gold"]
        gold_type = gold["doc_type"]
        extraction = entry["extraction"]
        document = entry["document"]

        extracted_fields = None
        extracted_doc_type = None
        if extraction is not None and extraction["status"] == "extracted":
            try:
                extracted_fields = json.loads(extraction["fields_json"])
            except (ValueError, TypeError):
                extracted_fields = None
            extracted_doc_type = extraction["doc_type"]

        expected_eval = metrics.build_eval_expected(gold["expected_fields"], entry["registry"])
        comparison = metrics.compare_doc_fields(gold_type, expected_eval, extracted_fields)
        doc_comparison[doc_id] = comparison

        if extraction is not None:
            status_counts[extraction["status"]] = (
                status_counts.get(extraction["status"], 0) + 1
            )
        else:
            no_extraction_count += 1
        if document is not None and document["parse_status"] == "parse_error":
            parse_error_count += 1

        extraction_entries.append(
            {
                "doc_type": gold_type,
                "fields": metrics.per_field_counts(comparison),
            }
        )
        classification_rows.append(
            {"gold_doc_type": gold_type, "extracted_doc_type": extracted_doc_type}
        )

        # Routing: recompute from stored self_confidence + rule caps (§4.7),
        # identical to the live route run at the same threshold.
        routing = route.route_document(extraction, document, threshold)
        has_field_error = comparison["has_field_error"]
        doc_routing.append(
            {
                "doc_id": doc_id,
                "decision": routing.decision,
                "has_comparable_extraction": (
                    extraction is not None and extraction["status"] == "extracted"
                ),
                "has_field_error": has_field_error,
            }
        )
        sweep_rows.append(
            {
                "doc_id": doc_id,
                "extraction_row": dict(extraction) if extraction is not None else None,
                "document_row": dict(document) if document is not None else None,
                "has_field_error": has_field_error,
            }
        )

    # --- PII inputs -------------------------------------------------------------------
    registry_by_doc = {doc_id: entry["registry"] for doc_id, entry in state.items()}
    redacted_text_by_doc = {
        doc_id: (entry["doc_text"]["redacted_text"] if entry["doc_text"] else None)
        for doc_id, entry in state.items()
    }
    rule_hits_by_doc: dict[str, list[str]] = {}
    for doc_id, entry in state.items():
        if entry["doc_text"] is None:
            continue
        raw_text = entry["doc_text"]["raw_text"]
        if not raw_text.strip():
            continue
        _redacted, hits = pii.apply_rule_channel(raw_text)
        rule_hits_by_doc[doc_id] = [h.value for h in hits]

    payload_log_by_doc = metrics.parse_payload_logs(
        {
            doc_id: (entry["extraction"]["llm_payload_log"] if entry["extraction"] else None)
            for doc_id, entry in state.items()
        }
    )

    # --- assemble ---------------------------------------------------------------------
    report: dict = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "gold_dir": str(gold_dir),
        "threshold": threshold,
        "gold_total": len(gold_docs),
        "note": note,
        "extraction": metrics.extraction_metrics(extraction_entries),
        "classification": metrics.classification_metrics(classification_rows),
        "pii": {
            "redaction_recall": metrics.redaction_recall(registry_by_doc, redacted_text_by_doc),
            "over_redaction": metrics.over_redaction(rule_hits_by_doc, registry_by_doc),
            "zero_leak": metrics.zero_leak_metrics(payload_log_by_doc, registry_by_doc),
        },
        "routing": {
            **metrics.routing_metrics(doc_routing),
            "threshold_sweep": metrics.threshold_sweep(sweep_rows, sweep_thresholds,
                                                         route.route_document),
        },
        "robustness": {
            "extraction_status_counts": status_counts,
            "schema_error_count": status_counts.get("schema_error", 0),
            "schema_error_rate": status_counts.get("schema_error", 0) / len(gold_docs),
            "parse_error_count": parse_error_count,
            "parse_error_rate": parse_error_count / len(gold_docs),
            "no_extraction_row_count": no_extraction_count,
            "retries": metrics.retry_stats(payload_log_by_doc),
        },
        "per_doc": {
            doc_id: {
                "gold_doc_type": entry["gold"]["doc_type"],
                "scanned": bool(entry["gold"]["scanned"]),
                "parse_status": entry["document"]["parse_status"] if entry["document"] else None,
                "extraction_status": entry["extraction"]["status"] if entry["extraction"] else None,
                "extracted_doc_type": (
                    entry["extraction"]["doc_type"]
                    if entry["extraction"] is not None
                    else None
                ),
                "route_decision": next(
                    (d["decision"] for d in doc_routing if d["doc_id"] == doc_id), None
                ),
                "has_field_error": doc_comparison[doc_id]["has_field_error"],
                "mismatched_fields": doc_comparison[doc_id]["mismatched_fields"],
            }
            for doc_id, entry in sorted(state.items())
        },
        "caveats": [
            "Scanned documents (11 of the 90 gold docs) have NO OCR endpoint in this "
            "run: they degrade to parse_error and enter the review queue — honest "
            "degradation, counted against extraction recall and classification "
            "accuracy rather than excluded.",
            "All data is synthetic (datagen, fixed seed); the LLM endpoint is a "
            "single local model (Qwen4-35B) — numbers measure THIS pipeline on THIS "
            "endpoint, not a model bake-off.",
            "Gold expected_fields hold raw ground-truth values; evaluation maps them "
            "through the pii_registry into the redaction view the extractor actually "
            "saw (typed tokens are the correct value for registered PII fields — "
            "see eval/metrics.py).",
            "Redaction recall is assessed over registry rows of docs that HAVE "
            "a redacted text; parse_error docs were never parsed, so their "
            "registry rows are not assessable and are reported separately.",
            "M5 redaction includes a registry-guided final pass: after the rule + "
            "LLM channels, every value in the document's pii_registry is "
            "deterministically redacted if still present. On synthetic data the "
            "registry stands in for an insurer's member/claims records, so gold "
            "redaction recall is 100% by construction — the honest signal is the "
            "rule/LLM channel hit counts in the redaction reports and the "
            "unmatched-LLM-value counts, not the recall figure alone.",
        ],
    }
    return report


# --- report writers ------------------------------------------------------------------------


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _fmt_f1(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def write_markdown(report: dict) -> str:
    """Human-readable Markdown report (tables + honest caveats)."""
    lines: list[str] = []
    add = lines.append
    add("# Doc Intelligence Lite — Evaluation Report (M5)")
    add("")
    add(f"Generated: {report['generated_at']}  ")
    add(f"Gold set: {report['gold_total']} docs (`{report['gold_dir']}`)  ")
    add(f"Routing threshold: {report['threshold']}  ")
    if report.get("note"):
        add(f"Run note: {report['note']}")
    add("")

    ext = report["extraction"]
    add("## Extraction (field-level P/R/F1)")
    add("")
    add("Both sides normalized via `docintell.normalize`; PII fields compared as "
        "redaction tokens (see caveats). Recall denominator includes docs whose "
        "extraction failed (parse_error / schema_error) — end-to-end view.")
    add("")
    add("| doc_type | docs | precision | recall | F1 |")
    add("|---|---:|---:|---:|---:|")
    docs_per_type: dict[str, int] = {}
    for entry in report["per_doc"].values():
        docs_per_type[entry["gold_doc_type"]] = (
            docs_per_type.get(entry["gold_doc_type"], 0) + 1
        )
    for doc_type, stats in sorted(ext["by_type"].items()):
        add(
            f"| {doc_type} | {docs_per_type.get(doc_type, 0)} "
            f"| {_fmt_pct(stats['precision'])} "
            f"| {_fmt_pct(stats['recall'])} | {_fmt_f1(stats['f1'])} |"
        )
    overall = ext["overall_micro"]
    add(
        f"| **overall (micro)** | {report['gold_total']} "
        f"| {_fmt_pct(overall['precision'])} | {_fmt_pct(overall['recall'])} "
        f"| {_fmt_f1(overall['f1'])} |"
    )
    add("")
    add(
        f"Weighted overall F1 (by gold-doc count per type): "
        f"**{_fmt_f1(ext['weighted_overall_f1'])}**"
    )
    add("")
    add("### Per-field F1")
    add("")
    for doc_type in sorted(ext["per_field"]):
        add(f"**{doc_type}**")
        add("")
        add("| field | precision | recall | F1 | matched / expected / extracted |")
        add("|---|---:|---:|---:|---:|")
        for field_name, stats in ext["per_field"][doc_type].items():
            add(
                f"| {field_name} | {_fmt_pct(stats['precision'])} "
                f"| {_fmt_pct(stats['recall'])} | {_fmt_f1(stats['f1'])} "
                f"| {stats['matched']} / {stats['expected_nonnull']} "
                f"/ {stats['extracted_nonnull']} |"
            )
        add("")

    cls = report["classification"]
    add("## Classification")
    add("")
    add(
        f"Accuracy: **{_fmt_pct(cls['accuracy'])}** "
        f"({cls['correct']}/{cls['total']}; schema_error / no-extraction docs count as errors)"
    )
    add("")
    matrix = cls["confusion_matrix"]
    preds = list(metrics.CONFUSION_PREDICTIONS)
    add("| gold \\ extracted | " + " | ".join(preds) + " |")
    add("|---|" + "---:|" * len(preds))
    for gold_type in ("CLAIM_FORM", "MEDICAL_RECEIPT", "DIAGNOSIS_SUMMARY"):
        row = matrix[gold_type]
        add(f"| {gold_type} | " + " | ".join(str(row[p]) for p in preds) + " |")
    add("")

    pii_report = report["pii"]
    recall = pii_report["redaction_recall"]
    over = pii_report["over_redaction"]
    leak = pii_report["zero_leak"]
    add("## PII")
    add("")
    add("| metric | value |")
    add("|---|---:|")
    add(
        f"| redaction recall (assessable gold registry rows) "
        f"| {_fmt_pct(recall['recall'])} "
        f"({recall['redacted']}/{recall['registry_rows_assessed']}) |"
    )
    add(
        f"| registry rows not assessable (no redacted text — parse_error docs) "
        f"| {recall['rows_without_text']} rows / {recall['docs_without_text']} docs |"
    )
    add(
        f"| over-redaction rate (rule hits vs registry) "
        f"| {_fmt_pct(over['over_redaction_rate'])} "
        f"({over['unmatched']}/{over['rule_hits_total']}) |"
    )
    add(
        f"| **zero-leak assertion** (LLM payload logs) "
        f"| **{leak['verdict']}** — leaks_found={leak['leaks_found']} "
        f"(docs checked: {leak['docs_checked']}) |"
    )
    add(
        f"| independent payload re-check | leak docs: "
        f"{leak['payload_recheck_leak_docs']} |"
    )
    add("")
    add("Recall by span type: " + ", ".join(
        f"{t}: {s['redacted']}/{s['total']}" for t, s in recall["by_span_type"].items()
    ))
    add("")
    if leak["offending_docs"]:
        add("⚠️ Offending docs (stored leak_violations):")
        for doc in leak["offending_docs"]:
            add(f"- {doc['doc_id']}: {doc['span_types']} ({doc['count']})")
        add("")

    routing = report["routing"]
    add("## Routing")
    add("")
    add("| metric | value |")
    add("|---|---:|")
    add(
        f"| auto-pass rate | {_fmt_pct(routing['auto_pass_rate'])} "
        f"({routing['auto_pass']}/{routing['total']}) |"
    )
    add(
        f"| review rate | {_fmt_pct(routing['review_rate'])} "
        f"({routing['review']}/{routing['total']}) |"
    )
    add(
        f"| miss rate (auto-pass docs w/ ≥1 field error) "
        f"| {_fmt_pct(routing['miss_rate'])} ({routing['miss_count']}) |"
    )
    add(
        f"| catch rate (review docs w/ extraction+gold, ≥1 field error) "
        f"| {_fmt_pct(routing['catch_rate'])} "
        f"({routing['catch_count']}/{routing['review_comparable']}) |"
    )
    add(f"| forced-review docs (no comparable extraction) | {routing['forced_review_docs']} |")
    add("")
    add("### Threshold sweep (recomputed from stored self_confidence + rule caps)")
    add("")
    add("| threshold | auto-pass | review | auto-pass rate | miss rate |")
    add("|---:|---:|---:|---:|---:|")
    for row in routing["threshold_sweep"]:
        add(
            f"| {row['threshold']:.2f} | {row['auto_pass']} | {row['review']} "
            f"| {_fmt_pct(row['auto_pass_rate'])} | {_fmt_pct(row['miss_rate'])} |"
        )
    add("")

    rob = report["robustness"]
    add("## Robustness")
    add("")
    add("| metric | value |")
    add("|---|---:|")
    add(f"| schema_error | {rob['schema_error_count']} ({_fmt_pct(rob['schema_error_rate'])}) |")
    add(f"| parse_error | {rob['parse_error_count']} ({_fmt_pct(rob['parse_error_rate'])}) |")
    add(f"| no extraction row | {rob['no_extraction_row_count']} |")
    retries = rob["retries"]
    add(
        f"| LLM retries | {retries['retries_total']} retries across "
        f"{retries['docs_with_retries']} docs ({retries['attempts_total']} attempts logged) |"
    )
    add("")

    add("## Honest caveats")
    add("")
    for caveat in report["caveats"]:
        add(f"- {caveat}")
    add("")
    return "\n".join(lines)


def write_reports(report: dict, reports_dir: str | Path) -> tuple[Path, Path]:
    """Write eval_report.md + eval_report.json; returns both paths."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = reports_dir / "eval_report.md"
    json_path = reports_dir / "eval_report.json"
    md_path.write_text(write_markdown(report))
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return md_path, json_path


# --- CLI ------------------------------------------------------------------------------------


def _print_summary(report: dict) -> None:
    ext = report["extraction"]
    cls = report["classification"]
    pii_report = report["pii"]
    routing = report["routing"]
    rob = report["robustness"]
    print(f"Gold set: {report['gold_total']} docs @ threshold {report['threshold']}")
    for doc_type, stats in sorted(ext["by_type"].items()):
        print(
            f"  {doc_type}: P={_fmt_pct(stats['precision'])} "
            f"R={_fmt_pct(stats['recall'])} F1={_fmt_f1(stats['f1'])}"
        )
    print(
        f"  overall micro F1={_fmt_f1(ext['overall_micro']['f1'])} "
        f"weighted={_fmt_f1(ext['weighted_overall_f1'])}"
    )
    print(f"  classification accuracy: {_fmt_pct(cls['accuracy'])}")
    recall = pii_report["redaction_recall"]
    print(
        f"  PII recall: {_fmt_pct(recall['recall'])} ({recall['redacted']}/"
        f"{recall['registry_rows_assessed']} assessable rows); "
        f"over-redaction {_fmt_pct(pii_report['over_redaction']['over_redaction_rate'])}; "
        f"leaks_found={pii_report['zero_leak']['leaks_found']} "
        f"({pii_report['zero_leak']['verdict']})"
    )
    print(
        f"  routing: auto_pass={_fmt_pct(routing['auto_pass_rate'])} "
        f"review={_fmt_pct(routing['review_rate'])} "
        f"miss={_fmt_pct(routing['miss_rate'])} catch={_fmt_pct(routing['catch_rate'])}"
    )
    print(
        f"  robustness: schema_error={rob['schema_error_count']} "
        f"parse_error={rob['parse_error_count']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M5 evaluation runner (DESIGN.md §4.9).")
    parser.add_argument("--db", default=None, help="SQLite path (default: settings DB_PATH)")
    parser.add_argument(
        "--gold-dir", default=goldset.DEFAULT_GOLD_DIR, help="gold-set directory"
    )
    parser.add_argument(
        "--reports-dir", default=DEFAULT_REPORTS_DIR, help="report output directory"
    )
    parser.add_argument(
        "--threshold", type=float, default=None, help="routing threshold (default: settings, 0.75)"
    )
    parser.add_argument(
        "--sweep",
        default=None,
        help="comma-separated threshold sweep (default: 0.60,0.70,0.75,0.80,0.90)",
    )
    parser.add_argument("--note", default="", help="free-text run note embedded in the report")
    parser.add_argument(
        "--check-zero-leak",
        action="store_true",
        help="exit non-zero when leaks_found > 0 (CI gate)",
    )
    parser.add_argument(
        "--no-write", action="store_true", help="compute only; do not write report files"
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    db_path = args.db or settings.db_path
    if not Path(db_path).exists():
        print(f"error: database not found: {db_path}", file=sys.stderr)
        return 1

    threshold = args.threshold if args.threshold is not None else settings.confidence_threshold
    sweep = (
        tuple(float(t) for t in args.sweep.split(","))
        if args.sweep
        else DEFAULT_SWEEP
    )

    conn = store.init_db(db_path)
    try:
        report = compute_report(
            conn,
            gold_dir=args.gold_dir,
            threshold=threshold,
            sweep_thresholds=sweep,
            note=args.note,
        )
    finally:
        conn.close()

    _print_summary(report)
    if not args.no_write:
        md_path, json_path = write_reports(report, args.reports_dir)
        print(f"Reports: {md_path}, {json_path}")

    if args.check_zero_leak:
        leaks = report["pii"]["zero_leak"]["leaks_found"]
        if leaks > 0:
            print(f"ZERO-LEAK CHECK FAILED: {leaks} doc(s) with leak violations", file=sys.stderr)
            return 1
        print("Zero-leak check passed: leaks_found=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
