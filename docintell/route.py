"""Dual-channel confidence router (DESIGN.md §4.1 router box, §4.7, M4).

Two channels produce one merged score per document:

- **LLM channel:** ``self_confidence`` from the extraction call (alone it is
  uncalibrated and unreliable — it is only one input, §4.7).
- **Rule channel:** forced downgrades with human-readable reasons — required
  field missing (per-type list, §4.2), schema retries exhausted, parse_error
  documents, un-normalizable value strings (format-anomaly signal), scanned/OCR
  documents, cross-field contradictions (§4.3 edge cases).

Merge semantics: ``merged = min(self_confidence, rule caps)`` — the rule channel
can CAP the score but never raise it. Rules whose cap sits below the default
threshold (0.75) therefore force review unless the threshold is lowered
deliberately; ``schema_error`` / ``parse_error`` are *forced* review regardless
of any threshold. Otherwise: ``auto_pass`` iff ``merged >= threshold``
(``CONFIDENCE_THRESHOLD``, default 0.75 — a business parameter, not a constant).

Every review-routed document gets a ``review_items`` row whose reason is the
joined degrade-reason list (or ``low_confidence`` when only the score was too
low), so the reviewer knows WHY the document was stopped (§4.8).

Runner (idempotent by ``extractions.route_decision IS NULL``):

    uv run python -m docintell.route [--db PATH] [--threshold 0.75] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from docintell import store
from docintell.config import Settings
from docintell.normalize import AMOUNT_FIELDS, DATE_FIELDS

# --- rule-channel configuration (§4.7; caps are business parameters) ------------

# Required fields per document type (DESIGN.md §4.2). Kept here rather than
# imported from ``datagen`` so the pipeline package stays independent of the
# generator (same convention as ``store._DOC_ID_PREFIXES``).
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "CLAIM_FORM": (
        "claim_id",
        "policy_number",
        "patient_name",
        "patient_dob",
        "claim_date",
        "provider_name",
        "diagnosis_codes",
        "procedure_description",
        "amount_claimed",
    ),
    "MEDICAL_RECEIPT": (
        "receipt_no",
        "facility_name",
        "patient_name",
        "insurance_id",
        "service_date_from",
        "service_date_to",
        "line_items",
        "total_amount",
    ),
    "DIAGNOSIS_SUMMARY": (
        "patient_name",
        "patient_dob",
        "mrn",
        "diagnosis_code",
        "diagnosis_text",
        "onset_date",
        "provider_name",
        "notes",
    ),
}

# Caps below the default threshold 0.75 ⇒ these rules force review at the
# default setting; a deliberately lower threshold can still auto-pass them.
CAP_SCHEMA_ERROR = 0.0  # retries exhausted — human eyes required, always
CAP_PARSE_ERROR = 0.0  # never reached extraction (e.g. OCR unconfigured)
CAP_EXTRACTION_SKIPPED = 0.0  # no redacted text to extract from
CAP_MISSING_REQUIRED = 0.5  # §4.3 missing_required edge case
CAP_FORMAT_ANOMALY = 0.6  # §4.3 format-anomaly edge case
CAP_CONTRADICTION = 0.5  # §4.3 cross-field contradiction edge case
CAP_SCANNED_OCR = 0.7  # scanned docs went through the VLM OCR path (§4.4)

# Rules that force review no matter what the threshold or score says.
_FORCED_REVIEW = frozenset({"schema_error", "parse_error", "extraction_skipped"})

_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_LINE_ITEM_AMOUNT_FIELDS = ("unit_price", "line_total")
_LINE_ITEM_QTY_FIELD = "qty"
# Tolerance for line_total ≈ qty × unit_price float comparison.
_TOTAL_TOLERANCE = 0.011


@dataclass
class RouteResult:
    """Outcome of routing one document (§4.7)."""

    decision: str  # "auto_pass" | "review"
    merged_confidence: float
    degrade_reasons: list[str] = field(default_factory=list)


# --- rule channel ---------------------------------------------------------------


def _is_redaction_token(value: object) -> bool:
    """True for typed PII tokens (``[NAME]``, ``[DOB]`` …) — kept verbatim on purpose."""
    return isinstance(value, str) and value.startswith("[")


def _check_format_anomalies(fields: dict) -> list[str]:
    """Format-anomaly degrade signal (§4.2/§4.3): values that survived normalization.

    ``normalize.normalize_fields`` rewrites what it can (dates → ISO, amounts →
    float, codes → uppercase) and KEEPS the original when normalization fails —
    a leftover non-ISO date string or non-numeric amount string is exactly that
    anomaly signal. Redaction tokens are legitimate values, not anomalies.
    """
    reasons: list[str] = []
    for name, value in fields.items():
        if name in DATE_FIELDS and isinstance(value, str):
            if not _is_redaction_token(value) and not _ISO_DATE_RE.fullmatch(value):
                reasons.append(f"format_anomaly:{name}")
        elif name in AMOUNT_FIELDS and isinstance(value, str):
            reasons.append(f"format_anomaly:{name}")
        elif name == "line_items" and isinstance(value, list):
            for i, item in enumerate(value):
                if not isinstance(item, dict):
                    continue
                for sub in (*_LINE_ITEM_AMOUNT_FIELDS, _LINE_ITEM_QTY_FIELD):
                    if isinstance(item.get(sub), str):
                        reasons.append(f"format_anomaly:line_items[{i}].{sub}")
    return reasons


def _check_contradictions(doc_type: str | None, fields: dict) -> list[str]:
    """Cross-field contradiction signal (§4.3, MEDICAL_RECEIPT only).

    Catches the two injected receipt contradictions: an inverted service date
    range (``service_date_to`` before ``service_date_from``) and a line whose
    ``line_total`` does not equal ``qty × unit_price``.
    """
    reasons: list[str] = []
    if doc_type != "MEDICAL_RECEIPT":
        return reasons
    date_from = fields.get("service_date_from")
    date_to = fields.get("service_date_to")
    if (
        isinstance(date_from, str)
        and _ISO_DATE_RE.fullmatch(date_from)
        and isinstance(date_to, str)
        and _ISO_DATE_RE.fullmatch(date_to)
        and date_to < date_from
    ):
        reasons.append("contradiction:service_date_range")
    line_items = fields.get("line_items")
    if isinstance(line_items, list):
        for i, item in enumerate(line_items):
            if not isinstance(item, dict):
                continue
            qty = item.get(_LINE_ITEM_QTY_FIELD)
            unit = item.get("unit_price")
            total = item.get("line_total")
            if not all(isinstance(v, (int, float)) for v in (qty, unit, total)):
                continue
            if abs(qty * unit - total) > _TOTAL_TOLERANCE:
                reasons.append(f"contradiction:line_items[{i}].line_total")
    return reasons


def _rule_caps(extraction_row, document_row) -> tuple[list[str], list[float], bool]:
    """Run every rule-channel check; return ``(reasons, caps, forced_review)``.

    ``extraction_row`` may be None (a ``parse_error`` document that never
    reached extraction); ``document_row`` may be None for orphan extraction
    rows (defensive — the runner always passes both).
    """
    reasons: list[str] = []
    caps: list[float] = []
    forced = False

    if document_row is not None and document_row["parse_status"] == "parse_error":
        reasons.append("parse_error")
        caps.append(CAP_PARSE_ERROR)
        forced = True

    status = extraction_row["status"] if extraction_row is not None else None
    if status == "schema_error":
        reasons.append("schema_error")
        caps.append(CAP_SCHEMA_ERROR)
        forced = True
    elif status == "skipped":
        reasons.append("extraction_skipped")
        caps.append(CAP_EXTRACTION_SKIPPED)
        forced = True

    if extraction_row is not None and status == "extracted":
        doc_type = extraction_row["doc_type"]
        try:
            fields = json.loads(extraction_row["fields_json"])
        except (ValueError, TypeError):
            fields = {}
        if not isinstance(fields, dict):
            fields = {}

        missing = [
            name
            for name in REQUIRED_FIELDS.get(doc_type, ())
            if fields.get(name) is None
        ]
        for name in missing:
            reasons.append(f"missing_required:{name}")
        if missing:
            caps.append(CAP_MISSING_REQUIRED)

        anomaly_reasons = _check_format_anomalies(fields)
        reasons.extend(anomaly_reasons)
        if anomaly_reasons:
            caps.append(CAP_FORMAT_ANOMALY)

        contradiction_reasons = _check_contradictions(doc_type, fields)
        reasons.extend(contradiction_reasons)
        if contradiction_reasons:
            caps.append(CAP_CONTRADICTION)

    if (
        document_row is not None
        and document_row["is_scanned"]
        and document_row["parse_status"] == "parsed"
    ):
        # Scanned documents only reach extraction through the VLM OCR path
        # (§4.4) — inherently lower quality; degrade them but do not force
        # review (a low threshold may still auto-pass them).
        reasons.append("scanned_ocr_low_quality")
        caps.append(CAP_SCANNED_OCR)

    return reasons, caps, forced


# --- merge + split ----------------------------------------------------------------


def route_document(extraction_row, document_row, threshold: float) -> RouteResult:
    """Route ONE document: merge LLM self-confidence with rule caps, then split.

    ``merged = min(self_confidence, rule caps)`` — rules cap but never raise.
    ``self_confidence`` NULL (schema_error / skipped rows) counts as 0.0. If any
    forced-review rule fires (``schema_error`` / ``parse_error`` /
    ``extraction_skipped``) the decision is ``review`` regardless of threshold;
    otherwise ``auto_pass`` iff ``merged >= threshold``.
    """
    reasons, caps, forced = _rule_caps(extraction_row, document_row)
    self_confidence = extraction_row["self_confidence"] if extraction_row is not None else None
    self_score = float(self_confidence) if self_confidence is not None else 0.0
    merged = min([self_score, *caps])
    decision = "review" if forced or merged < threshold else "auto_pass"
    return RouteResult(decision=decision, merged_confidence=merged, degrade_reasons=reasons)


# --- runner -----------------------------------------------------------------------


def run_route(conn, *, threshold: float | None = None, limit: int | None = None) -> dict:
    """Route every extraction lacking a decision; persist outcome + review queue.

    Idempotent: selects ``route_decision IS NULL`` rows, so re-running processes
    0 docs once every extraction has a decision. Review-routed documents get a
    ``review_items`` row (reason = joined degrade reasons, or ``low_confidence``
    when only the score was too low); ``parse_error`` documents WITHOUT an
    extraction row are queued directly with reason ``parse_error`` (§4.4
    graceful degradation — they never reached extraction at all).
    """
    if threshold is None:
        threshold = Settings.from_env().confidence_threshold

    summary: dict = {
        "threshold": threshold,
        "processed": 0,
        "auto_pass": 0,
        "review": 0,
        "review_items_created": 0,
        "parse_error_without_extraction": 0,
        "degrade_reasons": Counter(),
    }

    for row in store.list_unrouted_extractions(conn, limit=limit):
        doc = store.get_document(conn, row["doc_id"])
        result = route_document(row, doc, threshold)
        store.update_routing(
            conn,
            row["doc_id"],
            merged_confidence=result.merged_confidence,
            route_decision=result.decision,
            degrade_reasons_json=json.dumps(result.degrade_reasons, ensure_ascii=False),
        )
        summary["processed"] += 1
        summary[result.decision] += 1
        summary["degrade_reasons"].update(result.degrade_reasons)
        if result.decision == "review":
            reason = "; ".join(result.degrade_reasons) or "low_confidence"
            if store.ensure_review_item(conn, row["doc_id"], reason):
                summary["review_items_created"] += 1

    for doc in store.list_parse_error_documents_without_extraction(conn):
        summary["parse_error_without_extraction"] += 1
        summary["degrade_reasons"]["parse_error"] += 1
        if store.ensure_review_item(conn, doc["doc_id"], "parse_error"):
            summary["review_items_created"] += 1

    return summary


def _print_summary(summary: dict) -> None:
    print(
        f"Routed {summary['processed']} docs at threshold "
        f"{summary['threshold']}: auto_pass={summary['auto_pass']}, "
        f"review={summary['review']}"
    )
    print(
        f"Review items created: {summary['review_items_created']} "
        f"(incl. {summary['parse_error_without_extraction']} parse_error docs "
        "without extraction)"
    )
    if summary["degrade_reasons"]:
        print("Top degrade reasons:")
        for reason, count in summary["degrade_reasons"].most_common(10):
            print(f"  {reason} — {count}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Route extracted documents: dual-channel confidence split (M4)."
    )
    parser.add_argument("--db", default=None, help="SQLite path (default: settings DB_PATH)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="override CONFIDENCE_THRESHOLD (default: settings value, 0.75)",
    )
    parser.add_argument("--limit", type=int, default=None, help="max documents to route")
    args = parser.parse_args(argv)

    db_path = args.db or Settings.from_env().db_path
    if not Path(db_path).exists():
        print(f"error: database not found: {db_path} (run ingest + extract first)",
              file=sys.stderr)
        return 1

    conn = store.init_db(db_path)
    try:
        summary = run_route(conn, threshold=args.threshold, limit=args.limit)
    finally:
        conn.close()
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
