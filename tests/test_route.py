"""Tests for docintell.route (dual-channel confidence router, DESIGN.md §4.7, M4).

Tiny tmp_path SQLite fixtures only; no network, no LLM endpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docintell import route, store

# --- fixtures ---------------------------------------------------------------------


def _clean_fields(doc_type: str) -> dict:
    """A complete, normalized, anomaly-free field dict per §4.2 schema."""
    if doc_type == "CLAIM_FORM":
        return {
            "claim_id": "CLM-000001",
            "policy_number": "[ID-NO]",
            "patient_name": "[NAME]",
            "patient_dob": "1980-01-01",
            "claim_date": "2026-01-01",
            "provider_name": "Willow Creek Family Practice",
            "diagnosis_codes": ["Z00.00"],
            "procedure_description": "Annual physical.",
            "amount_claimed": 100.0,
        }
    if doc_type == "MEDICAL_RECEIPT":
        return {
            "receipt_no": "RCP-000001",
            "facility_name": "Riverside Community Hospital",
            "patient_name": "[NAME]",
            "insurance_id": "[ID-NO]",
            "service_date_from": "2026-01-01",
            "service_date_to": "2026-01-02",
            "line_items": [
                {"description": "ECG", "qty": 2, "unit_price": 10.0, "line_total": 20.0}
            ],
            "total_amount": 20.0,
        }
    return {  # DIAGNOSIS_SUMMARY
        "patient_name": "[NAME]",
        "patient_dob": "1980-01-01",
        "mrn": "[MRN]",
        "diagnosis_code": "E11.9",
        "diagnosis_text": "Type 2 diabetes mellitus.",
        "onset_date": "2026-01-01",
        "provider_name": "Lakeview Medical Group",
        "notes": "Follow up in 3 months.",
    }


@pytest.fixture
def conn(tmp_path: Path):
    connection = store.init_db(tmp_path / "route.db")
    try:
        yield connection
    finally:
        connection.close()


def _seed_doc(
    conn,
    doc_id: str,
    *,
    doc_type: str = "CLAIM_FORM",
    parse_status: str = "parsed",
    is_scanned: bool = False,
    extraction: dict | None = None,
    extract: bool = True,
) -> None:
    store.insert_document(
        conn, doc_id, f"data/docs/{doc_id}.pdf",
        doc_type=doc_type, parse_status=parse_status, is_scanned=is_scanned,
    )
    if extract:
        payload = {
            "doc_type": doc_type,
            "fields": _clean_fields(doc_type),
            "summary": "synthetic",
            "self_confidence": 0.9,
            "status": "extracted",
        }
        payload.update(extraction or {})
        if "fields" in (extraction or {}):
            payload["fields"] = extraction["fields"]
        store.upsert_extraction(
            conn,
            doc_id,
            doc_type=payload["doc_type"],
            fields_json=json.dumps(payload["fields"]),
            summary=payload["summary"],
            self_confidence=payload["self_confidence"],
            merged_confidence=payload["self_confidence"],
            status=payload["status"],
            extraction_error_reason=(extraction or {}).get("extraction_error_reason", ""),
        )


# --- route_document: threshold boundary --------------------------------------------


def test_merged_at_threshold_auto_passes(conn) -> None:
    _seed_doc(conn, "CF-1", extraction={"self_confidence": 0.8})
    row = store.get_extraction(conn, "CF-1")
    doc = store.get_document(conn, "CF-1")
    result = route.route_document(row, doc, threshold=0.8)
    assert result.decision == "auto_pass"
    assert result.merged_confidence == 0.8
    assert result.degrade_reasons == []


def test_merged_just_below_threshold_goes_to_review(conn) -> None:
    _seed_doc(conn, "CF-1", extraction={"self_confidence": 0.79})
    row = store.get_extraction(conn, "CF-1")
    doc = store.get_document(conn, "CF-1")
    result = route.route_document(row, doc, threshold=0.8)
    assert result.decision == "review"


# --- route_document: rule caps --------------------------------------------------------


def test_missing_required_field_caps_below_self_confidence(conn) -> None:
    fields = _clean_fields("CLAIM_FORM")
    fields["amount_claimed"] = None
    _seed_doc(conn, "CF-2", extraction={"self_confidence": 0.95, "fields": fields})
    row = store.get_extraction(conn, "CF-2")
    doc = store.get_document(conn, "CF-2")
    result = route.route_document(row, doc, threshold=0.75)
    assert result.decision == "review"
    assert result.merged_confidence == route.CAP_MISSING_REQUIRED
    assert result.merged_confidence < 0.95  # rules cap, never raise
    assert "missing_required:amount_claimed" in result.degrade_reasons


def test_required_field_detection_is_per_doc_type(conn) -> None:
    fields = _clean_fields("DIAGNOSIS_SUMMARY")
    fields["mrn"] = None
    _seed_doc(conn, "DS-1", doc_type="DIAGNOSIS_SUMMARY",
              extraction={"fields": fields})
    row = store.get_extraction(conn, "DS-1")
    doc = store.get_document(conn, "DS-1")
    result = route.route_document(row, doc, threshold=0.75)
    assert "missing_required:mrn" in result.degrade_reasons

    # mrn is NOT a required field for CLAIM_FORM — a null there is not flagged
    cf_fields = _clean_fields("CLAIM_FORM")
    cf_fields["mrn"] = None
    _seed_doc(conn, "CF-X", extraction={"fields": cf_fields})
    result_cf = route.route_document(
        store.get_extraction(conn, "CF-X"), store.get_document(conn, "CF-X"),
        threshold=0.75,
    )
    assert not any("mrn" in reason for reason in result_cf.degrade_reasons)


def test_schema_error_forces_review_despite_high_self_confidence(conn) -> None:
    _seed_doc(
        conn, "CF-3",
        extraction={
            "status": "schema_error",
            "self_confidence": 0.99,
            "fields": {},
            "extraction_error_reason": "schema: bad doc_type",
        },
    )
    row = store.get_extraction(conn, "CF-3")
    doc = store.get_document(conn, "CF-3")
    result = route.route_document(row, doc, threshold=0.1)  # tiny threshold still reviews
    assert result.decision == "review"
    assert result.merged_confidence == 0.0
    assert "schema_error" in result.degrade_reasons


def test_parse_error_doc_forces_review(conn) -> None:
    _seed_doc(
        conn, "CF-4", parse_status="parse_error",
        extraction={"status": "skipped", "self_confidence": None, "fields": {}},
    )
    row = store.get_extraction(conn, "CF-4")
    doc = store.get_document(conn, "CF-4")
    result = route.route_document(row, doc, threshold=0.0)
    assert result.decision == "review"
    assert "parse_error" in result.degrade_reasons


def test_parse_error_without_extraction_row_forces_review(conn) -> None:
    _seed_doc(conn, "CF-5", parse_status="parse_error", extract=False)
    doc = store.get_document(conn, "CF-5")
    result = route.route_document(None, doc, threshold=0.0)
    assert result.decision == "review"
    assert result.merged_confidence == 0.0
    assert "parse_error" in result.degrade_reasons


def test_format_anomaly_unnormalizable_strings_flagged(conn) -> None:
    fields = _clean_fields("CLAIM_FORM")
    fields["patient_dob"] = "13/45/1999"  # normalize_date keeps the original → anomaly
    fields["amount_claimed"] = "not-a-number"  # normalize_amount keeps it → anomaly
    _seed_doc(conn, "CF-6", extraction={"fields": fields})
    row = store.get_extraction(conn, "CF-6")
    doc = store.get_document(conn, "CF-6")
    result = route.route_document(row, doc, threshold=0.75)
    assert "format_anomaly:patient_dob" in result.degrade_reasons
    assert "format_anomaly:amount_claimed" in result.degrade_reasons
    assert result.merged_confidence == route.CAP_FORMAT_ANOMALY


def test_iso_dates_and_float_amounts_are_not_anomalies(conn) -> None:
    _seed_doc(conn, "CF-7")  # clean fields: ISO dates, float amount
    row = store.get_extraction(conn, "CF-7")
    doc = store.get_document(conn, "CF-7")
    result = route.route_document(row, doc, threshold=0.75)
    assert result.degrade_reasons == []
    assert result.decision == "auto_pass"


def test_redaction_tokens_are_not_format_anomalies(conn) -> None:
    fields = _clean_fields("CLAIM_FORM")
    fields["patient_dob"] = "[DOB]"  # kept verbatim by design — legitimate value
    _seed_doc(conn, "CF-8", extraction={"fields": fields})
    row = store.get_extraction(conn, "CF-8")
    doc = store.get_document(conn, "CF-8")
    result = route.route_document(row, doc, threshold=0.75)
    assert not any(r.startswith("format_anomaly") for r in result.degrade_reasons)


def test_scanned_doc_gets_ocr_degrade_cap(conn) -> None:
    _seed_doc(conn, "CF-9", is_scanned=True)
    row = store.get_extraction(conn, "CF-9")
    doc = store.get_document(conn, "CF-9")
    result = route.route_document(row, doc, threshold=0.75)
    assert "scanned_ocr_low_quality" in result.degrade_reasons
    assert result.merged_confidence <= route.CAP_SCANNED_OCR
    assert result.decision == "review"  # 0.7 cap < 0.75 default threshold


def test_cross_field_contradiction_flagged(conn) -> None:
    fields = _clean_fields("MEDICAL_RECEIPT")
    fields["service_date_from"] = "2026-01-05"
    fields["service_date_to"] = "2026-01-02"  # inverted range
    fields["line_items"] = [
        {"description": "ECG", "qty": 2, "unit_price": 10.0, "line_total": 99.0}
    ]
    _seed_doc(conn, "MR-1", doc_type="MEDICAL_RECEIPT", extraction={"fields": fields})
    row = store.get_extraction(conn, "MR-1")
    doc = store.get_document(conn, "MR-1")
    result = route.route_document(row, doc, threshold=0.75)
    assert "contradiction:service_date_range" in result.degrade_reasons
    assert "contradiction:line_items[0].line_total" in result.degrade_reasons
    assert result.merged_confidence == route.CAP_CONTRADICTION


# --- runner: persistence, review queue, idempotency ------------------------------------


def test_runner_persists_routing_and_creates_review_items(conn) -> None:
    _seed_doc(conn, "CF-A", extraction={"self_confidence": 0.95})  # auto_pass
    _seed_doc(conn, "CF-B", extraction={"self_confidence": 0.5})   # low_confidence review
    _seed_doc(
        conn, "CF-C",
        extraction={"status": "schema_error", "self_confidence": None, "fields": {}},
    )
    _seed_doc(conn, "CF-D", parse_status="parse_error", extract=False)  # no extraction

    summary = route.run_route(conn, threshold=0.75)
    assert summary["processed"] == 3
    assert summary["auto_pass"] == 1
    assert summary["review"] == 2
    assert summary["review_items_created"] == 3  # CF-B, CF-C, CF-D
    assert summary["parse_error_without_extraction"] == 1

    cf_b = store.get_extraction(conn, "CF-B")
    assert cf_b["route_decision"] == "review"
    assert cf_b["merged_confidence"] == 0.5
    item = store.get_review_item(conn, "CF-B")
    assert item is not None and item["reason"] == "low_confidence"
    assert item["status"] == "pending"
    cf_d = store.get_review_item(conn, "CF-D")
    assert cf_d is not None and cf_d["reason"] == "parse_error"
    assert store.get_extraction(conn, "CF-A")["route_decision"] == "auto_pass"


def test_runner_is_idempotent(conn) -> None:
    _seed_doc(conn, "CF-A", extraction={"self_confidence": 0.95})
    _seed_doc(conn, "CF-B", extraction={"self_confidence": 0.5})
    _seed_doc(conn, "CF-D", parse_status="parse_error", extract=False)

    first = route.run_route(conn, threshold=0.75)
    assert first["processed"] == 2
    second = route.run_route(conn, threshold=0.75)
    assert second["processed"] == 0
    assert second["review_items_created"] == 0
    # queue rows are not duplicated by the re-run
    rows, total = store.list_review_items(conn, limit=100)
    assert total == 2
    assert len(rows) == 2


def test_runner_review_reason_joins_degrade_reasons(conn) -> None:
    fields = _clean_fields("CLAIM_FORM")
    fields["provider_name"] = None
    _seed_doc(conn, "CF-E", extraction={"self_confidence": 0.9, "fields": fields})
    route.run_route(conn, threshold=0.75)
    item = store.get_review_item(conn, "CF-E")
    assert item is not None
    assert item["reason"] == "missing_required:provider_name"
