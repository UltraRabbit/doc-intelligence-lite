"""Tests for the web review queue (DESIGN.md §4.8, M4).

fastapi TestClient against a tmp_path SQLite fixture — in-process, no network,
no LLM endpoint. Seeds a routed review item plus a ``parse_error`` doc without
extraction, and asserts the privacy contract: ``raw_text`` never appears in any
API response (only ``redacted_text`` is served).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docintell import store
from web.app import create_app

RAW_MARKER = "RAW-SECRET-VALUE-555-0123"
REDACTED_MARKER = "Patient [NAME] at [PROVIDER]; policy [ID-NO]"


@pytest.fixture
def conn(tmp_path: Path):
    connection = store.init_db(tmp_path / "web.db")
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def client(conn: object, tmp_path: Path) -> TestClient:
    # Seed: one parsed+extracted doc routed to review (low confidence),
    # one parse_error doc with NO extraction row.
    store.insert_document(
        conn, "CF-900001", "data/docs/CF-900001.pdf",  # type: ignore[arg-type]
        doc_type="CLAIM_FORM", parse_status="parsed",
    )
    store.upsert_doc_text(
        conn, "CF-900001",
        raw_text=f"Patient Jane Smith; policy 8837261. {RAW_MARKER}",
        redacted_text=REDACTED_MARKER,
        redaction_report_json="{}",
    )
    fields = {
        "claim_id": "CLM-900001",
        "policy_number": "[ID-NO]",
        "patient_name": "[NAME]",
        "patient_dob": "1980-01-01",
        "claim_date": "2026-01-01",
        "provider_name": "[PROVIDER]",
        "diagnosis_codes": ["Z00.00"],
        "procedure_description": "Annual physical.",
        "amount_claimed": 100.0,
    }
    store.upsert_extraction(
        conn, "CF-900001",
        doc_type="CLAIM_FORM",
        fields_json=json.dumps(fields),
        summary="Claim form for a redacted patient.",
        self_confidence=0.5,
        merged_confidence=0.5,
        route_decision="review",
        degrade_reasons_json="[]",
        status="extracted",
    )
    store.ensure_review_item(conn, "CF-900001", "low_confidence")

    store.insert_document(
        conn, "CF-900002", "data/docs/CF-900002.pdf",  # type: ignore[arg-type]
        parse_status="parse_error", is_scanned=True,
    )
    store.ensure_review_item(conn, "CF-900002", "parse_error")

    app = create_app(db_path=tmp_path / "web.db")
    return TestClient(app)


# --- page + queue --------------------------------------------------------------------


def test_index_page_served(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Review Queue" in resp.text


def test_queue_lists_items_with_context(client: TestClient) -> None:
    resp = client.get("/api/queue")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2
    by_doc = {item["doc_id"]: item for item in data["items"]}
    assert by_doc["CF-900001"]["status"] == "pending"
    assert by_doc["CF-900001"]["doc_type"] == "CLAIM_FORM"
    assert by_doc["CF-900001"]["merged_confidence"] == 0.5
    assert by_doc["CF-900002"]["reason"] == "parse_error"


def test_queue_filters(client: TestClient) -> None:
    by_reason = client.get("/api/queue", params={"reason": "parse_error"}).json()
    assert [item["doc_id"] for item in by_reason["items"]] == ["CF-900002"]
    by_type = client.get("/api/queue", params={"doc_type": "CLAIM_FORM"}).json()
    assert [item["doc_id"] for item in by_type["items"]] == ["CF-900001"]
    pending = client.get("/api/queue", params={"status": "pending"}).json()
    assert pending["total"] == 2


def test_stats_counts(client: TestClient) -> None:
    data = client.get("/api/stats").json()
    assert data["pending"] == 2
    assert data["total"] == 2


# --- detail + privacy contract ----------------------------------------------------------


def test_detail_serves_redacted_text_and_extraction(client: TestClient) -> None:
    data = client.get("/api/documents/CF-900001").json()
    assert data["redacted_text"] == REDACTED_MARKER
    assert data["extraction"]["status"] == "extracted"
    assert data["extraction"]["merged_confidence"] == 0.5
    assert data["extraction"]["fields"]["claim_id"] == "CLM-900001"
    assert data["review_item"]["status"] == "pending"
    assert data["feedback"] == []


def test_detail_for_parse_error_doc_without_extraction(client: TestClient) -> None:
    data = client.get("/api/documents/CF-900002").json()
    assert data["extraction"] is None
    assert data["review_item"]["reason"] == "parse_error"


def test_raw_text_never_appears_in_any_response(client: TestClient) -> None:
    responses = [
        client.get("/").text,
        client.get("/api/queue").text,
        client.get("/api/stats").text,
        client.get("/api/documents/CF-900001").text,
        client.get("/api/documents/CF-900002").text,
        client.post("/api/review/CF-900001/approve").text,
    ]
    for body in responses:
        assert RAW_MARKER not in body
        assert "Jane Smith" not in body
        assert "8837261" not in body


def test_unknown_doc_404s(client: TestClient) -> None:
    assert client.get("/api/documents/NOPE-1").status_code == 404
    assert client.post("/api/review/NOPE-1/approve").status_code == 404
    assert client.post("/api/review/NOPE-1/reject").status_code == 404
    assert client.post("/api/review/NOPE-1/correct", json={"fields": {}}).status_code == 404


# --- review write-back flows --------------------------------------------------------------


def test_approve_flow_updates_review_item(conn, client: TestClient) -> None:
    resp = client.post("/api/review/CF-900001/approve")
    assert resp.status_code == 200
    assert resp.json()["status"] == "approved"
    item = store.get_review_item(conn, "CF-900001")  # type: ignore[arg-type]
    assert item["status"] == "approved"
    assert item["resolved_at"] is not None
    # a second approve on a resolved item is a conflict, not a silent no-op
    assert client.post("/api/review/CF-900001/approve").status_code == 409


def test_reject_flow(conn, client: TestClient) -> None:
    resp = client.post("/api/review/CF-900002/reject")
    assert resp.status_code == 200
    item = store.get_review_item(conn, "CF-900002")  # type: ignore[arg-type]
    assert item["status"] == "rejected"


def test_correct_flow_merges_fields_and_writes_feedback(conn, client: TestClient) -> None:
    resp = client.post(
        "/api/review/CF-900001/correct",
        json={"fields": {"patient_name": "Jordan Lee", "amount_claimed": 150.0},
              "note": "fixed DOB typo"},
    )
    assert resp.status_code == 200
    assert resp.json()["corrected_fields"] == ["patient_name", "amount_claimed"]

    # fields_json merged over the existing values (untouched fields preserved)
    extraction = store.get_extraction(conn, "CF-900001")  # type: ignore[arg-type]
    fields = json.loads(extraction["fields_json"])
    assert fields["patient_name"] == "Jordan Lee"
    assert fields["amount_claimed"] == 150.0
    assert fields["claim_id"] == "CLM-900001"  # untouched

    # feedback rows: one per corrected field, source='review'
    feedback = store.get_feedback_for_doc(conn, "CF-900001")  # type: ignore[arg-type]
    assert [(f["field"], json.loads(f["corrected_value_json"]), f["source"])
            for f in feedback] == [
        ("patient_name", "Jordan Lee", "review"),
        ("amount_claimed", 150.0, "review"),
    ]

    item = store.get_review_item(conn, "CF-900001")  # type: ignore[arg-type]
    assert item["status"] == "corrected"
    assert item["reviewer_note"] == "fixed DOB typo"

    # the corrected value is visible through the detail API
    detail = client.get("/api/documents/CF-900001").json()
    assert detail["extraction"]["fields"]["patient_name"] == "Jordan Lee"
    assert detail["feedback"][0]["field"] == "patient_name"


def test_correct_on_doc_without_extraction_conflicts(client: TestClient) -> None:
    resp = client.post("/api/review/CF-900002/correct", json={"fields": {"a": 1}})
    assert resp.status_code == 409


def test_resolve_on_doc_not_in_queue_404s(client: TestClient, conn) -> None:
    store.insert_document(conn, "CF-900003", "data/docs/CF-900003.pdf")  # type: ignore[arg-type]
    assert client.post("/api/review/CF-900003/approve").status_code == 404
