"""M5 eval-framework tests (DESIGN.md §4.9) — tiny hand-built fixture DB, no network.

Covers: value comparison incl. null handling, token-aware gold mapping, F1
aggregation, confusion matrix, miss/catch rates, threshold-sweep determinism,
the zero-leak counter (+ the ``--check-zero-leak`` exit gate) and the report
writers. Fixture documents are CLAIM_FORM only; every expected number below is
hand-computed from the fixture design (see ``_build_fixture``).
"""

from __future__ import annotations

import json

import pytest

from docintell import store
from eval import metrics
from eval.run_eval import compute_report, main, write_reports

# --- unit: value comparison ---------------------------------------------------------


def test_compare_field_null_handling():
    # null-vs-null is NOT correct — it is skipped (excluded from P/R/F1).
    assert metrics.compare_field("claim_id", None, None) == "skip"
    # one-sided null is a mismatch (counts in the respective denominator).
    assert metrics.compare_field("claim_id", "CLM-1", None) == "mismatch"
    assert metrics.compare_field("claim_id", None, "CLM-1") == "mismatch"


def test_compare_field_per_type_matching():
    # dates: ISO equality
    assert metrics.compare_field("claim_date", "2026-01-03", "2026-01-03") == "match"
    assert metrics.compare_field("claim_date", "2026-01-03", "2026-01-04") == "mismatch"
    # amounts: float tolerance 0.01
    assert metrics.compare_field("amount_claimed", 100.50, 100.505) == "match"
    assert metrics.compare_field("amount_claimed", 100.50, 100.52) == "mismatch"
    # codes: casefold
    assert metrics.compare_field("diagnosis_code", "l30.9", "L30.9") == "match"
    assert metrics.compare_field("diagnosis_codes", ["l30.9"], ["L30.9"]) == "match"
    assert (
        metrics.compare_field("diagnosis_codes", ["L30.9", "R51.9"], ["R51.9", "L30.9"])
        == "match"
    )
    # names / strings: casefold + trim
    assert metrics.compare_field("patient_name", "Alice Nguyen", " alice nguyen ") == "match"
    assert metrics.compare_field("provider_name", "Willow Clinic", "Other Clinic") == "mismatch"


def test_compare_line_items_unordered_with_tolerance():
    a = [
        {"description": "ECG", "qty": 1, "unit_price": 82.71, "line_total": 82.71},
        {"description": "Blood panel", "qty": 2, "unit_price": 10.0, "line_total": 20.0},
    ]
    b = [  # reordered, unit_price within tolerance
        {"description": "blood panel", "qty": 2, "unit_price": 10.005, "line_total": 20.0},
        {"description": "ecg", "qty": 1, "unit_price": 82.71, "line_total": 82.71},
    ]
    assert metrics.compare_values("line_items", a, b)
    c = [dict(a[0])]  # missing one item
    assert not metrics.compare_values("line_items", a, c)


# --- unit: token-aware expected mapping ----------------------------------------------


def test_build_eval_expected_token_mapping():
    registry = [
        ("NAME", "Alice Nguyen"),
        ("DOB", "Apr 2, 1990"),  # anomaly-rendered DOB in the registry
        ("PHONE", "555-1234"),
        ("ID_NO", "POL-123456"),
    ]
    expected = {
        "claim_id": "CLM-1",
        "policy_number": "POL-123456",
        "patient_name": "Alice Nguyen",
        "patient_dob": "1990-04-02",
        "provider_name": "Willow Clinic",
        "procedure_description": "Exam; call 555-1234 for follow-up.",
        "amount_claimed": 100.5,
    }
    out = metrics.build_eval_expected(expected, registry)
    assert out["policy_number"] == "[ID-NO]"
    assert out["patient_name"] == "[NAME]"
    assert out["patient_dob"] == "[DOB]"  # anomaly-rendered registry DOB still maps
    assert out["procedure_description"] == "Exam; call [PHONE] for follow-up."
    assert out["claim_id"] == "CLM-1"  # non-PII untouched
    assert out["provider_name"] == "Willow Clinic"
    assert out["amount_claimed"] == 100.5


def test_build_eval_expected_unregistered_pii_kept():
    # Field NOT registered (e.g. missing_required doc) keeps its raw expected value.
    out = metrics.build_eval_expected({"patient_name": "Zqx Wrt"}, [])
    assert out["patient_name"] == "Zqx Wrt"


# --- unit: aggregation ------------------------------------------------------------------


def _field_entry(matched=0, exp=0, ext=0):
    return {"matched": matched, "expected_nonnull": exp, "extracted_nonnull": ext}


def test_extraction_metrics_f1_and_null_handling():
    # doc A: fully extracted, all match. doc B: NO extraction → its expected
    # non-nulls still count in the recall denominator (end-to-end recall),
    # nothing in precision.
    results = [
        {"doc_type": "CLAIM_FORM", "fields": {"claim_id": _field_entry(1, 1, 1)}},
        {"doc_type": "CLAIM_FORM", "fields": {"claim_id": _field_entry(0, 1, 0)}},
    ]
    out = metrics.extraction_metrics(results)
    stats = out["by_type"]["CLAIM_FORM"]
    assert stats["matched"] == 1
    assert stats["expected_nonnull"] == 2  # null-extraction doc in recall denominator
    assert stats["extracted_nonnull"] == 1
    assert stats["precision"] == pytest.approx(1.0)
    assert stats["recall"] == pytest.approx(0.5)
    assert stats["f1"] == pytest.approx(2 / 3)
    assert out["overall_micro"]["f1"] == pytest.approx(2 / 3)
    assert out["weighted_overall_f1"] == pytest.approx(2 / 3)


def test_classification_metrics_confusion_and_accuracy():
    results = [
        {"gold_doc_type": "CLAIM_FORM", "extracted_doc_type": "CLAIM_FORM"},
        {"gold_doc_type": "CLAIM_FORM", "extracted_doc_type": "MEDICAL_RECEIPT"},
        {"gold_doc_type": "CLAIM_FORM", "extracted_doc_type": None},  # schema_error → error
        {"gold_doc_type": "MEDICAL_RECEIPT", "extracted_doc_type": "MEDICAL_RECEIPT"},
    ]
    out = metrics.classification_metrics(results)
    assert out["accuracy"] == pytest.approx(0.5)  # docs 1 + 4 correct of 4
    m = out["confusion_matrix"]
    assert m["CLAIM_FORM"]["CLAIM_FORM"] == 1
    assert m["CLAIM_FORM"]["MEDICAL_RECEIPT"] == 1
    assert m["CLAIM_FORM"]["none"] == 1
    assert m["MEDICAL_RECEIPT"]["MEDICAL_RECEIPT"] == 1
    assert m["DIAGNOSIS_SUMMARY"]["CLAIM_FORM"] == 0


def test_routing_metrics_miss_and_catch():
    doc_routing = [
        {"doc_id": "a", "decision": "auto_pass", "has_comparable_extraction": True,
         "has_field_error": False},
        {"doc_id": "b", "decision": "auto_pass", "has_comparable_extraction": True,
         "has_field_error": True},  # miss
        {"doc_id": "c", "decision": "review", "has_comparable_extraction": True,
         "has_field_error": True},  # catch
        {"doc_id": "d", "decision": "review", "has_comparable_extraction": True,
         "has_field_error": False},
        {"doc_id": "e", "decision": "review", "has_comparable_extraction": False,
         "has_field_error": False},  # forced
    ]
    out = metrics.routing_metrics(doc_routing)
    assert out["auto_pass_rate"] == pytest.approx(0.4)
    assert out["review_rate"] == pytest.approx(0.6)
    assert out["miss_rate"] == pytest.approx(0.5)  # 1 of 2 auto-pass docs has an error
    assert out["catch_rate"] == pytest.approx(0.5)  # 1 of 2 comparable review docs
    assert out["forced_review_docs"] == 1
    assert out["miss_doc_ids"] == ["b"]


def test_zero_leak_counter():
    payload_logs = {
        "doc-a": {
            "leak_violations": [],
            "attempts": [{"request": {"messages": [{"content": "[NAME]"}]}}],
        },
        "doc-b": {
            "leak_violations": [{"span_type": "NAME", "value": "Alice Nguyen"}],
            "attempts": [{"request": {"messages": [{"content": "Patient Alice Nguyen"}]}}],
        },
        "doc-c": None,  # no payload log → not checked
    }
    registry = {"doc-b": [("NAME", "Alice Nguyen")], "doc-a": [("NAME", "Alice Nguyen")]}
    out = metrics.zero_leak_metrics(payload_logs, registry)
    assert out["leaks_found"] == 1
    assert out["verdict"] == "FAIL"
    assert out["offending_docs"] == [{"doc_id": "doc-b", "span_types": ["NAME"], "count": 1}]
    assert out["payload_recheck_leak_docs"] == 1  # independent re-check agrees
    assert out["docs_checked"] == 2


# --- fixture DB + end-to-end compute_report --------------------------------------------


def _payload_log(n_attempts: int = 1, leaks: list | None = None) -> str:
    return json.dumps(
        {
            "leak_violations": leaks or [],
            "attempts": [
                {
                    "attempt": i,
                    "request": {
                        "messages": [
                            {
                                "role": "user",
                                "content": "Patient: [NAME] DOB: [DOB] Policy: [ID-NO]",
                            }
                        ]
                    },
                }
                for i in range(1, n_attempts + 1)
            ],
        }
    )


def _build_fixture(tmp_path):
    """5 CLAIM_FORM gold docs covering: perfect, schema_error, parse_error,
    auto-passed-with-error, caught-in-review. Hand-computed expectations below."""
    db_path = tmp_path / "eval_fixture.db"
    conn = store.init_db(db_path)

    gold = {
        # doc_id: (expected_fields, registry [(span, value)])
        "CF-900001": (
            {
                "claim_id": "CLM-1",
                "policy_number": "POL-123456",
                "patient_name": "Alice Nguyen",
                "patient_dob": "1990-04-02",
                "claim_date": "2026-01-03",
                "provider_name": "Willow Clinic",
                "diagnosis_codes": ["L30.9"],
                "procedure_description": "Exam; call 555-1234 for follow-up.",
                "amount_claimed": 100.5,
            },
            [
                ("NAME", "Alice Nguyen"),
                ("DOB", "1990-04-02"),
                ("PHONE", "555-1234"),
                ("ID_NO", "POL-123456"),
            ],
        ),
        "CF-900002": (
            {
                "claim_id": "CLM-2",
                "policy_number": "POL-222222",
                "patient_name": "Bob Smith",
                "patient_dob": "1985-05-06",
                "claim_date": "2026-01-04",
                "provider_name": "Cedar Point",
                "diagnosis_codes": ["R51.9"],
                "procedure_description": "Exam only.",
                "amount_claimed": 200.0,
            },
            [("NAME", "Bob Smith"), ("DOB", "1985-05-06")],
        ),
        "CF-900003": (
            {
                "claim_id": "CLM-3",
                "policy_number": "POL-333333",
                "patient_name": "Carol Jones",
                "patient_dob": "1970-07-08",
                "claim_date": "2026-01-05",
                "provider_name": "Lakeview",
                "diagnosis_codes": ["K29.7"],
                "procedure_description": "Exam only.",
                "amount_claimed": 300.0,
            },
            [("NAME", "Carol Jones")],
        ),
        "CF-900004": (
            {
                "claim_id": "CLM-4",
                "policy_number": "POL-444444",
                "patient_name": "Dan Lee",
                "patient_dob": "1960-09-10",
                "claim_date": "2026-01-06",
                "provider_name": "River Hospital",
                "diagnosis_codes": ["J45.909"],
                "procedure_description": "Exam only.",
                "amount_claimed": 400.0,
            },
            [("NAME", "Dan Lee"), ("DOB", "1960-09-10"), ("ID_NO", "POL-444444")],
        ),
        "CF-900005": (
            {
                "claim_id": "CLM-5",
                "policy_number": "POL-555555",
                "patient_name": "Erin Fox",
                "patient_dob": "1992-03-04",
                "claim_date": "2026-01-05",
                "provider_name": "North Clinic",
                "diagnosis_codes": ["E11.9"],
                "procedure_description": "Exam only.",
                "amount_claimed": 200.0,
            },
            [("NAME", "Erin Fox"), ("DOB", "1992-03-04")],
        ),
    }

    def extracted_fields(doc_id: str) -> dict:
        exp, _ = gold[doc_id]
        fields = dict(exp)
        # PII fields come back as redaction tokens (what the extractor saw).
        fields["policy_number"] = "[ID-NO]"
        fields["patient_name"] = "[NAME]"
        fields["patient_dob"] = "[DOB]"
        if doc_id == "CF-900001":
            fields["procedure_description"] = "Exam; call [PHONE] for follow-up."
            fields["diagnosis_codes"] = ["l30.9"]  # lowercase → normalization path
        if doc_id == "CF-900004":
            fields["claim_id"] = "CLM-WRONG"  # the injected field error
        if doc_id == "CF-900005":
            fields["amount_claimed"] = 999.99  # the injected field error
        return fields

    confidences = {"CF-900001": 0.95, "CF-900004": 0.85, "CF-900005": 0.65}
    parse_statuses = {"CF-900003": "parse_error"}

    for doc_id, (expected, registry) in gold.items():
        parse_status = parse_statuses.get(doc_id, "parsed")
        store.insert_document(
            conn, doc_id, f"{doc_id}.pdf", parse_status=parse_status, is_scanned=False
        )
        store.insert_pii_registry_many(
            conn, [(doc_id, span, value, "test") for span, value in registry]
        )
        if parse_status == "parsed":
            raw = (
                f"Claim ID: {expected['claim_id']}\n"
                f"Patient Name: {expected['patient_name']}\n"
                f"Date of Birth: {expected['patient_dob']}\n"
            )
            if doc_id == "CF-900001":
                raw += (
                    "Policy Number: POL-123456\n"
                    "Procedure: Exam; call 555-1234 for follow-up.\n"
                    "Office: 555-9999\n"  # rule hit NOT in the registry → over-redaction data
                )
            redacted = raw  # tokens baked in below per doc
            if doc_id == "CF-900001":
                redacted = (
                    "Claim ID: CLM-1\nPatient Name: [NAME]\nDate of Birth: [DOB]\n"
                    "Policy Number: [ID-NO]\nProcedure: Exam; call [PHONE] for follow-up.\n"
                    "Office: [PHONE]\n"
                )
            else:
                redacted = (
                    f"Claim ID: {expected['claim_id']}\n"
                    "Patient Name: [NAME]\nDate of Birth: [DOB]\n"
                )
            store.upsert_doc_text(conn, doc_id, raw, redacted, "{}")

        if doc_id == "CF-900003":
            continue  # parse_error → never parsed, no doc_text, no extraction
        if doc_id == "CF-900002":
            store.upsert_extraction(
                conn,
                doc_id,
                fields_json="{}",
                self_confidence=None,
                llm_payload_log=_payload_log(n_attempts=3),
                status="schema_error",
                extraction_error_reason="schema: fixture",
            )
            continue
        store.upsert_extraction(
            conn,
            doc_id,
            doc_type="CLAIM_FORM",
            fields_json=json.dumps(extracted_fields(doc_id)),
            summary="fixture",
            self_confidence=confidences[doc_id],
            llm_payload_log=_payload_log(),
            status="extracted",
        )
    conn.close()

    # gold dir fixture (goldset requires all three type files)
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    (gold_dir / "CLAIM_FORM.json").write_text(
        json.dumps(
            [
                {
                    "doc_id": doc_id,
                    "doc_type": "CLAIM_FORM",
                    "scanned": False,
                    "file": f"{doc_id}.pdf",
                    "edge_cases": [],
                    "expected_fields": expected,
                }
                for doc_id, (expected, _registry) in gold.items()
            ]
        )
    )
    (gold_dir / "MEDICAL_RECEIPT.json").write_text("[]")
    (gold_dir / "DIAGNOSIS_SUMMARY.json").write_text("[]")
    return db_path, gold_dir


@pytest.fixture()
def fixture_db(tmp_path):
    db_path, gold_dir = _build_fixture(tmp_path)
    return db_path, gold_dir


def _report(fixture_db, **kwargs):
    db_path, gold_dir = fixture_db
    conn = store.init_db(db_path)
    try:
        return compute_report(conn, gold_dir=gold_dir, **kwargs)
    finally:
        conn.close()


def test_compute_report_fixture_hand_computed_numbers(fixture_db):
    report = _report(fixture_db)
    assert report["gold_total"] == 5

    ext = report["extraction"]["by_type"]["CLAIM_FORM"]
    # Hand-computed: matched=24, expected_nonnull=45, extracted_nonnull=27
    # (9 fields × 5 docs expected; docs 1/4/5 extracted; doc 4 claim_id and
    # doc 5 amount_claimed wrong).
    assert ext["matched"] == 24
    assert ext["expected_nonnull"] == 45
    assert ext["extracted_nonnull"] == 27
    assert ext["precision"] == pytest.approx(24 / 27)
    assert ext["recall"] == pytest.approx(24 / 45)
    assert ext["f1"] == pytest.approx(2 / 3)
    per_field = report["extraction"]["per_field"]["CLAIM_FORM"]
    assert per_field["claim_id"]["f1"] == pytest.approx(0.5)  # 2 of (3 ext, 5 exp)
    assert per_field["patient_name"]["f1"] == pytest.approx(0.75)  # tokens all match

    cls = report["classification"]
    assert cls["accuracy"] == pytest.approx(0.6)  # docs 1/4/5 correct; 2/3 errors
    assert cls["confusion_matrix"]["CLAIM_FORM"]["none"] == 2

    pii_report = report["pii"]
    recall = pii_report["redaction_recall"]
    # 12 registry rows; CF-900003 (no doc_text) is not assessable → 11 assessed,
    # all 11 redacted → recall 1.0.
    assert recall["registry_rows_assessed"] == 11
    assert recall["redacted"] == 11
    assert recall["recall"] == pytest.approx(1.0)
    assert recall["docs_without_text"] == 1
    assert recall["rows_without_text"] == 1
    # Rule hits recomputed from raw_text (CF-900003 has no doc_text → skipped):
    # CF-900001: DOB + POL-123456 + 555-1234 + 555-9999 = 4 (555-9999 unmatched);
    # CF-900002: "Bob Smith" (name pool) + DOB = 2; CF-900004/5: DOB each = 2.
    # → 8 hits, 1 unmatched.
    over = pii_report["over_redaction"]
    assert over["rule_hits_total"] == 8
    assert over["unmatched"] == 1
    assert over["over_redaction_rate"] == pytest.approx(0.125)
    assert pii_report["zero_leak"]["leaks_found"] == 0
    assert pii_report["zero_leak"]["verdict"] == "PASS"

    routing = report["routing"]
    # confidences 0.95 / 0.85 / 0.65 → at 0.75: docs 1+4 auto-pass, 5+2+3 review.
    assert routing["auto_pass"] == 2
    assert routing["review"] == 3
    assert routing["miss_rate"] == pytest.approx(0.5)  # doc 4 auto-passed with error
    assert routing["catch_rate"] == pytest.approx(1.0)  # doc 5 caught, has error
    assert routing["forced_review_docs"] == 2  # schema_error + parse_error

    rob = report["robustness"]
    assert rob["schema_error_count"] == 1
    assert rob["parse_error_count"] == 1
    assert rob["retries"]["retries_total"] == 2  # schema_error doc: 3 attempts
    assert rob["retries"]["docs_with_retries"] == 1


def test_threshold_sweep_determinism_and_values(fixture_db):
    sweep = _report(fixture_db)["routing"]["threshold_sweep"]
    by_t = {row["threshold"]: row for row in sweep}
    # confidences: doc1 0.95, doc4 0.85, doc5 0.65; docs 2/3 forced review.
    assert by_t[0.60]["auto_pass"] == 3
    assert by_t[0.60]["miss_rate"] == pytest.approx(2 / 3)
    assert by_t[0.70]["auto_pass"] == 2
    assert by_t[0.70]["miss_rate"] == pytest.approx(0.5)
    assert by_t[0.90]["auto_pass"] == 1  # only doc1 (0.95) clears 0.90
    assert by_t[0.90]["miss_rate"] == pytest.approx(0.0)
    # Determinism: same DB state → identical sweep, twice.
    again = _report(fixture_db)["routing"]["threshold_sweep"]
    assert sweep == again


def test_check_zero_leak_exit_codes(fixture_db, tmp_path, capsys):
    db_path, gold_dir = fixture_db
    # Clean fixture → exit 0.
    assert main(
        ["--db", str(db_path), "--gold-dir", str(gold_dir), "--check-zero-leak", "--no-write"]
    ) == 0
    # Inject a leak violation into one payload log → exit 1.
    conn = store.init_db(db_path)
    row = conn.execute(
        "SELECT id FROM extractions WHERE doc_id = 'CF-900001'"
    ).fetchone()
    leaky = json.loads(
        conn.execute("SELECT llm_payload_log FROM extractions WHERE doc_id = 'CF-900001'")
        .fetchone()[0]
    )
    leaky["leak_violations"] = [{"span_type": "NAME", "value": "Alice Nguyen"}]
    conn.execute(
        "UPDATE extractions SET llm_payload_log = ? WHERE id = ?",
        (json.dumps(leaky), row["id"]),
    )
    conn.commit()
    conn.close()
    assert main(
        ["--db", str(db_path), "--gold-dir", str(gold_dir), "--check-zero-leak", "--no-write"]
    ) == 1
    captured = capsys.readouterr()
    assert "ZERO-LEAK CHECK FAILED" in captured.err


def test_report_writers_produce_valid_json_and_md(fixture_db, tmp_path):
    report = _report(fixture_db)
    md_path, json_path = write_reports(report, tmp_path / "reports")
    assert json_path.exists() and md_path.exists()
    loaded = json.loads(json_path.read_text())
    assert loaded["gold_total"] == 5
    assert loaded["pii"]["zero_leak"]["verdict"] == "PASS"
    md = md_path.read_text()
    for heading in (
        "# Doc Intelligence Lite — Evaluation Report (M5)",
        "## Extraction",
        "## Classification",
        "## PII",
        "## Routing",
        "## Robustness",
        "## Honest caveats",
    ):
        assert heading in md
    assert "OCR" in md  # scanned-docs caveat present
