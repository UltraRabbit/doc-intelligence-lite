"""M3 extraction tests (DESIGN.md §4.6): mock-LLM end-to-end on a tiny datagen
dataset — valid extraction + normalization, retry on invalid JSON (error info in
the retry prompt), schema_error after 3 attempts, prose/fence tolerance, the
zero-leak guard, the raw-text guard, skip paths, idempotency, CLI.

No network: every LLM interaction goes through ``MockLlmClient``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagen.generate import run_generate
from docintell import pii, store
from docintell.extract import (
    MAX_ATTEMPTS,
    RedactionNotAppliedError,
    build_extraction_prompt,
    main,
    run_extract,
    run_extraction_for_doc,
)
from docintell.ingest import run_ingest
from docintell.llm import MockLlmClient

# A valid CLAIM_FORM response with format-anomaly values that MUST be normalized
# before persistence (dates → ISO, "$4,153.04" → 4153.04, codes → uppercase).
VALID_RESPONSE = json.dumps(
    {
        "doc_type": "CLAIM_FORM",
        "fields": {
            "claim_id": "CLM-2026-00001",
            "policy_number": "[ID-NO]",
            "patient_name": "[NAME]",
            "patient_dob": "Apr 4, 1982",
            "claim_date": "27/09/2026",
            "provider_name": "Willow Creek Family Practice",
            "diagnosis_codes": ["l30.9", "r51.9"],
            "procedure_description": "Colonoscopy with biopsy.",
            "amount_claimed": "$4,153.04",
        },
        "summary": "Claim form for a redacted patient; amount claimed 4153.04.",
        "self_confidence": 0.9,
    }
)

# Valid JSON but schema-invalid: self_confidence outside [0, 1].
SCHEMA_INVALID = json.dumps(
    {"doc_type": "CLAIM_FORM", "fields": {}, "summary": "", "self_confidence": 5}
)


@pytest.fixture()
def tiny_env(tmp_path: Path):
    """Tiny deterministic datagen run, ingested (parsed + redacted), DB open."""
    out = tmp_path / "docs"
    db = tmp_path / "data" / "docintell.db"
    db.parent.mkdir(parents=True)
    manifest = run_generate(
        seed=11,
        count=3,
        anchor_date="2026-06-01",
        out_dir=out,
        db_path=db,
        gold_dir=tmp_path / "gold",
    )
    conn = store.init_db(db)
    run_ingest(conn, ocr_client=None)  # parsed docs get redacted_text in doc_text
    yield {"conn": conn, "db": db, "manifest": manifest}
    conn.close()


def _parsed_ids(conn) -> list[str]:
    return [
        r["doc_id"]
        for r in conn.execute(
            "SELECT doc_id FROM documents WHERE parse_status = 'parsed' ORDER BY doc_id"
        )
    ]


def _extraction(conn, doc_id: str):
    return store.get_extraction(conn, doc_id)


def _doc_leak_violations(conn, doc_id: str) -> list[dict]:
    """Independent recomputation of the zero-leak check for one doc (test oracle)."""
    dt = store.get_doc_text(conn, doc_id)
    registry = [
        (r["span_type"], r["value"])
        for r in store.get_pii_registry_for_doc(conn, doc_id)
    ]
    return pii.assert_no_leak(dt["redacted_text"] if dt else "", registry)


def _pii_doc_with_text(conn) -> str:
    """A parsed doc that has both doc_text and PII-registry rows."""
    return conn.execute(
        "SELECT p.doc_id FROM pii_registry p"
        " JOIN doc_text d ON d.doc_id = p.doc_id"
        " JOIN documents g ON g.doc_id = p.doc_id"
        " WHERE g.parse_status = 'parsed' ORDER BY p.doc_id"
    ).fetchone()["doc_id"]


# --- happy path ----------------------------------------------------------------------


def test_valid_response_extracted_and_normalized(tiny_env) -> None:
    conn = tiny_env["conn"]
    client = MockLlmClient(responses=[VALID_RESPONSE] * 10)
    summary = run_extract(conn, client=client)

    parsed = _parsed_ids(conn)
    assert summary["processed"] == len(parsed)
    assert summary["extracted"] == len(parsed)
    assert summary["schema_error"] == 0
    # Zero-leak guard wiring: the summary count must equal an independent
    # recomputation. NOTE: the tiny run redacts with the RULE channel only, so
    # registry values missed by the rules (the pii_in_freetext edge case) DO
    # surface as recorded violations — that is the guard doing its job (§4.5);
    # M5 reports them, the pipeline does not crash.
    expected_leaks = sum(len(_doc_leak_violations(conn, d)) for d in parsed)
    assert summary["leak_violations_total"] == expected_leaks

    for doc_id in parsed:
        row = _extraction(conn, doc_id)
        assert row is not None
        assert row["status"] == "extracted"
        assert row["doc_type"] == "CLAIM_FORM"
        assert row["extraction_error_reason"] == ""
        fields = json.loads(row["fields_json"])
        # normalization landed BEFORE persistence (§4.2 anomaly tolerance)
        assert fields["patient_dob"] == "1982-04-04"
        assert fields["claim_date"] == "2026-09-27"
        assert fields["diagnosis_codes"] == ["L30.9", "R51.9"]
        assert fields["amount_claimed"] == 4153.04
        assert row["summary"].startswith("Claim form")
        assert row["self_confidence"] == 0.9
        assert row["merged_confidence"] == 0.9  # M3: merged == self until M4
        assert row["route_decision"] is None  # M4 fills
        assert json.loads(row["degrade_reasons_json"]) == []  # M4 fills
        # payload log: attempts recorded; leak-violation records match the oracle
        log = json.loads(row["llm_payload_log"])
        assert log["leak_violations"] == _doc_leak_violations(conn, doc_id)
        assert log["attempts"][-1]["error"] is None
        assert log["attempts"][0]["request"]["messages"][0]["role"] == "system"
        # classified type written back to documents
        doc = store.get_document(conn, doc_id)
        assert doc["doc_type"] == "CLAIM_FORM"

    # one LLM call per document, prompt carried the redacted text (never raw)
    assert len(client.calls) == len(parsed)
    for doc_id in parsed:
        dt = store.get_doc_text(conn, doc_id)
        assert any(
            dt["redacted_text"] in m["content"] for c in client.calls for m in c
        )


# --- retry paths ---------------------------------------------------------------------


def test_invalid_json_retries_with_error_info(tiny_env) -> None:
    conn = tiny_env["conn"]
    doc_id = _parsed_ids(conn)[0]
    client = MockLlmClient(responses=["sorry, I cannot help with that", VALID_RESPONSE])
    outcome = run_extraction_for_doc(conn, doc_id, client)

    assert outcome.status == "extracted"
    assert outcome.attempts == 2
    assert len(client.calls) == 2
    # the retry prompt carries the failed reply + the parse error info (§4.6)
    retry_messages = client.calls[1]
    assert retry_messages[-1]["role"] == "user"
    assert "json_parse" in retry_messages[-1]["content"]
    assert "failed validation" in retry_messages[-1]["content"]
    assert retry_messages[-2]["role"] == "assistant"  # the bad reply, echoed back
    log = json.loads(_extraction(conn, doc_id)["llm_payload_log"])
    assert "json_parse" in log["attempts"][0]["error"]
    assert log["attempts"][1]["error"] is None


def test_schema_error_in_retry_prompt(tiny_env) -> None:
    conn = tiny_env["conn"]
    doc_id = _parsed_ids(conn)[0]
    client = MockLlmClient(responses=[SCHEMA_INVALID, VALID_RESPONSE])
    outcome = run_extraction_for_doc(conn, doc_id, client)
    assert outcome.status == "extracted"
    retry_prompt = client.calls[1][-1]["content"]
    assert "schema" in retry_prompt
    assert "self_confidence" in retry_prompt  # pydantic error names the field


def test_always_invalid_schema_error_after_max_attempts(tiny_env) -> None:
    conn = tiny_env["conn"]
    doc_id = _parsed_ids(conn)[0]
    client = MockLlmClient(responses=[SCHEMA_INVALID] * 10)
    outcome = run_extraction_for_doc(conn, doc_id, client)

    assert outcome.status == "schema_error"
    assert outcome.attempts == MAX_ATTEMPTS == 3
    assert len(client.calls) == 3
    row = _extraction(conn, doc_id)
    assert row["status"] == "schema_error"
    assert row["doc_type"] is None
    assert row["self_confidence"] is None
    assert "schema" in row["extraction_error_reason"]
    log = json.loads(row["llm_payload_log"])
    assert len(log["attempts"]) == 3
    assert all("schema" in a["error"] for a in log["attempts"])


def test_always_invalid_json_schema_error(tiny_env) -> None:
    conn = tiny_env["conn"]
    doc_id = _parsed_ids(conn)[0]
    client = MockLlmClient(responses=["no json at all"] * 10)
    outcome = run_extraction_for_doc(conn, doc_id, client)
    assert outcome.status == "schema_error"
    assert "json_parse" in _extraction(conn, doc_id)["extraction_error_reason"]


def test_transport_error_retried_then_schema_error(tiny_env) -> None:
    conn = tiny_env["conn"]
    doc_id = _parsed_ids(conn)[0]
    client = MockLlmClient(responses=[VALID_RESPONSE], error=RuntimeError("down"))
    outcome = run_extraction_for_doc(conn, doc_id, client)
    assert outcome.status == "schema_error"
    log = json.loads(_extraction(conn, doc_id)["llm_payload_log"])
    assert all("llm_call_failed" in a["error"] for a in log["attempts"])


# --- defensive parsing -----------------------------------------------------------------


def test_json_wrapped_in_prose_and_fences(tiny_env) -> None:
    conn = tiny_env["conn"]
    doc_id = _parsed_ids(conn)[0]
    wrapped = f"Sure! Here you go:\n```json\n{VALID_RESPONSE}\n```\nHope that helps!"
    client = MockLlmClient(responses=[wrapped])
    outcome = run_extraction_for_doc(conn, doc_id, client)
    assert outcome.status == "extracted"
    assert outcome.attempts == 1
    fields = json.loads(_extraction(conn, doc_id)["fields_json"])
    assert fields["amount_claimed"] == 4153.04


# --- zero-leak guard (§4.5) ---------------------------------------------------------------


def test_leak_guard_records_violation_without_crashing(tiny_env) -> None:
    conn = tiny_env["conn"]
    # Simulate a redaction miss: put a registered PII value back into the text
    # that M3 would feed the LLM.
    doc_id = _pii_doc_with_text(conn)
    registry = store.get_pii_registry_for_doc(conn, doc_id)
    leaked_value = registry[0]["value"]
    dt = store.get_doc_text(conn, doc_id)
    conn.execute(
        "UPDATE doc_text SET redacted_text = ? WHERE doc_id = ?",
        (f"{leaked_value}\n{dt['redacted_text']}", doc_id),
    )
    conn.commit()

    client = MockLlmClient(responses=[VALID_RESPONSE])
    summary = run_extract(conn, client=client)

    assert summary["processed"] >= 1  # pipeline did not crash
    assert summary["leak_violations_total"] >= 1
    assert any(entry["doc_id"] == doc_id for entry in summary["leak_docs"])
    row = _extraction(conn, doc_id)
    assert row["status"] == "extracted"  # violation logged, extraction continued
    log = json.loads(row["llm_payload_log"])
    assert log["leak_violations"], "violation must be recorded in the payload log"
    assert any(v["value"] == leaked_value for v in log["leak_violations"])


def test_raw_text_guard_raises(tiny_env) -> None:
    conn = tiny_env["conn"]
    doc_id = _pii_doc_with_text(conn)
    registry = [
        (r["span_type"], r["value"]) for r in store.get_pii_registry_for_doc(conn, doc_id)
    ]
    raw_text = f"CLAIM FORM\nPatient Name: {registry[0][1]}\n"
    # raw text passed as prompt input → refuse to build the prompt
    with pytest.raises(RedactionNotAppliedError):
        build_extraction_prompt(raw_text, registry_values=registry)
    # redacted text passes the same guard — prefer a doc whose redaction removed
    # every registered value (the rule channel can miss some; that is what the
    # non-raising pipeline leak check is for)
    dt = store.get_doc_text(conn, doc_id)
    if _doc_leak_violations(conn, doc_id):
        candidates = conn.execute(
            "SELECT d.doc_id FROM doc_text d"
            " JOIN documents g ON g.doc_id = d.doc_id"
            " JOIN pii_registry p ON p.doc_id = d.doc_id"
            " WHERE g.parse_status = 'parsed'"
            " GROUP BY d.doc_id ORDER BY d.doc_id"
        ).fetchall()
        clean = [r["doc_id"] for r in candidates if not _doc_leak_violations(conn, r["doc_id"])]
        assert clean, "tiny env needs one fully-redacted doc for the pass case"
        doc_id = clean[0]
        dt = store.get_doc_text(conn, doc_id)
        registry = [
            (r["span_type"], r["value"])
            for r in store.get_pii_registry_for_doc(conn, doc_id)
        ]
    messages = build_extraction_prompt(dt["redacted_text"], registry_values=registry)
    assert messages[0]["role"] == "system"
    # prompt embeds schema + normalization rules + few-shot examples (§4.6)
    system = messages[0]["content"]
    assert "CLAIM_FORM" in system and "MEDICAL_RECEIPT" in system
    assert "DIAGNOSIS_SUMMARY" in system
    assert "YYYY-MM-DD" in system
    assert "EXAMPLE 1" in system and "EXAMPLE 3" in system


# --- skip paths -------------------------------------------------------------------------


def test_skip_not_parsed_and_no_text(tiny_env) -> None:
    conn = tiny_env["conn"]
    # (a) parse_error docs (scanned, OCR unconfigured in the tiny run): the runner
    # never selects them, but a direct call skips them with a reason.
    err_ids = [
        r["doc_id"]
        for r in conn.execute(
            "SELECT doc_id FROM documents WHERE parse_status = 'parse_error'"
        )
    ]
    # (b) a parsed doc whose doc_text row is missing → skipped
    parsed = _parsed_ids(conn)
    orphan_id = parsed[-1]
    conn.execute("DELETE FROM doc_text WHERE doc_id = ?", (orphan_id,))
    conn.commit()

    client = MockLlmClient(responses=[VALID_RESPONSE] * 10)
    summary = run_extract(conn, client=client)
    assert summary["skipped"] == 1  # only the orphan; parse_error docs aren't selected
    assert summary["skip_reasons"] == {"no redacted text": 1}
    row = _extraction(conn, orphan_id)
    assert row["status"] == "skipped"
    assert row["extraction_error_reason"] == "no redacted text"
    # skipped docs made no LLM call
    assert len(client.calls) == summary["extracted"]
    # direct call on a parse_error doc → skipped, reason recorded
    for doc_id in err_ids:
        outcome = run_extraction_for_doc(conn, doc_id, client)
        assert outcome.status == "skipped"
        assert outcome.reason == "not parsed"
        assert _extraction(conn, doc_id)["extraction_error_reason"] == "parse_status=parse_error"


def test_idempotent_and_filters(tiny_env) -> None:
    conn = tiny_env["conn"]
    client = MockLlmClient(responses=[VALID_RESPONSE] * 50)
    first = run_extract(conn, client=client)
    assert first["processed"] == first["extracted"]
    second = run_extract(conn, client=client)
    assert second["processed"] == 0  # already extracted → nothing to do
    assert second["extracted"] == 0

    # limit + doc-type (prefix) filters on a fresh selection
    conn.execute("DELETE FROM extractions")
    conn.execute("UPDATE documents SET doc_type = NULL")
    conn.commit()
    limited = run_extract(conn, client=client, limit=1)
    assert limited["processed"] == 1

    def _unextracted_cf_count() -> int:
        return conn.execute(
            "SELECT COUNT(*) c FROM documents WHERE doc_id LIKE 'CF-%'"
            " AND parse_status = 'parsed' AND doc_id NOT IN"
            " (SELECT doc_id FROM extractions WHERE status IN ('extracted','schema_error'))"
        ).fetchone()["c"]

    expected_cf = _unextracted_cf_count()  # BEFORE the filtered run
    cf = run_extract(conn, client=client, doc_type="CLAIM_FORM")
    assert cf["processed"] == expected_cf
    assert _unextracted_cf_count() == 0  # every parsed CF doc now handled


# --- CLI --------------------------------------------------------------------------------


def test_main_cli_mock(tiny_env, capsys) -> None:
    rc = main(["--db", str(tiny_env["db"]), "--mock", "--limit", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Processed 1 docs" in out
    assert "extracted=" in out


def test_main_cli_missing_db(tmp_path) -> None:
    assert main(["--db", str(tmp_path / "nope.db"), "--mock"]) == 1


def test_main_cli_needs_endpoint_or_mock(tiny_env, monkeypatch, capsys) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    rc = main(["--db", str(tiny_env["db"])])
    assert rc == 1
    assert "LLM_BASE_URL" in capsys.readouterr().err
