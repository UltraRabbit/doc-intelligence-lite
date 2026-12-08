"""M2 ingest-runner tests (DESIGN.md §4.1/§4.4/§4.5): end-to-end parse + redaction
on a tiny generated dataset (tmp dirs + tmp DB), statuses, idempotency, filters.

No network: OCR is unconfigured (degrades) or mocked; the LLM channel is mocked.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagen.generate import run_generate
from docintell import pii, store
from docintell.ingest import main, run_ingest, run_redact_only
from docintell.pii import LlmSpan, MockPiiLlmClient, assert_no_leak


@pytest.fixture()
def tiny_env(tmp_path: Path):
    """Tiny deterministic datagen run + one doc forced to 'scanned'."""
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
    # Force exactly one scanned doc (pick a text-layer one so the OCR path,
    # not the empty-text-layer path, is what degrades).
    scanned_id = conn.execute(
        "SELECT doc_id FROM documents WHERE is_scanned = 0 ORDER BY doc_id LIMIT 1"
    ).fetchone()["doc_id"]
    conn.execute("UPDATE documents SET is_scanned = 1 WHERE doc_id = ?", (scanned_id,))
    conn.commit()
    expected_errors = conn.execute(
        "SELECT COUNT(*) c FROM documents WHERE is_scanned = 1"
    ).fetchone()["c"]
    yield {
        "conn": conn,
        "db": db,
        "manifest": manifest,
        "scanned_id": scanned_id,
        "expected_errors": expected_errors,
    }
    conn.close()


def _statuses(conn) -> dict[str, str]:
    return {
        r["doc_id"]: r["parse_status"]
        for r in conn.execute("SELECT doc_id, parse_status FROM documents")
    }


def test_run_ingest_end_to_end(tiny_env) -> None:
    conn = tiny_env["conn"]
    summary = run_ingest(conn, ocr_client=None)
    total = tiny_env["manifest"]["total_docs"]
    expected_errors = tiny_env["expected_errors"]
    assert summary["processed"] == total
    assert summary["parsed"] == total - expected_errors
    assert summary["parse_error"] == expected_errors
    reasons = summary["parse_error_reasons"]
    assert any("OCR endpoint not configured" in r for r in reasons)

    statuses = _statuses(conn)
    assert statuses[tiny_env["scanned_id"]] == "parse_error"
    scan_ids = {
        r["doc_id"]
        for r in conn.execute("SELECT doc_id FROM documents WHERE is_scanned = 1")
    }
    assert all(s == "parsed" for d, s in statuses.items() if d not in scan_ids)

    # parse_error_reason stored on the row
    row = conn.execute(
        "SELECT parse_error_reason FROM documents WHERE doc_id = ?",
        (tiny_env["scanned_id"],),
    ).fetchone()
    assert "OCR endpoint not configured" in row["parse_error_reason"]

    # doc_text rows for parsed docs: raw + redacted + report
    for doc_id, status in statuses.items():
        if status != "parsed":
            continue
        dt = store.get_doc_text(conn, doc_id)
        assert dt is not None
        assert dt["raw_text"].strip()
        assert dt["redacted_text"].strip()
        report = json.loads(dt["redaction_report_json"])
        assert report["channels"] == {"rule": True, "llm": False, "registry_guard": True}
        assert report["hits_total"] >= 0
        # registry values of PII-bearing docs must not survive redaction when
        # the LLM channel supplies them (zero-leak primitive, §4.5)
        registry = [
            (r["span_type"], r["value"])
            for r in conn.execute(
                "SELECT span_type, value FROM pii_registry WHERE doc_id = ?", (doc_id,)
            )
        ]
        if registry:
            # M5: the registry-guided final pass makes the STORED redaction
            # leak-free deterministically — no LLM channel needed.
            assert assert_no_leak(dt["redacted_text"], registry) == []
            mock = MockPiiLlmClient(
                spans=[LlmSpan(value=v, span_type=t) for t, v in registry]
            )
            result = pii.redact_text(dt["raw_text"], llm_client=mock)
            assert assert_no_leak(result.redacted_text, registry) == []


def test_run_ingest_idempotent(tiny_env) -> None:
    conn = tiny_env["conn"]
    first = run_ingest(conn, ocr_client=None)
    assert first["processed"] == tiny_env["manifest"]["total_docs"]
    second = run_ingest(conn, ocr_client=None)
    assert second["processed"] == 0
    assert second["parsed"] == 0
    # statuses unchanged after re-run
    assert _statuses(conn)[tiny_env["scanned_id"]] == "parse_error"


def test_run_ingest_limit(tiny_env) -> None:
    conn = tiny_env["conn"]
    summary = run_ingest(conn, ocr_client=None, limit=2)
    assert summary["processed"] == 2
    pending = conn.execute(
        "SELECT COUNT(*) c FROM documents WHERE parse_status = 'pending'"
    ).fetchone()["c"]
    assert pending == tiny_env["manifest"]["total_docs"] - 2


def test_run_ingest_doc_type_filter(tiny_env) -> None:
    conn = tiny_env["conn"]
    conn.execute("UPDATE documents SET doc_type = 'CLAIM_FORM' WHERE doc_id IN "
                 "(SELECT doc_id FROM documents ORDER BY doc_id LIMIT 2)")
    conn.commit()
    summary = run_ingest(conn, ocr_client=None, doc_type="CLAIM_FORM")
    assert summary["processed"] == 2
    # a filter that matches nothing processes nothing
    assert run_ingest(conn, ocr_client=None, doc_type="MEDICAL_RECEIPT")["processed"] == 0


def test_main_cli_no_llm(tiny_env, capsys) -> None:
    rc = main(["--db", str(tiny_env["db"]), "--no-llm", "--limit", "1"])
    assert rc == 0  # graceful degradation: parse errors are outcomes, not crashes
    out = capsys.readouterr().out
    assert "Processed 1 docs" in out
    assert "parse_error" in out or "parsed" in out


def test_main_cli_missing_db(tmp_path) -> None:
    rc = main(["--db", str(tmp_path / "nope.db"), "--no-llm"])
    assert rc == 1


def test_run_redact_only_reruns_without_reparse(tiny_env) -> None:
    conn = tiny_env["conn"]
    run_ingest(conn, ocr_client=None)
    doc_text_ids = {r["doc_id"] for r in conn.execute("SELECT doc_id FROM doc_text")}
    # Tamper with the redaction outputs; a re-run must rebuild them from raw_text.
    for doc_id in doc_text_ids:
        conn.execute(
            "UPDATE doc_text SET redacted_text = 'TAMPERED', "
            "redaction_report_json = '{}' WHERE doc_id = ?",
            (doc_id,),
        )
    conn.commit()
    raw_before = {
        r["doc_id"]: r["raw_text"]
        for r in conn.execute("SELECT doc_id, raw_text FROM doc_text")
    }
    statuses_before = _statuses(conn)

    summary = run_redact_only(conn)
    assert summary["processed"] == len(doc_text_ids)
    assert summary["redaction"]["docs"] == len(doc_text_ids)

    for doc_id in doc_text_ids:
        dt = store.get_doc_text(conn, doc_id)
        assert dt["redacted_text"] != "TAMPERED"
        assert dt["raw_text"] == raw_before[doc_id]  # raw text untouched
        report = json.loads(dt["redaction_report_json"])
        assert report["channels"] == {"rule": True, "llm": False, "registry_guard": True}
        # M4.5 policy: provider business names survive redaction
        if "Provider:" in dt["raw_text"]:
            assert "[NAME]," not in dt["redacted_text"]

    # no re-parsing: statuses unchanged; docs without a doc_text row (parse
    # errors) are skipped, not re-parsed and not given one
    assert _statuses(conn) == statuses_before
    assert tiny_env["scanned_id"] not in doc_text_ids
    assert store.get_doc_text(conn, tiny_env["scanned_id"]) is None
    pending = conn.execute(
        "SELECT COUNT(*) c FROM documents WHERE parse_status = 'pending'"
    ).fetchone()["c"]
    assert pending == 0  # redact-only never re-queues documents


def test_run_redact_only_idempotent(tiny_env) -> None:
    conn = tiny_env["conn"]
    run_ingest(conn, ocr_client=None)
    first = run_redact_only(conn)
    before = {
        r["doc_id"]: (r["redacted_text"], r["redaction_report_json"])
        for r in conn.execute("SELECT doc_id, redacted_text, redaction_report_json FROM doc_text")
    }
    second = run_redact_only(conn)
    assert second["processed"] == first["processed"]
    assert second["redaction"]["total_hits"] == first["redaction"]["total_hits"]
    after = {
        r["doc_id"]: (r["redacted_text"], r["redaction_report_json"])
        for r in conn.execute("SELECT doc_id, redacted_text, redaction_report_json FROM doc_text")
    }
    assert after == before


def test_main_cli_redact_only(tiny_env, capsys) -> None:
    conn = tiny_env["conn"]
    run_ingest(conn, ocr_client=None)
    rc = main(["--db", str(tiny_env["db"]), "--no-llm", "--redact-only"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Re-redacted" in out
    assert "no re-parsing" in out
