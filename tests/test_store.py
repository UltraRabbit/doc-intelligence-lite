"""Tests for docintell.store (SQLite layer, DESIGN.md §4.1/§4.3/§4.8 schemas).

Uses pytest tmp_path only; no network, no external services.
"""

import json
import sqlite3
from pathlib import Path

from docintell.store import (
    get_document,
    get_feedback_for_doc,
    init_db,
    insert_document,
    insert_feedback,
)

EXPECTED_TABLES = {"documents", "extractions", "review_items", "feedback", "pii_registry"}


def _table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {row["name"] for row in rows}


def test_init_db_creates_all_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    conn = init_db(db_path)
    try:
        assert _table_names(conn) >= EXPECTED_TABLES
    finally:
        conn.close()
    assert db_path.exists()


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    conn = init_db(db_path)
    conn.close()
    conn = init_db(db_path)  # second call must not fail
    try:
        assert _table_names(conn) >= EXPECTED_TABLES
    finally:
        conn.close()


def test_insert_and_get_document(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "test.db")
    try:
        row_id = insert_document(conn, "DOC-0001", "data/docs/DOC-0001.pdf")
        assert row_id >= 1

        row = get_document(conn, "DOC-0001")
        assert row is not None
        assert row["doc_id"] == "DOC-0001"
        assert row["file_path"] == "data/docs/DOC-0001.pdf"
        assert row["doc_type"] is None  # nullable until classified
        assert row["parse_status"] == "pending"
        assert row["created_at"]  # default timestamp populated

        assert get_document(conn, "DOC-9999") is None
    finally:
        conn.close()


def test_feedback_round_trip(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "test.db")
    try:
        insert_document(conn, "DOC-0002", "data/docs/DOC-0002.pdf")
        corrected = json.dumps({"amount_claimed": 1234.5})
        insert_feedback(conn, "DOC-0002", "amount_claimed", corrected, source="review")
        insert_feedback(conn, "DOC-0002", "patient_name", json.dumps("Jane Doe"))

        rows = get_feedback_for_doc(conn, "DOC-0002")
        assert len(rows) == 2
        assert rows[0]["field"] == "amount_claimed"
        assert json.loads(rows[0]["corrected_value_json"]) == {"amount_claimed": 1234.5}
        assert rows[0]["source"] == "review"
        assert rows[1]["field"] == "patient_name"

        assert get_feedback_for_doc(conn, "DOC-0003") == []
    finally:
        conn.close()


def test_review_status_check_constraint(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "test.db")
    try:
        conn.execute(
            "INSERT INTO review_items (doc_id, reason, status) VALUES (?, ?, ?)",
            ("DOC-0004", "low_confidence", "pending"),
        )
        try:
            conn.execute(
                "INSERT INTO review_items (doc_id, reason, status) VALUES (?, ?, ?)",
                ("DOC-0005", "x", "bogus_status"),
            )
            raise AssertionError("expected CHECK constraint violation")
        except sqlite3.IntegrityError:
            pass
        conn.rollback()
    finally:
        conn.close()
