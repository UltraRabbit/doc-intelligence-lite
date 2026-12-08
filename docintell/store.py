"""SQLite storage layer (DESIGN.md §4.10 storage choice; schemas per §4.1/§4.3/§4.8).

Single-file SQLite via the stdlib ``sqlite3`` module — zero external dependencies,
consistent with the "lite" positioning. Tables:

- ``documents``     — ingested documents (doc_type nullable until classified)
- ``extractions``   — extraction/classification/summary results + routing outcome
- ``review_items``  — human review queue (pending/approved/corrected/rejected)
- ``feedback``      — corrections written back from review, feeding the eval loop
- ``pii_registry``  — datagen PII injection ledger = ground truth for PII eval (§4.3)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id       TEXT NOT NULL UNIQUE,
    doc_type     TEXT,                -- NULL until classified (CLAIM_FORM / MEDICAL_RECEIPT
                                      -- / DIAGNOSIS_SUMMARY, DESIGN.md §4.2)
    file_path    TEXT NOT NULL,
    parse_status TEXT NOT NULL DEFAULT 'pending',
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS extractions (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id               TEXT NOT NULL,
    doc_type             TEXT,
    fields_json          TEXT NOT NULL,
    summary              TEXT NOT NULL DEFAULT '',
    self_confidence      REAL,
    merged_confidence    REAL,
    route_decision       TEXT,        -- 'auto_pass' / 'review'
    degrade_reasons_json TEXT NOT NULL DEFAULT '[]',
    llm_payload_log      TEXT NOT NULL DEFAULT '',
    status               TEXT NOT NULL DEFAULT 'done',
    created_at           TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS review_items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id        TEXT NOT NULL,
    reason        TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL DEFAULT 'pending'
                  CHECK (status IN ('pending', 'approved', 'corrected', 'rejected')),
    reviewer_note TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    resolved_at   TEXT
);

CREATE TABLE IF NOT EXISTS feedback (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id               TEXT NOT NULL,
    field                TEXT NOT NULL,
    corrected_value_json TEXT NOT NULL,
    source               TEXT NOT NULL DEFAULT 'review',
    created_at           TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS pii_registry (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id        TEXT NOT NULL,
    span_type     TEXT NOT NULL,      -- e.g. NAME / DOB / ID_NO / PHONE / EMAIL / MRN / ADDRESS
    value         TEXT NOT NULL,
    location      TEXT NOT NULL DEFAULT '',
    redacted_flag INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_documents_doc_id ON documents (doc_id);
CREATE INDEX IF NOT EXISTS idx_extractions_doc_id ON extractions (doc_id);
CREATE INDEX IF NOT EXISTS idx_review_items_doc_id ON review_items (doc_id);
CREATE INDEX IF NOT EXISTS idx_review_items_status ON review_items (status);
CREATE INDEX IF NOT EXISTS idx_feedback_doc_id ON feedback (doc_id);
CREATE INDEX IF NOT EXISTS idx_pii_registry_doc_id ON pii_registry (doc_id);
"""


def get_conn(path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with dict-like rows and FK enforcement."""
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(path: str | Path) -> sqlite3.Connection:
    """Create all tables and indexes if they do not exist; return an open connection."""
    conn = get_conn(path)
    conn.executescript(_SCHEMA)
    conn.commit()
    return conn


# --- documents -------------------------------------------------------------


def insert_document(
    conn: sqlite3.Connection,
    doc_id: str,
    file_path: str,
    doc_type: str | None = None,
    parse_status: str = "pending",
) -> int:
    """Insert a document row; returns the row id."""
    cur = conn.execute(
        "INSERT INTO documents (doc_id, doc_type, file_path, parse_status) VALUES (?, ?, ?, ?)",
        (doc_id, doc_type, file_path, parse_status),
    )
    conn.commit()
    return int(cur.lastrowid)


def get_document(conn: sqlite3.Connection, doc_id: str) -> sqlite3.Row | None:
    """Fetch one document by its natural key ``doc_id``."""
    return conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()


# --- feedback ----------------------------------------------------------------


def insert_feedback(
    conn: sqlite3.Connection,
    doc_id: str,
    field: str,
    corrected_value_json: str,
    source: str = "review",
) -> int:
    """Insert one corrected field value (review write-back, DESIGN.md §4.8)."""
    cur = conn.execute(
        "INSERT INTO feedback (doc_id, field, corrected_value_json, source)"
        " VALUES (?, ?, ?, ?)",
        (doc_id, field, corrected_value_json, source),
    )
    conn.commit()
    return int(cur.lastrowid)


def get_feedback_for_doc(conn: sqlite3.Connection, doc_id: str) -> list[sqlite3.Row]:
    """All feedback rows for a document, oldest first."""
    return conn.execute(
        "SELECT * FROM feedback WHERE doc_id = ? ORDER BY id", (doc_id,)
    ).fetchall()
