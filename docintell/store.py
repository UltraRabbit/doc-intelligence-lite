"""SQLite storage layer (DESIGN.md §4.10 storage choice; schemas per §4.1/§4.3/§4.8).

Single-file SQLite via the stdlib ``sqlite3`` module — zero external dependencies,
consistent with the "lite" positioning. Tables:

- ``documents``     — ingested documents (doc_type nullable until classified)
- ``extractions``   — extraction/classification/summary results + routing outcome
                      (M3: ``status`` ∈ 'extracted' | 'schema_error' | 'skipped';
                      ``llm_payload_log`` records the actual request payloads,
                      retry history and zero-leak-violation records (§4.5/§4.6))
- ``review_items``  — human review queue (pending/approved/corrected/rejected)
- ``feedback``      — corrections written back from review, feeding the eval loop
- ``pii_registry``  — datagen PII injection ledger = ground truth for PII eval (§4.3)
- ``doc_text``      — parse/redaction output per document (M2): the ORIGINAL
                      extracted text (kept local-only, for the M4 review queue's
                      privacy-first display the UI renders ``redacted_text``;
                      raw text never leaves this SQLite file) + the redacted
                      text that M3 feeds to the LLM + the per-doc redaction report
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id          TEXT NOT NULL UNIQUE,
    doc_type        TEXT,                -- NULL until classified (CLAIM_FORM / MEDICAL_RECEIPT
                                         -- / DIAGNOSIS_SUMMARY, DESIGN.md §4.2).
                                         -- datagen deliberately leaves this NULL to simulate
                                         -- real intake: the pipeline must classify the doc.
    file_path       TEXT NOT NULL,
    parse_status    TEXT NOT NULL DEFAULT 'pending',
                                          -- 'pending' | 'parsed' | 'parse_error' (M2)
    parse_error_reason TEXT NOT NULL DEFAULT '',  -- why parsing failed, e.g.
                                          -- "OCR endpoint not configured" (§4.4 graceful
                                          -- degradation; shown in the M4 review queue)
    is_scanned      INTEGER NOT NULL DEFAULT 0,  -- image-only "scan" subset (DESIGN.md §4.3/§4.4)
    edge_cases_json TEXT NOT NULL DEFAULT '[]',  -- injected edge-case markers, e.g.
                                         -- ["missing_required:provider_name", "scanned"] (§4.3)
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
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

CREATE TABLE IF NOT EXISTS doc_text (
    doc_id                TEXT PRIMARY KEY,
    raw_text              TEXT NOT NULL DEFAULT '',  -- original extracted text (local DB only)
    redacted_text         TEXT NOT NULL DEFAULT '',  -- PII-redacted text → M3 LLM input
    redaction_report_json TEXT NOT NULL DEFAULT '{}',  -- per-doc redaction report (§4.5)
    redacted_at           TEXT NOT NULL DEFAULT (datetime('now'))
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


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns introduced after the initial schema (idempotent, M0 DBs may predate them)."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
    if "is_scanned" not in cols:
        conn.execute("ALTER TABLE documents ADD COLUMN is_scanned INTEGER NOT NULL DEFAULT 0")
    if "edge_cases_json" not in cols:
        conn.execute(
            "ALTER TABLE documents ADD COLUMN edge_cases_json TEXT NOT NULL DEFAULT '[]'"
        )
    if "parse_error_reason" not in cols:  # M2: why a document degraded to parse_error
        conn.execute(
            "ALTER TABLE documents ADD COLUMN parse_error_reason TEXT NOT NULL DEFAULT ''"
        )
    ext_cols = {row["name"] for row in conn.execute("PRAGMA table_info(extractions)")}
    if "extraction_error_reason" not in ext_cols:  # M3: why extraction/schema failed
        conn.execute(
            "ALTER TABLE extractions ADD COLUMN extraction_error_reason"
            " TEXT NOT NULL DEFAULT ''"
        )
    conn.commit()


def init_db(path: str | Path) -> sqlite3.Connection:
    """Create all tables and indexes if they do not exist; return an open connection."""
    conn = get_conn(path)
    conn.executescript(_SCHEMA)
    _migrate(conn)
    conn.commit()
    return conn


# --- documents -------------------------------------------------------------


def insert_document(
    conn: sqlite3.Connection,
    doc_id: str,
    file_path: str,
    doc_type: str | None = None,
    parse_status: str = "pending",
    is_scanned: bool = False,
    edge_cases: list[str] | None = None,
) -> int:
    """Insert a document row; returns the row id.

    ``doc_type`` stays NULL by design at intake (datagen knows the true type but the
    pipeline must classify it — DESIGN.md §4.6/§4.9); gold expectations live in the
    eval gold files instead. ``edge_cases`` are the injected datagen edge-case markers
    (DESIGN.md §4.3), stored as a JSON array for router/eval assertions.
    """
    cur = conn.execute(
        "INSERT INTO documents (doc_id, doc_type, file_path, parse_status, is_scanned,"
        " edge_cases_json) VALUES (?, ?, ?, ?, ?, ?)",
        (
            doc_id,
            doc_type,
            file_path,
            parse_status,
            int(is_scanned),
            json.dumps(edge_cases or []),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def delete_documents(conn: sqlite3.Connection, doc_ids: list[str]) -> None:
    """Remove document rows, their PII-registry rows and doc_text rows (datagen re-run)."""
    conn.executemany("DELETE FROM documents WHERE doc_id = ?", [(d,) for d in doc_ids])
    conn.executemany("DELETE FROM pii_registry WHERE doc_id = ?", [(d,) for d in doc_ids])
    conn.executemany("DELETE FROM doc_text WHERE doc_id = ?", [(d,) for d in doc_ids])
    conn.commit()


def get_document(conn: sqlite3.Connection, doc_id: str) -> sqlite3.Row | None:
    """Fetch one document by its natural key ``doc_id``."""
    return conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()


def list_pending_documents(
    conn: sqlite3.Connection,
    limit: int | None = None,
    doc_type: str | None = None,
) -> list[sqlite3.Row]:
    """Documents awaiting parsing, in ``doc_id`` order (M2 ingest runner).

    ``doc_type`` filters on ``documents.doc_type`` — note datagen leaves that
    column NULL by design (the pipeline classifies in M3), so a type filter only
    matches documents that were typed upstream; pass ``None`` for all pending docs.
    """
    sql = "SELECT * FROM documents WHERE parse_status = 'pending'"
    params: list[object] = []
    if doc_type is not None:
        sql += " AND doc_type = ?"
        params.append(doc_type)
    sql += " ORDER BY doc_id"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchall()


def update_parse_result(
    conn: sqlite3.Connection, doc_id: str, parse_status: str, reason: str = ""
) -> None:
    """Record the parse outcome (and failure reason) for one document (M2, §4.4)."""
    conn.execute(
        "UPDATE documents SET parse_status = ?, parse_error_reason = ? WHERE doc_id = ?",
        (parse_status, reason, doc_id),
    )
    conn.commit()


# --- doc_text (parse + redaction output, M2) ---------------------------------


def upsert_doc_text(
    conn: sqlite3.Connection,
    doc_id: str,
    raw_text: str,
    redacted_text: str,
    redaction_report_json: str,
) -> None:
    """Insert or replace the parse/redaction output for one document.

    ``raw_text`` is the ORIGINAL extracted text — retained here (local SQLite
    only) for audit/re-processing; the M4 review queue displays ``redacted_text``
    per the privacy-first design (§4.5). ``redacted_text`` is what M3 feeds the
    LLM; ``redaction_report_json`` is the per-doc redaction report (§4.5).
    """
    conn.execute(
        "INSERT INTO doc_text (doc_id, raw_text, redacted_text, redaction_report_json)"
        " VALUES (?, ?, ?, ?)"
        " ON CONFLICT(doc_id) DO UPDATE SET"
        " raw_text = excluded.raw_text,"
        " redacted_text = excluded.redacted_text,"
        " redaction_report_json = excluded.redaction_report_json,"
        " redacted_at = datetime('now')",
        (doc_id, raw_text, redacted_text, redaction_report_json),
    )
    conn.commit()


def get_doc_text(conn: sqlite3.Connection, doc_id: str) -> sqlite3.Row | None:
    """Fetch the parse/redaction record for one document (raw + redacted + report)."""
    return conn.execute("SELECT * FROM doc_text WHERE doc_id = ?", (doc_id,)).fetchone()


def list_doc_text(
    conn: sqlite3.Connection,
    limit: int | None = None,
    doc_type: str | None = None,
) -> list[sqlite3.Row]:
    """Stored parse/redaction records (``doc_id`` + ``raw_text``), ``doc_id`` order.

    Backs the M4.5 ``--redact-only`` re-run path: re-redaction reads the stored
    ORIGINAL text from here instead of re-parsing the PDFs. ``doc_type`` joins
    ``documents`` (NULL-by-design at intake, like ``list_pending_documents``).
    """
    sql = "SELECT dt.doc_id AS doc_id, dt.raw_text AS raw_text FROM doc_text dt"
    params: list[object] = []
    if doc_type is not None:
        sql += " JOIN documents d ON d.doc_id = dt.doc_id AND d.doc_type = ?"
        params.append(doc_type)
    sql += " ORDER BY dt.doc_id"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchall()


# --- extractions (M3) ----------------------------------------------------------


def upsert_extraction(
    conn: sqlite3.Connection,
    doc_id: str,
    *,
    doc_type: str | None = None,
    fields_json: str = "{}",
    summary: str = "",
    self_confidence: float | None = None,
    merged_confidence: float | None = None,
    route_decision: str | None = None,
    degrade_reasons_json: str = "[]",
    llm_payload_log: str = "",
    status: str = "extracted",
    extraction_error_reason: str = "",
) -> int:
    """Insert or update the extraction row for one document (idempotent by doc_id).

    M3 statuses: ``'extracted'`` (success, ``fields_json`` holds the NORMALIZED
    fields), ``'schema_error'`` (retries exhausted — review queue in M4;
    ``extraction_error_reason`` explains), ``'skipped'`` (no redacted text /
    not parsed yet — retried on the next run). ``merged_confidence`` /
    ``route_decision`` / ``degrade_reasons_json`` stay at their M3 defaults
    (merged = self_confidence, routing NULL) until M4.
    """
    existing = conn.execute(
        "SELECT id FROM extractions WHERE doc_id = ?", (doc_id,)
    ).fetchone()
    if existing is not None:
        conn.execute(
            "UPDATE extractions SET doc_type = ?, fields_json = ?, summary = ?,"
            " self_confidence = ?, merged_confidence = ?, route_decision = ?,"
            " degrade_reasons_json = ?, llm_payload_log = ?, status = ?,"
            " extraction_error_reason = ? WHERE doc_id = ?",
            (
                doc_type,
                fields_json,
                summary,
                self_confidence,
                merged_confidence,
                route_decision,
                degrade_reasons_json,
                llm_payload_log,
                status,
                extraction_error_reason,
                doc_id,
            ),
        )
        conn.commit()
        return int(existing["id"])
    cur = conn.execute(
        "INSERT INTO extractions (doc_id, doc_type, fields_json, summary,"
        " self_confidence, merged_confidence, route_decision, degrade_reasons_json,"
        " llm_payload_log, status, extraction_error_reason)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            doc_id,
            doc_type,
            fields_json,
            summary,
            self_confidence,
            merged_confidence,
            route_decision,
            degrade_reasons_json,
            llm_payload_log,
            status,
            extraction_error_reason,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def get_extraction(conn: sqlite3.Connection, doc_id: str) -> sqlite3.Row | None:
    """Fetch the extraction row for one document (NULL when never processed)."""
    return conn.execute(
        "SELECT * FROM extractions WHERE doc_id = ?", (doc_id,)
    ).fetchone()


def list_unextracted_documents(
    conn: sqlite3.Connection,
    limit: int | None = None,
    doc_type: str | None = None,
) -> list[sqlite3.Row]:
    """Parsed documents awaiting extraction, in ``doc_id`` order (M3 runner).

    Selection: ``parse_status = 'parsed'`` AND (no ``extractions`` row OR the
    existing row has ``status = 'skipped'`` — a skipped doc becomes eligible
    again once its text is available, e.g. after a re-ingest). ``'extracted'``
    and ``'schema_error'`` rows are final for M3 (schema_error goes to the M4
    review queue). ``doc_type`` filters by the datagen doc_id prefix
    (CF/MR/DS) because ``documents.doc_type`` is NULL by design until M3
    classifies the document.
    """
    sql = (
        "SELECT d.* FROM documents d LEFT JOIN extractions e ON e.doc_id = d.doc_id"
        " WHERE d.parse_status = 'parsed' AND (e.id IS NULL OR e.status = 'skipped')"
    )
    params: list[object] = []
    if doc_type is not None:
        sql += " AND d.doc_id LIKE ?"
        params.append(_DOC_ID_PREFIXES.get(doc_type, "") + "-%")
    sql += " ORDER BY d.doc_id"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchall()


# datagen doc_id prefix per type (datagen.generate.DOC_ID_PREFIX, mirrored here
# so the store does not depend on the datagen package).
_DOC_ID_PREFIXES = {"CLAIM_FORM": "CF", "MEDICAL_RECEIPT": "MR", "DIAGNOSIS_SUMMARY": "DS"}


def update_document_doc_type(conn: sqlite3.Connection, doc_id: str, doc_type: str) -> None:
    """Write back the M3-classified document type (``documents.doc_type``)."""
    conn.execute("UPDATE documents SET doc_type = ? WHERE doc_id = ?", (doc_type, doc_id))
    conn.commit()


# --- routing (M4, DESIGN.md §4.7) ----------------------------------------------


def list_unrouted_extractions(
    conn: sqlite3.Connection, limit: int | None = None
) -> list[sqlite3.Row]:
    """Extraction rows still awaiting a routing decision (M4 runner, idempotent).

    Selection: ``route_decision IS NULL`` — an M3 row defaults to NULL routing,
    so the first ``route`` run decides every extraction; re-runs process 0 docs
    until a new extraction lands.
    """
    sql = "SELECT * FROM extractions WHERE route_decision IS NULL ORDER BY doc_id"
    params: list[object] = []
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchall()


def update_routing(
    conn: sqlite3.Connection,
    doc_id: str,
    *,
    merged_confidence: float,
    route_decision: str,
    degrade_reasons_json: str,
) -> None:
    """Persist one document's routing outcome (merged score, decision, reasons)."""
    conn.execute(
        "UPDATE extractions SET merged_confidence = ?, route_decision = ?,"
        " degrade_reasons_json = ? WHERE doc_id = ?",
        (merged_confidence, route_decision, degrade_reasons_json, doc_id),
    )
    conn.commit()


def list_parse_error_documents_without_extraction(
    conn: sqlite3.Connection,
) -> list[sqlite3.Row]:
    """Documents that degraded to ``parse_error`` and have NO extraction row (§4.4).

    The M4 review queue still needs them (reason ``parse_error``) — they never
    reached the extraction stage, e.g. scanned docs with no OCR endpoint.
    """
    return conn.execute(
        "SELECT d.* FROM documents d LEFT JOIN extractions e ON e.doc_id = d.doc_id"
        " WHERE d.parse_status = 'parse_error' AND e.id IS NULL ORDER BY d.doc_id"
    ).fetchall()


# --- review_items (M4 queue, DESIGN.md §4.8) -------------------------------------


def get_review_item(conn: sqlite3.Connection, doc_id: str) -> sqlite3.Row | None:
    """The most recent review-queue row for one document (None when never queued)."""
    return conn.execute(
        "SELECT * FROM review_items WHERE doc_id = ? ORDER BY id DESC LIMIT 1", (doc_id,)
    ).fetchone()


def ensure_review_item(conn: sqlite3.Connection, doc_id: str, reason: str) -> bool:
    """Insert a pending review item for ``doc_id`` ONLY if none exists yet.

    Idempotent guard for the M4 runner: re-running routing never duplicates
    queue rows and never revives an already-resolved (approved/corrected/
    rejected) item. Returns True when a row was inserted.
    """
    if get_review_item(conn, doc_id) is not None:
        return False
    conn.execute(
        "INSERT INTO review_items (doc_id, reason) VALUES (?, ?)", (doc_id, reason)
    )
    conn.commit()
    return True


def resolve_review_item(
    conn: sqlite3.Connection, doc_id: str, status: str, note: str = ""
) -> bool:
    """Move the latest PENDING review item to ``status`` (+ resolved_at, note).

    Returns True when a pending item was resolved, False when the document has
    no queue row or its item is already resolved (the web layer maps those to
    404 / 409).
    """
    cur = conn.execute(
        "UPDATE review_items SET status = ?, reviewer_note = ?,"
        " resolved_at = datetime('now')"
        " WHERE id = (SELECT id FROM review_items WHERE doc_id = ? AND status = 'pending'"
        " ORDER BY id DESC LIMIT 1)",
        (status, note, doc_id),
    )
    conn.commit()
    return cur.rowcount > 0


def list_review_items(
    conn: sqlite3.Connection,
    *,
    status: str | None = None,
    doc_type: str | None = None,
    reason: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[sqlite3.Row], int]:
    """Review-queue rows joined with extraction + document context (M4 web queue).

    Filters: ``status`` (pending/approved/corrected/rejected), ``doc_type``
    (classified type from the extraction row, falling back to
    ``documents.doc_type``), ``reason`` (substring match). Returns
    ``(rows, total_matching)`` for pagination.
    """
    where: list[str] = []
    params: list[object] = []
    if status is not None:
        where.append("r.status = ?")
        params.append(status)
    if doc_type is not None:
        where.append("COALESCE(e.doc_type, d.doc_type) = ?")
        params.append(doc_type)
    if reason is not None:
        where.append("r.reason LIKE ?")
        params.append(f"%{reason}%")
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""
    total = conn.execute(
        "SELECT COUNT(*) FROM review_items r"
        " LEFT JOIN extractions e ON e.doc_id = r.doc_id"
        " LEFT JOIN documents d ON d.doc_id = r.doc_id" + where_sql,
        params,
    ).fetchone()[0]
    rows = conn.execute(
        "SELECT r.id, r.doc_id, r.reason, r.status, r.reviewer_note, r.created_at,"
        " r.resolved_at, e.doc_type, e.merged_confidence, e.self_confidence,"
        " e.degrade_reasons_json, e.status AS extraction_status, d.parse_status"
        " FROM review_items r"
        " LEFT JOIN extractions e ON e.doc_id = r.doc_id"
        " LEFT JOIN documents d ON d.doc_id = r.doc_id"
        + where_sql
        + " ORDER BY r.id DESC LIMIT ? OFFSET ?",
        [*params, limit, offset],
    ).fetchall()
    return list(rows), int(total)


def count_review_items_by_status(conn: sqlite3.Connection) -> dict[str, int]:
    """Queue counts per status (web header stats, DESIGN.md §4.8)."""
    counts = {s: 0 for s in ("pending", "approved", "corrected", "rejected")}
    for row in conn.execute("SELECT status, COUNT(*) AS n FROM review_items GROUP BY status"):
        counts[row["status"]] = int(row["n"])
    return counts


def update_extraction_fields(conn: sqlite3.Connection, doc_id: str, fields_json: str) -> bool:
    """Overwrite ``extractions.fields_json`` for one document (review correction).

    Returns False when the document has no extraction row (nothing to correct —
    e.g. a ``parse_error`` doc that never reached extraction).
    """
    cur = conn.execute(
        "UPDATE extractions SET fields_json = ? WHERE doc_id = ?", (fields_json, doc_id)
    )
    conn.commit()
    return cur.rowcount > 0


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


# --- pii_registry (datagen injection ledger, DESIGN.md §4.3/§4.5) ----------


def insert_pii_registry(
    conn: sqlite3.Connection,
    doc_id: str,
    span_type: str,
    value: str,
    location: str = "",
) -> int:
    """Register one injected PII occurrence; ``location`` names the field/section it appears in."""
    cur = conn.execute(
        "INSERT INTO pii_registry (doc_id, span_type, value, location) VALUES (?, ?, ?, ?)",
        (doc_id, span_type, value, location),
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_pii_registry_many(
    conn: sqlite3.Connection, rows: Sequence[tuple[str, str, str, str]]
) -> None:
    """Bulk-register PII occurrences as ``(doc_id, span_type, value, location)`` tuples."""
    conn.executemany(
        "INSERT INTO pii_registry (doc_id, span_type, value, location) VALUES (?, ?, ?, ?)",
        list(rows),
    )
    conn.commit()


def get_pii_registry_for_doc(conn: sqlite3.Connection, doc_id: str) -> list[sqlite3.Row]:
    """All PII-registry rows for one document, in insertion order."""
    return conn.execute(
        "SELECT * FROM pii_registry WHERE doc_id = ? ORDER BY id", (doc_id,)
    ).fetchall()
