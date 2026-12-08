"""FastAPI review-queue app (DESIGN.md §4.8, M4).

``create_app(db_path)`` builds the app against one SQLite database (default:
settings ``DB_PATH``). Serve with:

    uv run python -m web.app            # http://127.0.0.1:8100 (WEB_PORT env)

Privacy contract (§4.5/§4.8): the API serves ``doc_text.redacted_text`` ONLY —
``raw_text`` is never selected in any query, so it can never appear in a
response (``tests/test_web.py`` asserts this).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from docintell import store
from docintell.config import Settings

STATIC_DIR = Path(__file__).resolve().parent / "static"


class CorrectRequest(BaseModel):
    """Body of POST /api/review/{doc_id}/correct (§4.8 write-back)."""

    fields: dict
    note: str = ""


def _review_item_payload(row) -> dict | None:
    if row is None:
        return None
    return {
        "doc_id": row["doc_id"],
        "reason": row["reason"],
        "status": row["status"],
        "reviewer_note": row["reviewer_note"],
        "created_at": row["created_at"],
        "resolved_at": row["resolved_at"],
    }


def create_app(db_path: str | Path | None = None) -> FastAPI:
    """Build the review-queue app bound to one SQLite database."""
    settings = Settings.from_env()
    db = Path(db_path) if db_path is not None else Path(settings.db_path)
    store.init_db(db)  # ensure schema exists before the first request

    app = FastAPI(title="Doc Intelligence Lite — Review Queue", version="0.4.0")

    def _conn():
        return store.get_conn(db)

    # --- page ------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    # --- queue -------------------------------------------------------------------

    @app.get("/api/queue")
    def queue(
        status: str | None = Query(default=None, description="pending/approved/corrected/rejected"),
        doc_type: str | None = Query(default=None),
        reason: str | None = Query(default=None, description="substring match"),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        conn = _conn()
        try:
            rows, total = store.list_review_items(
                conn, status=status, doc_type=doc_type, reason=reason,
                limit=limit, offset=offset,
            )
        finally:
            conn.close()
        items = [
            {
                "doc_id": r["doc_id"],
                "reason": r["reason"],
                "status": r["status"],
                "doc_type": r["doc_type"],
                "merged_confidence": r["merged_confidence"],
                "self_confidence": r["self_confidence"],
                "degrade_reasons": json.loads(r["degrade_reasons_json"] or "[]"),
                "extraction_status": r["extraction_status"],
                "parse_status": r["parse_status"],
                "created_at": r["created_at"],
                "resolved_at": r["resolved_at"],
            }
            for r in rows
        ]
        return {"items": items, "total": total, "limit": limit, "offset": offset}

    @app.get("/api/stats")
    def stats() -> dict:
        conn = _conn()
        try:
            counts = store.count_review_items_by_status(conn)
        finally:
            conn.close()
        counts["total"] = sum(counts.values())
        return counts

    # --- document detail (REDACTED text only) -------------------------------------

    @app.get("/api/documents/{doc_id}")
    def document_detail(doc_id: str) -> dict:
        conn = _conn()
        try:
            doc = store.get_document(conn, doc_id)
            if doc is None:
                raise HTTPException(status_code=404, detail=f"unknown doc_id: {doc_id}")
            doc_text = store.get_doc_text(conn, doc_id)
            extraction = store.get_extraction(conn, doc_id)
            review = store.get_review_item(conn, doc_id)
            feedback_rows = store.get_feedback_for_doc(conn, doc_id)
        finally:
            conn.close()

        # Privacy: serve redacted_text ONLY — raw_text is never read here.
        result: dict = {
            "doc_id": doc["doc_id"],
            "doc_type": doc["doc_type"],
            "parse_status": doc["parse_status"],
            "parse_error_reason": doc["parse_error_reason"],
            "is_scanned": bool(doc["is_scanned"]),
            "edge_cases": json.loads(doc["edge_cases_json"] or "[]"),
            "created_at": doc["created_at"],
            "redacted_text": doc_text["redacted_text"] if doc_text else "",
            "extraction": None,
            "review_item": _review_item_payload(review),
            "feedback": [
                {
                    "field": f["field"],
                    "corrected_value_json": f["corrected_value_json"],
                    "source": f["source"],
                    "created_at": f["created_at"],
                }
                for f in feedback_rows
            ],
        }
        if extraction is not None:
            try:
                fields = json.loads(extraction["fields_json"])
            except (ValueError, TypeError):
                fields = {}
            try:
                degrade_reasons = json.loads(extraction["degrade_reasons_json"] or "[]")
            except (ValueError, TypeError):
                degrade_reasons = []
            result["extraction"] = {
                "doc_type": extraction["doc_type"],
                "status": extraction["status"],
                "fields": fields,
                "summary": extraction["summary"],
                "self_confidence": extraction["self_confidence"],
                "merged_confidence": extraction["merged_confidence"],
                "route_decision": extraction["route_decision"],
                "degrade_reasons": degrade_reasons,
                "extraction_error_reason": extraction["extraction_error_reason"],
            }
        return result

    # --- review write-back (§4.8) ---------------------------------------------------

    def _resolve(doc_id: str, status: str, note: str = "") -> dict:
        conn = _conn()
        try:
            if store.get_document(conn, doc_id) is None:
                raise HTTPException(status_code=404, detail=f"unknown doc_id: {doc_id}")
            if store.get_review_item(conn, doc_id) is None:
                raise HTTPException(
                    status_code=404, detail=f"{doc_id} is not in the review queue"
                )
            if not store.resolve_review_item(conn, doc_id, status, note):
                raise HTTPException(
                    status_code=409, detail=f"{doc_id} review item is already resolved"
                )
        finally:
            conn.close()
        return {"doc_id": doc_id, "status": status}

    @app.post("/api/review/{doc_id}/approve")
    def approve(doc_id: str) -> dict:
        return _resolve(doc_id, "approved")

    @app.post("/api/review/{doc_id}/reject")
    def reject(doc_id: str) -> dict:
        return _resolve(doc_id, "rejected")

    @app.post("/api/review/{doc_id}/correct")
    def correct(doc_id: str, body: CorrectRequest) -> dict:
        conn = _conn()
        try:
            if store.get_document(conn, doc_id) is None:
                raise HTTPException(status_code=404, detail=f"unknown doc_id: {doc_id}")
            if store.get_review_item(conn, doc_id) is None:
                raise HTTPException(
                    status_code=404, detail=f"{doc_id} is not in the review queue"
                )
            extraction = store.get_extraction(conn, doc_id)
            if extraction is None:
                raise HTTPException(
                    status_code=409,
                    detail=f"{doc_id} has no extraction to correct (parse_error doc)",
                )
            try:
                fields = json.loads(extraction["fields_json"])
            except (ValueError, TypeError):
                fields = {}
            if not isinstance(fields, dict):
                fields = {}
            fields.update(body.fields)  # merge corrected values over existing ones
            corrected_json = json.dumps(fields, ensure_ascii=False)
            if not store.update_extraction_fields(conn, doc_id, corrected_json):
                raise HTTPException(status_code=409, detail=f"{doc_id} has no extraction row")
            for field_name, value in body.fields.items():
                store.insert_feedback(
                    conn, doc_id, field_name,
                    json.dumps(value, ensure_ascii=False), source="review",
                )
            if not store.resolve_review_item(conn, doc_id, "corrected", body.note):
                raise HTTPException(
                    status_code=409, detail=f"{doc_id} review item is already resolved"
                )
        finally:
            conn.close()
        return {"doc_id": doc_id, "status": "corrected", "corrected_fields": list(body.fields)}

    return app


def main() -> None:
    """Start uvicorn on WEB_PORT (default 8100) — ``uv run python -m web.app``."""
    import uvicorn

    port = int(os.environ.get("WEB_PORT", "8100"))
    uvicorn.run(create_app(), host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
