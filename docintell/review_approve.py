"""CLI bulk-approve shortcut for the review queue (DESIGN.md §4.8, optional).

The web review page is the primary review surface; this CLI exists as the
"batch approve" shortcut for demos/triage: mark pending review items approved
without opening the page. Corrections (field edits + feedback rows) stay in the
web flow — this tool only approves.

    uv run python -m docintell.review_approve --doc-id CF-000042
    uv run python -m docintell.review_approve --all-pending [--note TEXT]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from docintell import store
from docintell.config import Settings


def approve_pending(
    conn,
    *,
    doc_id: str | None = None,
    all_pending: bool = False,
    note: str = "bulk-approved via review_approve CLI",
) -> int:
    """Resolve pending review items as approved; returns the number resolved.

    Exactly one of ``doc_id`` / ``all_pending`` selects the scope. Already
    resolved items are skipped (``resolve_review_item`` only moves PENDING rows).
    """
    if doc_id is not None:
        return int(store.resolve_review_item(conn, doc_id, "approved", note))
    resolved = 0
    rows, _ = store.list_review_items(conn, status="pending", limit=10_000)
    for row in rows:
        if store.resolve_review_item(conn, row["doc_id"], "approved", note):
            resolved += 1
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bulk-approve pending review-queue items (CLI shortcut, §4.8)."
    )
    parser.add_argument("--db", default=None, help="SQLite path (default: settings DB_PATH)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--doc-id", default=None, help="approve the pending item of one document")
    group.add_argument(
        "--all-pending",
        action="store_true",
        help="approve EVERY pending review item (demo/triage shortcut)",
    )
    parser.add_argument("--note", default="bulk-approved via review_approve CLI")
    args = parser.parse_args(argv)

    db_path = args.db or Settings.from_env().db_path
    if not Path(db_path).exists():
        print(f"error: database not found: {db_path} (run ingest + extract + route first)",
              file=sys.stderr)
        return 1

    conn = store.init_db(db_path)
    try:
        resolved = approve_pending(
            conn, doc_id=args.doc_id, all_pending=args.all_pending, note=args.note
        )
    finally:
        conn.close()
    print(f"Approved {resolved} review item(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
