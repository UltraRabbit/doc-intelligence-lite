"""FastAPI human-review queue for Doc Intelligence Lite (DESIGN.md §4.8, M4).

Single-page web app (no frontend build step): queue list → document detail
(REDACTED text only) → field-level correction → approve/correct/reject write-back
into ``review_items`` + ``feedback``. The privacy contract: ``raw_text`` never
leaves the SQLite file — every endpoint serves ``doc_text.redacted_text``.
"""
