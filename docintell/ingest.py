"""Document ingestion stage (DESIGN.md §4.1, first pipeline box).

Responsibility: register synthetic/generated documents into the SQLite
``documents`` table (and verify their datagen registry sidecars exist).
Real ingest wiring lands in milestone M1 (datagen) / M2.
"""

from __future__ import annotations


def ingest_document(doc_id: str, file_path: str) -> None:
    """Register one document into the store. Placeholder — implemented in a later milestone."""
    raise NotImplementedError("ingest lands in milestone M1/M2 (DESIGN.md §8)")
