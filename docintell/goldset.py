"""Gold-set loading helper (DESIGN.md §4.9, milestone M5).

The datagen gold set (90 docs: 30 per class) lives in ``eval/gold/`` as one JSON
file per document type plus a manifest. This module is the single place the
runners read it, so ``docintell.ingest --gold`` / ``docintell.extract --gold``
and ``eval/run_eval.py`` all target exactly the same doc_ids.

The gold files contain ground-truth PII values (they ARE the pii_registry
ground truth), which is why ``eval/gold/`` is gitignored — like ``data/``.
"""

from __future__ import annotations

import json
from pathlib import Path

GOLD_TYPES = ("CLAIM_FORM", "MEDICAL_RECEIPT", "DIAGNOSIS_SUMMARY")

DEFAULT_GOLD_DIR = "eval/gold"


def load_gold_docs(gold_dir: str | Path = DEFAULT_GOLD_DIR) -> dict[str, dict]:
    """Load every gold doc entry keyed by ``doc_id``.

    Each entry has ``doc_id``, ``doc_type``, ``scanned``, ``file``,
    ``edge_cases`` and ``expected_fields`` (the datagen-registered ground truth,
    canonical forms: ISO dates, plain floats, uppercase codes).
    """
    gold_dir = Path(gold_dir)
    docs: dict[str, dict] = {}
    for doc_type in GOLD_TYPES:
        path = gold_dir / f"{doc_type}.json"
        if not path.exists():
            raise FileNotFoundError(f"gold file not found: {path}")
        entries = json.loads(path.read_text())
        for entry in entries:
            doc_id = entry["doc_id"]
            if doc_id in docs:
                raise ValueError(f"duplicate gold doc_id across type files: {doc_id}")
            docs[doc_id] = entry
    return docs


def load_gold_doc_ids(gold_dir: str | Path = DEFAULT_GOLD_DIR) -> list[str]:
    """Sorted ``doc_id`` list of the gold set (runner ``--gold`` targeting)."""
    return sorted(load_gold_docs(gold_dir))
