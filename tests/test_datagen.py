"""M1 datagen tests (DESIGN.md §4.3): tiny runs, registry, gold set, determinism.

Runs are deliberately small (6 docs/type) to keep the suite fast; the full
300-doc run is covered by ``datagen.verify`` acceptance, not pytest.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagen.generate import DOC_TYPES, run_generate
from datagen.verify import run_verify

KNOWN_EDGE_CATEGORIES = {
    "missing_required",
    "format_anomaly",
    "pii_in_freetext",
    "scanned",
    "contradiction",
    "multi_place_pii",
}


@pytest.fixture()
def tiny_run(tmp_path: Path) -> dict:
    """A small deterministic generation run into tmp dirs."""
    out = tmp_path / "docs"
    db = tmp_path / "data" / "docintell.db"
    db.parent.mkdir(parents=True)
    gold = tmp_path / "gold"
    manifest = run_generate(
        seed=7,
        count=6,
        anchor_date="2026-06-01",
        out_dir=out,
        db_path=db,
        gold_dir=gold,
    )
    return {"out": out, "db": db, "gold": gold, "manifest": manifest}


def _db_rows(db_path: Path) -> list:
    from docintell import store

    conn = store.get_conn(db_path)
    rows = conn.execute("SELECT * FROM documents ORDER BY doc_id").fetchall()
    conn.close()
    return rows


def test_file_and_db_counts(tiny_run: dict) -> None:
    pdfs = list(tiny_run["out"].glob("*.pdf"))
    assert len(pdfs) == 3 * 6
    rows = _db_rows(tiny_run["db"])
    assert len(rows) == 18
    assert all(row["parse_status"] == "pending" for row in rows)
    assert all(row["doc_type"] is None for row in rows)  # NULL by design at intake
    per_type: dict[str, int] = {}
    for row in rows:
        prefix = row["doc_id"].split("-", 1)[0]
        per_type[prefix] = per_type.get(prefix, 0) + 1
    assert per_type == {"CF": 6, "MR": 6, "DS": 6}
    assert {Path(row["file_path"]).name for row in rows} == {p.name for p in pdfs}


def test_pii_registry_populated(tiny_run: dict) -> None:
    from docintell import store

    conn = store.get_conn(tiny_run["db"])
    rows = conn.execute("SELECT * FROM pii_registry").fetchall()
    doc_ids = {row["doc_id"] for row in conn.execute("SELECT doc_id FROM documents")}
    conn.close()
    assert len(rows) > 0
    assert {row["doc_id"] for row in rows} <= doc_ids
    assert all(row["span_type"] and row["value"] for row in rows)


def test_gold_manifest_valid(tiny_run: dict) -> None:
    manifest = tiny_run["manifest"]
    assert manifest["total_docs"] == 18
    assert manifest["gold_total"] == 18  # min(30, count=6) per type
    for doc_type in DOC_TYPES:
        entries = json.loads((tiny_run["gold"] / f"{doc_type}.json").read_text())
        assert len(entries) == 6
        assert manifest["gold"][doc_type]["count"] == 6
        for entry in entries:
            assert entry["doc_type"] == doc_type
            assert set(entry["expected_fields"])  # non-empty field ground truth
            assert (tiny_run["out"] / entry["file"]).exists()
    assert (tiny_run["gold"] / "manifest.json").exists()


def test_edge_case_markers_known(tiny_run: dict) -> None:
    rows = _db_rows(tiny_run["db"])
    seen: set[str] = set()
    for row in rows:
        for ec in json.loads(row["edge_cases_json"]):
            cat = ec.split(":", 1)[0]
            assert cat in KNOWN_EDGE_CATEGORIES
            seen.add(cat)
        if row["is_scanned"]:
            assert row["doc_id"].split("-")[0]  # sanity
            assert Path(row["file_path"]).name.endswith("_scan.pdf")
            assert "scanned" in json.loads(row["edge_cases_json"])
    # With 18 docs the injected mix is small but must be recorded consistently
    # with the manifest (verify enforces exact equality).
    manifest_counts = tiny_run["manifest"]["edge_case_counts"]
    assert set(manifest_counts) <= KNOWN_EDGE_CATEGORIES
    assert sum(manifest_counts.values()) >= len(seen)


def test_verify_passes_on_tiny_run(tiny_run: dict) -> None:
    ok, lines = run_verify(tiny_run["out"], tiny_run["db"], tiny_run["gold"])
    assert ok, "\n".join(lines)


def test_determinism_same_seed_identical_bytes(tmp_path: Path) -> None:
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    run_generate(
        seed=99,
        count=4,
        anchor_date="2026-01-15",
        out_dir=out_a,
        db_path=tmp_path / "a.db",
        gold_dir=tmp_path / "gold_a",
    )
    run_generate(
        seed=99,
        count=4,
        anchor_date="2026-01-15",
        out_dir=out_b,
        db_path=tmp_path / "b.db",
        gold_dir=tmp_path / "gold_b",
    )
    files_a = sorted(out_a.glob("*.pdf"))
    files_b = sorted(out_b.glob("*.pdf"))
    assert len(files_a) == len(files_b) == 12
    for fa, fb in zip(files_a, files_b, strict=True):
        assert fa.name == fb.name
        assert fa.read_bytes() == fb.read_bytes(), f"{fa.name} differs across runs"
    # Gold ground truth is deterministic too.
    for doc_type in DOC_TYPES:
        assert (tmp_path / "gold_a" / f"{doc_type}.json").read_bytes() == (
            tmp_path / "gold_b" / f"{doc_type}.json"
        ).read_bytes()
