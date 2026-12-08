"""Verification script for the datagen output (milestone M1 acceptance).

Checks, and exits 0 only when all pass:
1. ``documents`` rows match the PDF files on disk (both directions); totals and
   per-type counts are consistent.
2. Scanned ratio is ~10% (tolerance scales with corpus size); scanned docs are
   flagged consistently (column + ``_scan`` filename + ``scanned`` marker).
3. Edge-case counts recomputed from ``documents.edge_cases_json`` match the
   injected counts recorded in ``eval/gold/manifest.json``; categories with a
   documented expected count >= 3 are present.
4. ``pii_registry`` is non-empty and every registered value actually appears in
   the corresponding PDF's extracted text (pymupdf). Image-only (scanned) PDFs
   have no text layer: presence is skipped there and the docs are flagged.
5. Gold set completeness: manifest counts, 30/type (or ``count`` when smaller),
   gold docs exist in DB and on disk, scanned flags agree, expected doc_type
   per gold entry, and the gold edge-case mix covers every category present in
   that type's population (when the gold size allows).

Usage:
    uv run python -m datagen.verify [--docs-dir data/docs] [--db data/docintell.db]
        [--gold-dir eval/gold]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pymupdf

from datagen.generate import DOC_ID_PREFIX, DOC_TYPES, EDGE_RATES, GOLD_PER_TYPE
from docintell import store

TYPE_BY_PREFIX = {v: k for k, v in DOC_ID_PREFIX.items()}


def _strip_ws(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _pdf_text(path: Path) -> str:
    with pymupdf.open(path) as doc:
        return "".join(page.get_text() for page in doc)


def run_verify(
    docs_dir: str | Path = "data/docs",
    db_path: str | Path = "data/docintell.db",
    gold_dir: str | Path = "eval/gold",
) -> tuple[bool, list[str]]:
    """Run all checks; returns (ok, report_lines)."""
    lines: list[str] = []
    ok = True

    def report(name: str, passed: bool, detail: str) -> None:
        nonlocal ok
        ok = ok and passed
        lines.append(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")

    conn = store.get_conn(db_path)
    docs = conn.execute("SELECT * FROM documents ORDER BY doc_id").fetchall()
    registry = conn.execute(
        "SELECT doc_id, span_type, value, location FROM pii_registry ORDER BY id"
    ).fetchall()
    docs_dir = Path(docs_dir)
    gold_dir = Path(gold_dir)

    # 1. DB rows <-> files on disk; per-type counts.
    db_files = {Path(row["file_path"]).name for row in docs}
    disk_files = {p.name for p in docs_dir.glob("*.pdf")}
    report(
        "db_files_match_disk",
        db_files == disk_files,
        f"{len(docs)} rows vs {len(disk_files)} pdfs; "
        f"db-only={sorted(db_files - disk_files)[:3]}, "
        f"disk-only={sorted(disk_files - db_files)[:3]}",
    )
    per_type = {t: 0 for t in DOC_TYPES}
    unknown_ids = []
    for row in docs:
        prefix = row["doc_id"].split("-", 1)[0]
        if prefix in TYPE_BY_PREFIX:
            per_type[TYPE_BY_PREFIX[prefix]] += 1
        else:
            unknown_ids.append(row["doc_id"])
    counts_equal = len(set(per_type.values())) == 1
    report(
        "per_type_counts",
        counts_equal and not unknown_ids,
        f"{per_type}, unknown={unknown_ids[:3]}",
    )
    total = len(docs)
    report(
        "parse_status_pending",
        all(row["parse_status"] == "pending" for row in docs),
        "all rows pending intake",
    )
    report(
        "doc_type_null_at_intake",
        all(row["doc_type"] is None for row in docs),
        "doc_type NULL by design (pipeline classifies)",
    )

    # 2. Scanned ratio + consistent marking.
    scanned_rows = [row for row in docs if row["is_scanned"]]
    ratio = len(scanned_rows) / total if total else 0.0
    tolerance = max(2, round(0.05 * total))
    expected_scanned = round(0.10 * total)
    report(
        "scanned_ratio",
        abs(len(scanned_rows) - expected_scanned) <= tolerance,
        f"{len(scanned_rows)}/{total} = {ratio:.1%} (target ~10%, ±{tolerance})",
    )
    marking_ok = all(
        row["doc_id"] + "_scan.pdf" == Path(row["file_path"]).name
        and "scanned" in json.loads(row["edge_cases_json"] or "[]")
        for row in scanned_rows
    )
    non_scan_ok = all(
        not Path(row["file_path"]).name.endswith("_scan.pdf")
        for row in docs
        if not row["is_scanned"]
    )
    report("scanned_marking", marking_ok and non_scan_ok, "_scan suffix + edge marker agree")

    # 3. Edge-case coverage vs injected counts recorded in the manifest.
    manifest_path = gold_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    db_edge_counts: dict[str, int] = {}
    for row in docs:
        for ec in json.loads(row["edge_cases_json"] or "[]"):
            cat = ec.split(":", 1)[0]
            db_edge_counts[cat] = db_edge_counts.get(cat, 0) + 1
    injected = manifest.get("edge_case_counts", {})
    report(
        "edge_case_counts_match_manifest",
        db_edge_counts == injected,
        f"db={db_edge_counts} manifest={injected}",
    )
    missing_cats = [
        cat
        for cat, rate in EDGE_RATES.items()
        if rate * total >= 3 and db_edge_counts.get(cat, 0) < 1
    ]
    report("edge_case_coverage", not missing_cats, f"missing={missing_cats}")

    # 4. PII registry: non-empty + values present in extracted PDF text.
    report("pii_registry_nonempty", len(registry) > 0, f"{len(registry)} registry rows")
    scanned_ids = {row["doc_id"] for row in scanned_rows}
    text_cache: dict[str, str] = {}
    misses: list[str] = []
    checked = 0
    for row in registry:
        if row["doc_id"] in scanned_ids:
            continue  # image-only: no text layer; skipped and flagged below
        doc_row = conn.execute(
            "SELECT file_path FROM documents WHERE doc_id = ?", (row["doc_id"],)
        ).fetchone()
        if doc_row is None:
            misses.append(f"{row['doc_id']}:no-doc")
            continue
        path = Path(doc_row["file_path"])
        if str(path) not in text_cache:
            text_cache[str(path)] = _strip_ws(_pdf_text(path)) if path.exists() else ""
        checked += 1
        if _strip_ws(row["value"]) not in text_cache[str(path)]:
            misses.append(f"{row['doc_id']}:{row['span_type']}:{row['value']}@{row['location']}")
    report(
        "pii_values_present_in_text",
        not misses,
        f"{checked} checked, {len(misses)} missing" + (f" e.g. {misses[:3]}" if misses else ""),
    )
    scanned_registry = sum(1 for row in registry if row["doc_id"] in scanned_ids)
    lines.append(
        f"INFO  scanned_docs_skipped_for_text_check: {len(scanned_ids)} docs "
        f"({scanned_registry} registry rows) — image-only, routed to VLM OCR (M2)"
    )

    # 5. Gold set completeness.
    gold_ok, gold_detail = _check_gold(gold_dir, docs_dir, conn, docs, per_type)
    report("gold_manifest", gold_ok, gold_detail)

    conn.close()
    return ok, lines


def _check_gold(
    gold_dir: Path,
    docs_dir: Path,
    conn,
    docs: list,
    per_type: dict[str, int],
) -> tuple[bool, str]:
    manifest_path = gold_dir / "manifest.json"
    if not manifest_path.exists():
        return False, "manifest.json missing"
    manifest = json.loads(manifest_path.read_text())
    problems: list[str] = []
    db_by_id = {row["doc_id"]: row for row in docs}

    expected_per_type = min(GOLD_PER_TYPE, min(per_type.values()) if per_type else 0)
    gold_total = 0
    for doc_type in DOC_TYPES:
        path = gold_dir / f"{doc_type}.json"
        if not path.exists():
            problems.append(f"{doc_type}.json missing")
            continue
        entries = json.loads(path.read_text())
        gold_total += len(entries)
        if len(entries) != expected_per_type:
            problems.append(f"{doc_type}: gold={len(entries)} expected={expected_per_type}")
        pop_cats = set()
        for row in docs:
            prefix = row["doc_id"].split("-", 1)[0]
            if TYPE_BY_PREFIX.get(prefix) == doc_type:
                edge_cases = json.loads(row["edge_cases_json"] or "[]")
                pop_cats.update(ec.split(":", 1)[0] for ec in edge_cases)
        gold_cats = set()
        for entry in entries:
            doc_id = entry.get("doc_id")
            row = db_by_id.get(doc_id)
            if row is None:
                problems.append(f"{doc_type}: {doc_id} not in documents table")
                continue
            if entry.get("doc_type") != doc_type:
                problems.append(f"{doc_id}: expected doc_type mismatch")
            if bool(entry.get("scanned")) != bool(row["is_scanned"]):
                problems.append(f"{doc_id}: scanned flag mismatch")
            if not (docs_dir / entry.get("file", "")).exists():
                problems.append(f"{doc_id}: gold file missing on disk")
            for key in ("doc_id", "doc_type", "scanned", "file", "edge_cases", "expected_fields"):
                if key not in entry:
                    problems.append(f"{doc_id}: missing key {key}")
            gold_cats.update(ec.split(":", 1)[0] for ec in entry.get("edge_cases", []))
        if len(entries) >= len(pop_cats) and not pop_cats <= gold_cats:
            missed = sorted(pop_cats - gold_cats)
            problems.append(f"{doc_type}: gold mix misses categories {missed}")
        mix = manifest.get("gold", {}).get(doc_type, {})
        if mix.get("count") != len(entries):
            problems.append(f"{doc_type}: manifest gold count mismatch")

    if manifest.get("gold_total") != gold_total:
        problems.append("manifest gold_total mismatch")
    detail = "; ".join(problems[:4]) if problems else "complete"
    return not problems, f"{gold_total} gold docs; {detail}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify datagen output (M1 acceptance).")
    parser.add_argument("--docs-dir", default="data/docs")
    parser.add_argument("--db", default="data/docintell.db")
    parser.add_argument("--gold-dir", default="eval/gold")
    args = parser.parse_args(argv)

    ok, lines = run_verify(args.docs_dir, args.db, args.gold_dir)
    print("DocIntell datagen verification")
    print("=" * 72)
    for line in lines:
        print(line)
    print("=" * 72)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
