"""Synthetic document generator (DESIGN.md §4.3, milestone M1).

Generates three claim-scenario document types as text-layer PDFs (fpdf2),
rasterizes a ~10% subset into image-only "scanned" PDFs (pymupdf), registers
every injected PII occurrence into the ``pii_registry`` table (ground truth for
PII evaluation), inserts ``documents`` rows, and dumps a gold evaluation set
(30 docs/type by default) with a manifest.

Determinism: one ``random.Random(seed)`` stream, fixed PDF metadata
(author/creator/producer/creation date derived from ``--anchor-date``), so the
same seed + anchor + count → byte-identical PDFs.

Usage:
    uv run python -m datagen.generate [--seed 42] [--count 100]
        [--anchor-date 2026-12-01] [--out data/docs] [--db data/docintell.db]
        [--gold-dir eval/gold]

Decisions (documented per task):
- ``documents.doc_type`` is left NULL on purpose: the pipeline must classify
  the document (that is what the classification eval measures). The expected
  type lives in the gold set instead.
- Scanned docs are marked twice: filename suffix ``_scan`` and the
  ``documents.is_scanned`` column (plus a ``scanned`` entry in
  ``documents.edge_cases_json``).
- All PII is fictional (word pools in ``datagen/pools.py``); every occurrence
  is registered in ``pii_registry`` with its location.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from io import BytesIO
from pathlib import Path

import pymupdf
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from datagen import pools
from docintell import store

DOC_TYPES = ("CLAIM_FORM", "MEDICAL_RECEIPT", "DIAGNOSIS_SUMMARY")
DOC_ID_PREFIX = {"CLAIM_FORM": "CF", "MEDICAL_RECEIPT": "MR", "DIAGNOSIS_SUMMARY": "DS"}

DEFAULT_SEED = 42
DEFAULT_COUNT = 100
# Fixed default anchor keeps default runs reproducible across days; override with
# --anchor-date to shift all "today"-relative dates.
DEFAULT_ANCHOR_DATE = "2026-12-01"
GOLD_PER_TYPE = 30

PDF_AUTHOR = "DocIntell Datagen (synthetic data - no real persons)"
PDF_CREATOR = "docintell/datagen.generate"
PDF_PRODUCER = "fpdf2 + pymupdf (synthetic)"

# Injection rates (DESIGN.md §4.3 edge-case table; recorded in the manifest).
EDGE_RATES = {
    "missing_required": 0.10,
    "format_anomaly": 0.15,
    "pii_in_freetext": 0.20,
    "scanned": 0.10,
    "contradiction": 0.08,  # MEDICAL_RECEIPT only (date range / line totals)
    "multi_place_pii": 0.12,
}

REQUIRED_FIELDS = {
    "CLAIM_FORM": [
        "claim_id",
        "policy_number",
        "patient_name",
        "patient_dob",
        "claim_date",
        "provider_name",
        "diagnosis_codes",
        "procedure_description",
        "amount_claimed",
    ],
    "MEDICAL_RECEIPT": [
        "receipt_no",
        "facility_name",
        "patient_name",
        "insurance_id",
        "service_date_from",
        "service_date_to",
        "line_items",
        "total_amount",
    ],
    "DIAGNOSIS_SUMMARY": [
        "patient_name",
        "patient_dob",
        "mrn",
        "diagnosis_code",
        "diagnosis_text",
        "onset_date",
        "provider_name",
        "notes",
    ],
}

MISSING_PLACEHOLDER = "(field not provided)"


@dataclass
class GenDoc:
    """One generated document plus its ground truth."""

    doc_id: str
    doc_type: str
    file_path: str
    scanned: bool
    edge_cases: list[str]
    expected_fields: dict
    pii: list[tuple[str, str, str]]  # (span_type, value, location)
    pdf_bytes: bytes

    @property
    def categories(self) -> set[str]:
        """Edge-case categories (marker prefix before ':')."""
        return {ec.split(":", 1)[0] for ec in self.edge_cases}


# --- formatting helpers ------------------------------------------------------


def _fmt_date(d: date, anomaly: bool, rng: random.Random) -> str:
    """Render a date; ``anomaly`` mixes in non-ISO formats (format-anomaly edge)."""
    if not anomaly:
        return d.isoformat()
    style = rng.choice(["long", "dmy"])
    if style == "long":
        return f"{d.strftime('%b')} {d.day}, {d.year}"
    return f"{d.day:02d}/{d.month:02d}/{d.year}"


def _fmt_amount(v: float, anomaly: bool) -> str:
    """Render an amount; anomaly adds currency symbol + thousand separators."""
    return f"${v:,.2f}" if anomaly else f"{v:.2f}"


# --- PDF construction --------------------------------------------------------


def _new_pdf(title: str, creation_dt: datetime) -> FPDF:
    """FPDF with fully fixed metadata → deterministic bytes for identical content."""
    pdf = FPDF()
    pdf.set_title(title)
    pdf.set_author(PDF_AUTHOR)
    pdf.set_creator(PDF_CREATOR)
    pdf.set_producer(PDF_PRODUCER)
    pdf.set_creation_date(creation_dt)
    pdf.set_keywords("synthetic; sample-data")
    pdf.add_page()
    return pdf


def _field_row(pdf: FPDF, label: str, value: str) -> None:
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(52, 7, label + ":")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, value, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _free_text(pdf: FPDF, text: str, height: float = 5) -> None:
    """Full-width free-text block (procedure / notes / memos / footers).

    fpdf2's ``multi_cell`` defaults to ``new_x=XPos.RIGHT``, leaving the cursor
    at the right margin — any cell drawn afterwards would render off-page
    (M1 datagen layout bug, fixed in M2). Always reset to the left margin.
    """
    pdf.multi_cell(0, height, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _letterhead(pdf: FPDF, org: str, doc_title: str) -> None:
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 9, org, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(
        0, 5, "Fictional organization - synthetic sample data",
        align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT,
    )
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, doc_title, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)


def _rasterize_to_scan(pdf_bytes: bytes, title: str, creation_dt: datetime) -> bytes:
    """Render a text-layer PDF to an image-only PDF (simulated scan, §4.3/§4.4).

    pymupdf rasterizes at 150 dpi in grayscale (scan-like); fpdf2 then wraps the
    bitmap in a fresh PDF with the same fixed metadata, keeping determinism.
    """
    src = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    page = src[0]
    w_mm = page.rect.width * 25.4 / 72.0
    h_mm = page.rect.height * 25.4 / 72.0
    pix = page.get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
    png_bytes = pix.tobytes("png")
    src.close()
    out = _new_pdf(title, creation_dt)
    out.add_page(format=(round(w_mm, 2), round(h_mm, 2)))
    out.image(BytesIO(png_bytes), 0, 0, round(w_mm, 2), round(h_mm, 2))
    return bytes(out.output())


# --- per-type builders -------------------------------------------------------


def _pick_identity(rng: random.Random, anchor: date) -> dict:
    first = rng.choice(pools.FIRST_NAMES)
    last = rng.choice(pools.LAST_NAMES)
    return {
        "name": f"{first} {last}",
        "dob": anchor - timedelta(days=rng.randint(7300, 27000)),  # ~20–74 y/o
        "phone": f"555-{rng.randint(0, 9999):04d}",  # fictional 555 exchange
        "email": f"{first.lower()}.{last.lower()}@mail.example",  # reserved TLD
        "address": (
            f"{rng.randint(10, 999)} {rng.choice(pools.STREET_NAMES)}, "
            f"{rng.choice(pools.CITIES)}"
        ),
    }


def _roll_edges(rng: random.Random, doc_type: str) -> dict:
    """Independent edge-case rolls (fixed order → deterministic)."""
    edges: dict = {"missing": None, "fmt": None, "freetext_pii": False}
    if rng.random() < EDGE_RATES["missing_required"]:
        edges["missing"] = rng.choice(REQUIRED_FIELDS[doc_type])
    if rng.random() < EDGE_RATES["format_anomaly"]:
        edges["fmt"] = rng.choice(["dates", "amounts", "both"])
    if rng.random() < EDGE_RATES["pii_in_freetext"]:
        edges["freetext_pii"] = True
    if doc_type == "MEDICAL_RECEIPT" and rng.random() < EDGE_RATES["contradiction"]:
        edges["contradiction"] = rng.choice(["service_dates", "line_total"])
    else:
        edges["contradiction"] = None
    edges["multi_place_pii"] = rng.random() < EDGE_RATES["multi_place_pii"]
    return edges


def _build_claim_form(
    rng: random.Random, seq: int, anchor: date, ident: dict, edges: dict
) -> GenDoc:
    doc_id = f"{DOC_ID_PREFIX['CLAIM_FORM']}-{seq:06d}"
    missing = edges["missing"]
    fmt_dates = edges["fmt"] in ("dates", "both")
    fmt_amounts = edges["fmt"] in ("amounts", "both")

    claim_id = f"CLM-{anchor.year}-{rng.randint(10000, 99999)}"
    policy_number = f"POL-{rng.randint(10_000_000, 99_999_999)}"
    claim_date = anchor - timedelta(days=rng.randint(1, 90))
    provider = (
        f"{rng.choice(['Dr.', 'NP', 'PA'])} {rng.choice(pools.LAST_NAMES)}, "
        f"{rng.choice(pools.CLINICS)}"
    )
    codes = rng.sample(pools.ICD10, k=rng.randint(1, 3))
    diagnosis_codes = [c for c, _ in codes]
    procedure = rng.choice(pools.PROCEDURES)

    # Registry stores the RENDERED value (ground truth for redaction = what the
    # PDF actually shows); the format-anomaly edge may render DOB non-ISO.
    dob_rendered = _fmt_date(ident["dob"], fmt_dates, rng)
    pii: list[tuple[str, str, str]] = []
    if missing != "patient_name":
        pii.append(("NAME", ident["name"], "patient_name"))
    if missing != "patient_dob":
        pii.append(("DOB", dob_rendered, "patient_dob"))
    if missing != "policy_number":
        pii.append(("ID_NO", policy_number, "policy_number"))

    description = f"{procedure}; post-visit follow-up instructed as scheduled."
    if edges["freetext_pii"]:
        style = rng.choice(["phone", "address"])
        if style == "phone":
            description += f" Patient can be reached at {ident['phone']} for scheduling."
            pii.append(("PHONE", ident["phone"], "procedure_description"))
        else:
            description += f" Records were mailed to {ident['address']}."
            pii.append(("ADDRESS", ident["address"], "procedure_description"))

    amount = round(rng.uniform(200.0, 9000.0), 2)

    edge_cases: list[str] = []
    if missing:
        edge_cases.append(f"missing_required:{missing}")
    if edges["fmt"]:
        edge_cases.append(f"format_anomaly:{edges['fmt']}")
    if edges["freetext_pii"]:
        edge_cases.append("pii_in_freetext")
    if edges["multi_place_pii"]:
        edge_cases.append("multi_place_pii")

    pdf = _new_pdf("Claim Form", _creation(anchor))
    _letterhead(pdf, pools.INSURER_NAME, "CLAIM FORM")
    rows = [
        ("Claim ID", None if missing == "claim_id" else claim_id),
        ("Policy Number", None if missing == "policy_number" else policy_number),
        ("Patient Name", None if missing == "patient_name" else ident["name"]),
        (
            "Date of Birth",
            None if missing == "patient_dob" else dob_rendered,
        ),
        (
            "Claim Date",
            None if missing == "claim_date" else _fmt_date(claim_date, fmt_dates, rng),
        ),
        ("Provider", None if missing == "provider_name" else provider),
        (
            "Diagnosis Codes (ICD-10)",
            None if missing == "diagnosis_codes" else ", ".join(diagnosis_codes),
        ),
    ]
    for label, value in rows:
        if value is None:
            continue
        _field_row(pdf, label, value)

    if missing != "procedure_description":
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(52, 7, "Procedure:")
        pdf.set_font("Helvetica", "", 10)
        _free_text(pdf, description, height=6)
    if missing != "amount_claimed":
        _field_row(pdf, "Amount Claimed", _fmt_amount(amount, fmt_amounts))
    if edges["multi_place_pii"] and missing != "patient_name":
        pdf.ln(2)
        pdf.set_font("Helvetica", "I", 9)
        _free_text(pdf, f"Submitted on behalf of patient: {ident['name']}")
        pii.append(("NAME", ident["name"], "footer"))

    expected = {
        "claim_id": None if missing == "claim_id" else claim_id,
        "policy_number": None if missing == "policy_number" else policy_number,
        "patient_name": None if missing == "patient_name" else ident["name"],
        "patient_dob": None if missing == "patient_dob" else ident["dob"].isoformat(),
        "claim_date": None if missing == "claim_date" else claim_date.isoformat(),
        "provider_name": None if missing == "provider_name" else provider,
        "diagnosis_codes": None if missing == "diagnosis_codes" else diagnosis_codes,
        "procedure_description": (
            None if missing == "procedure_description" else description
        ),
        "amount_claimed": None if missing == "amount_claimed" else amount,
    }
    return GenDoc(
        doc_id=doc_id,
        doc_type="CLAIM_FORM",
        file_path="",  # filled by caller
        scanned=False,
        edge_cases=edge_cases,
        expected_fields=expected,
        pii=pii,
        pdf_bytes=bytes(pdf.output()),
    )


def _build_medical_receipt(
    rng: random.Random, seq: int, anchor: date, ident: dict, edges: dict
) -> GenDoc:
    doc_id = f"{DOC_ID_PREFIX['MEDICAL_RECEIPT']}-{seq:06d}"
    missing = edges["missing"]
    fmt_dates = edges["fmt"] in ("dates", "both")
    fmt_amounts = edges["fmt"] in ("amounts", "both")

    receipt_no = f"RCP-{anchor.year}-{rng.randint(10000, 99999)}"
    facility = rng.choice(pools.FACILITIES)
    insurance_id = f"INS-{rng.randint(1_000_000, 9_999_999)}"
    service_from = anchor - timedelta(days=rng.randint(5, 120))
    service_to = service_from + timedelta(days=rng.randint(0, 5))

    contradiction = edges["contradiction"]
    if contradiction == "service_dates":
        # Cross-field contradiction: end before start (only ever injected into
        # an otherwise consistent doc — the default generation is consistent).
        service_to = service_from - timedelta(days=rng.randint(1, 10))

    n_items = rng.randint(1, 5)
    line_items = []
    for desc, lo, hi in rng.sample(pools.LINE_ITEM_CATALOG, k=n_items):
        qty = rng.randint(1, 5)
        unit = round(rng.uniform(lo, hi), 2)
        line_total = round(qty * unit, 2)
        line_items.append(
            {"description": desc, "qty": qty, "unit_price": unit, "line_total": line_total}
        )
    if contradiction == "line_total" and line_items:
        idx = rng.randrange(len(line_items))
        item = line_items[idx]
        item["line_total"] = round(item["qty"] * item["unit_price"] + rng.uniform(50, 300), 2)
    total = round(sum(li["line_total"] for li in line_items), 2)

    pii: list[tuple[str, str, str]] = []
    if missing != "patient_name":
        pii.append(("NAME", ident["name"], "patient_name"))
    if missing != "insurance_id":
        pii.append(("ID_NO", insurance_id, "insurance_id"))

    edge_cases: list[str] = []
    if missing:
        edge_cases.append(f"missing_required:{missing}")
    if edges["fmt"]:
        edge_cases.append(f"format_anomaly:{edges['fmt']}")
    if contradiction:
        edge_cases.append(f"contradiction:{contradiction}")
    if edges["multi_place_pii"]:
        edge_cases.append("multi_place_pii")

    note_text = ""
    if edges["freetext_pii"]:
        # Check the TEMPLATE for placeholders — after .format() they are gone.
        template = rng.choice(pools.NOTE_TEMPLATES_PII)
        note_text = template.format(
            phone=ident["phone"], name=ident["name"], email=ident["email"]
        )
        if "{phone}" in template:
            pii.append(("PHONE", ident["phone"], "memo"))
        if "{email}" in template:
            pii.append(("EMAIL", ident["email"], "memo"))
        if "{name}" in template:
            pii.append(("NAME", ident["name"], "memo"))
        edge_cases.append("pii_in_freetext")

    pdf = _new_pdf("Medical Receipt", _creation(anchor))
    _letterhead(pdf, facility, "MEDICAL RECEIPT")
    rows = [
        ("Receipt No", None if missing == "receipt_no" else receipt_no),
        ("Patient Name", None if missing == "patient_name" else ident["name"]),
        ("Insurance ID", None if missing == "insurance_id" else insurance_id),
        (
            "Service From",
            None if missing == "service_date_from" else _fmt_date(service_from, fmt_dates, rng),
        ),
        (
            "Service To",
            None if missing == "service_date_to" else _fmt_date(service_to, fmt_dates, rng),
        ),
    ]
    for label, value in rows:
        if value is None:
            continue
        _field_row(pdf, label, value)

    if missing != "line_items":
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(88, 6, "Description")
        pdf.cell(14, 6, "Qty", align="C")
        pdf.cell(30, 6, "Unit Price", align="R")
        pdf.cell(30, 6, "Line Total", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        for li in line_items:
            pdf.cell(88, 6, li["description"])
            pdf.cell(14, 6, str(li["qty"]), align="C")
            pdf.cell(30, 6, _fmt_amount(li["unit_price"], fmt_amounts), align="R")
            pdf.cell(
                30, 6, _fmt_amount(li["line_total"], fmt_amounts),
                align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT,
            )

    if missing != "total_amount":
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(132, 7, "Total Amount")
        pdf.cell(
            30, 7, _fmt_amount(total, fmt_amounts),
            align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT,
        )

    if note_text:
        pdf.ln(2)
        pdf.set_font("Helvetica", "I", 9)
        _free_text(pdf, f"Memo: {note_text}")
    if edges["multi_place_pii"] and missing != "patient_name":
        pdf.ln(1)
        pdf.set_font("Helvetica", "I", 9)
        _free_text(pdf, f"Billing inquiries: patient {ident['name']} ({insurance_id})")
        if missing != "insurance_id":
            pii.append(("ID_NO", insurance_id, "footer"))
        pii.append(("NAME", ident["name"], "footer"))

    expected = {
        "receipt_no": None if missing == "receipt_no" else receipt_no,
        "facility_name": None if missing == "facility_name" else facility,
        "patient_name": None if missing == "patient_name" else ident["name"],
        "insurance_id": None if missing == "insurance_id" else insurance_id,
        "service_date_from": (
            None if missing == "service_date_from" else service_from.isoformat()
        ),
        "service_date_to": None if missing == "service_date_to" else service_to.isoformat(),
        "line_items": None if missing == "line_items" else line_items,
        "total_amount": None if missing == "total_amount" else total,
    }
    return GenDoc(
        doc_id=doc_id,
        doc_type="MEDICAL_RECEIPT",
        file_path="",
        scanned=False,
        edge_cases=edge_cases,
        expected_fields=expected,
        pii=pii,
        pdf_bytes=bytes(pdf.output()),
    )


def _build_diagnosis_summary(
    rng: random.Random, seq: int, anchor: date, ident: dict, edges: dict
) -> GenDoc:
    doc_id = f"{DOC_ID_PREFIX['DIAGNOSIS_SUMMARY']}-{seq:06d}"
    missing = edges["missing"]
    fmt_dates = edges["fmt"] in ("dates", "both")

    mrn = f"MRN-{rng.randint(100_000, 999_999)}"
    code, code_text = rng.choice(pools.ICD10)
    onset = anchor - timedelta(days=rng.randint(30, 400))
    provider = (
        f"{rng.choice(['Dr.', 'NP', 'PA'])} {rng.choice(pools.LAST_NAMES)}, "
        f"{rng.choice(pools.CLINICS)}"
    )

    notes = " ".join(rng.sample(pools.NOTE_TEMPLATES_PLAIN, k=rng.randint(1, 3)))
    dob_rendered = _fmt_date(ident["dob"], fmt_dates, rng)
    pii: list[tuple[str, str, str]] = []
    if missing != "patient_name":
        pii.append(("NAME", ident["name"], "patient_name"))
    if missing != "patient_dob":
        pii.append(("DOB", dob_rendered, "patient_dob"))
    if missing != "mrn":
        pii.append(("MRN", mrn, "mrn"))

    edge_cases: list[str] = []
    if missing:
        edge_cases.append(f"missing_required:{missing}")
    if edges["fmt"]:
        edge_cases.append(f"format_anomaly:{edges['fmt']}")
    if edges["freetext_pii"]:
        # Check the TEMPLATE for placeholders — after .format() they are gone.
        template = rng.choice(pools.NOTE_TEMPLATES_PII)
        notes = template.format(
            phone=ident["phone"], name=ident["name"], email=ident["email"]
        )
        if "{phone}" in template:
            pii.append(("PHONE", ident["phone"], "notes"))
        if "{email}" in template:
            pii.append(("EMAIL", ident["email"], "notes"))
        if "{name}" in template:
            pii.append(("NAME", ident["name"], "notes"))
        edge_cases.append("pii_in_freetext")
    if edges["multi_place_pii"]:
        edge_cases.append("multi_place_pii")

    pdf = _new_pdf("Diagnosis Summary", _creation(anchor))
    _letterhead(pdf, rng.choice(pools.CLINICS), "DIAGNOSIS SUMMARY")
    rows = [
        ("Patient Name", None if missing == "patient_name" else ident["name"]),
        ("Date of Birth", None if missing == "patient_dob" else dob_rendered),
        ("MRN", None if missing == "mrn" else mrn),
        ("Diagnosis Code", None if missing == "diagnosis_code" else code),
        ("Diagnosis", None if missing == "diagnosis_text" else code_text),
        (
            "Onset Date",
            None if missing == "onset_date" else _fmt_date(onset, fmt_dates, rng),
        ),
        ("Provider", None if missing == "provider_name" else provider),
    ]
    for label, value in rows:
        if value is None:
            continue
        _field_row(pdf, label, value)

    if missing != "notes":
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 7, "Notes:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        _free_text(pdf, notes, height=6)
    if edges["multi_place_pii"] and missing != "patient_name":
        pdf.ln(2)
        pdf.set_font("Helvetica", "I", 9)
        _free_text(pdf, f"Electronically signed - {ident['name']} (patient)")
        pii.append(("NAME", ident["name"], "signature"))

    expected = {
        "patient_name": None if missing == "patient_name" else ident["name"],
        "patient_dob": None if missing == "patient_dob" else ident["dob"].isoformat(),
        "mrn": None if missing == "mrn" else mrn,
        "diagnosis_code": None if missing == "diagnosis_code" else code,
        "diagnosis_text": None if missing == "diagnosis_text" else code_text,
        "onset_date": None if missing == "onset_date" else onset.isoformat(),
        "provider_name": None if missing == "provider_name" else provider,
        "notes": None if missing == "notes" else notes,
    }
    return GenDoc(
        doc_id=doc_id,
        doc_type="DIAGNOSIS_SUMMARY",
        file_path="",
        scanned=False,
        edge_cases=edge_cases,
        expected_fields=expected,
        pii=pii,
        pdf_bytes=bytes(pdf.output()),
    )


def _creation(anchor: date) -> datetime:
    """Fixed PDF creation timestamp derived from the anchor (UTC, deterministic)."""
    return datetime(anchor.year, anchor.month, anchor.day, tzinfo=UTC)


_BUILDERS = {
    "CLAIM_FORM": _build_claim_form,
    "MEDICAL_RECEIPT": _build_medical_receipt,
    "DIAGNOSIS_SUMMARY": _build_diagnosis_summary,
}


# --- gold selection ----------------------------------------------------------


def _select_gold(docs: list[GenDoc], target: int, rng: random.Random) -> list[GenDoc]:
    """Pick ``target`` docs ensuring every edge-case category present is covered."""
    if len(docs) <= target:
        return sorted(docs, key=lambda d: d.doc_id)
    pool = list(docs)
    rng.shuffle(pool)
    selected: list[GenDoc] = []
    chosen_ids: set[str] = set()
    categories = sorted({cat for d in docs for cat in d.categories})
    for cat in categories:
        for d in pool:
            if d.doc_id not in chosen_ids and cat in d.categories:
                selected.append(d)
                chosen_ids.add(d.doc_id)
                break
    for d in pool:
        if len(selected) >= target:
            break
        if d.doc_id not in chosen_ids:
            selected.append(d)
            chosen_ids.add(d.doc_id)
    return sorted(selected[:target], key=lambda d: d.doc_id)


# --- orchestration -----------------------------------------------------------


def run_generate(
    seed: int = DEFAULT_SEED,
    count: int = DEFAULT_COUNT,
    anchor_date: str = DEFAULT_ANCHOR_DATE,
    out_dir: str | Path = "data/docs",
    db_path: str | Path = "data/docintell.db",
    gold_dir: str | Path = "eval/gold",
    gold_per_type: int = GOLD_PER_TYPE,
) -> dict:
    """Generate all documents; returns a summary dict (also written to manifest)."""
    anchor = date.fromisoformat(anchor_date)
    out = Path(out_dir)
    gold = Path(gold_dir)
    out.mkdir(parents=True, exist_ok=True)
    gold.mkdir(parents=True, exist_ok=True)

    # Start clean so a re-run never leaves stale files/rows behind.
    for stale in out.glob("*.pdf"):
        stale.unlink()

    rng = random.Random(seed)
    conn = store.init_db(db_path)

    all_docs: dict[str, list[GenDoc]] = {t: [] for t in DOC_TYPES}
    doc_ids: list[str] = []
    for doc_type in DOC_TYPES:
        builder = _BUILDERS[doc_type]
        for seq in range(1, count + 1):
            ident = _pick_identity(rng, anchor)
            edges = _roll_edges(rng, doc_type)
            scanned = rng.random() < EDGE_RATES["scanned"]
            doc = builder(rng, seq, anchor, ident, edges)
            doc_ids.append(doc.doc_id)

            if scanned:
                doc.scanned = True
                doc.edge_cases.append("scanned")
                doc.pdf_bytes = _rasterize_to_scan(doc.pdf_bytes, doc.doc_type, _creation(anchor))
            filename = f"{doc.doc_id}{'_scan' if scanned else ''}.pdf"
            file_path = (out / filename).resolve()
            doc.file_path = str(file_path)
            file_path.write_bytes(doc.pdf_bytes)

            all_docs[doc_type].append(doc)

    store.delete_documents(conn, doc_ids)
    registry_rows: list[tuple[str, str, str, str]] = []
    for doc_type in DOC_TYPES:
        for doc in all_docs[doc_type]:
            store.insert_document(
                conn,
                doc.doc_id,
                doc.file_path,
                doc_type=None,  # NULL on purpose — pipeline must classify (§4.6/§4.9)
                parse_status="pending",
                is_scanned=doc.scanned,
                edge_cases=doc.edge_cases,
            )
            registry_rows.extend((doc.doc_id, t, v, loc) for t, v, loc in doc.pii)
    store.insert_pii_registry_many(conn, registry_rows)
    conn.close()

    # --- gold set -------------------------------------------------------------
    gold_target = min(gold_per_type, count)
    manifest: dict = {
        "seed": seed,
        "anchor_date": anchor_date,
        "count_per_type": count,
        "total_docs": 3 * count,
        "scanned_count": sum(1 for ts in all_docs.values() for d in ts if d.scanned),
        "edge_case_rates": EDGE_RATES,
        "edge_case_counts": {},
        "gold": {},
        "gold_total": 0,
    }
    cat_counts: dict[str, int] = {}
    for doc_type in DOC_TYPES:
        for doc in all_docs[doc_type]:
            for cat in doc.categories:
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
    manifest["edge_case_counts"] = dict(sorted(cat_counts.items()))

    for doc_type in DOC_TYPES:
        gold_docs = _select_gold(all_docs[doc_type], gold_target, rng)
        # ``file`` is a bare filename (resolved against --docs-dir by verify) so
        # gold JSON stays byte-identical across output directories.
        entries = [
            {
                "doc_id": d.doc_id,
                "doc_type": d.doc_type,
                "scanned": d.scanned,
                "file": Path(d.file_path).name,
                "edge_cases": d.edge_cases,
                "expected_fields": d.expected_fields,
            }
            for d in gold_docs
        ]
        (gold / f"{doc_type}.json").write_text(json.dumps(entries, indent=2) + "\n")
        mix: dict[str, int] = {}
        for d in gold_docs:
            for cat in d.categories:
                mix[cat] = mix.get(cat, 0) + 1
        manifest["gold"][doc_type] = {
            "count": len(gold_docs),
            "edge_mix": dict(sorted(mix.items())),
        }
        manifest["gold_total"] += len(gold_docs)
    (gold / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic claims documents.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="docs per type")
    parser.add_argument("--anchor-date", default=DEFAULT_ANCHOR_DATE, help="ISO date")
    parser.add_argument("--out", default="data/docs", help="PDF output directory")
    parser.add_argument("--db", default="data/docintell.db", help="SQLite path")
    parser.add_argument("--gold-dir", default="eval/gold", help="gold set directory")
    args = parser.parse_args(argv)

    manifest = run_generate(
        seed=args.seed,
        count=args.count,
        anchor_date=args.anchor_date,
        out_dir=args.out,
        db_path=args.db,
        gold_dir=args.gold_dir,
    )
    print(
        f"Generated {manifest['total_docs']} docs "
        f"({manifest['count_per_type']}/type, seed={args.seed}, "
        f"anchor={args.anchor_date}); scanned={manifest['scanned_count']}; "
        f"gold={manifest['gold_total']} -> {args.gold_dir}"
    )
    print(f"Edge-case counts: {manifest['edge_case_counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
