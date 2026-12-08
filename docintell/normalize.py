"""Value normalization for extracted fields (DESIGN.md §4.2/§4.9, milestone M3).

Pure functions — no I/O, no LLM — so the SAME normalization is reused by:

- M3 (``docintell/extract.py``): normalize the LLM-extracted fields before they
  are persisted to ``extractions.fields_json``;
- M5 (``eval/run_eval.py``): normalize the gold ``expected_fields`` and the
  extracted fields before comparison, so field-level P/R/F1 is apples-to-apples
  (dates → ISO, amounts → plain float, codes → uppercase).

Tolerance philosophy (§4.2 format-anomaly edge case): extraction validation does
NOT reject odd formats ("$4,153.04", "Apr 4, 1982", "04/12/1982"); the anomaly
is tolerated at THIS layer, which rewrites it to the canonical form. A value
that cannot be normalized here keeps its original string (and is thereby a
mismatch candidate at eval / a format-anomaly degrade signal for M4).
"""

from __future__ import annotations

import re
from datetime import date

# --- field roles (which extracted field takes which normalization) --------------

DATE_FIELDS = frozenset(
    {
        "patient_dob",  # CLAIM_FORM, DIAGNOSIS_SUMMARY
        "claim_date",  # CLAIM_FORM
        "service_date_from",  # MEDICAL_RECEIPT
        "service_date_to",  # MEDICAL_RECEIPT
        "onset_date",  # DIAGNOSIS_SUMMARY
    }
)

AMOUNT_FIELDS = frozenset({"amount_claimed", "total_amount"})

CODE_FIELDS = frozenset({"diagnosis_code", "diagnosis_codes"})

# line-item numeric sub-fields (MEDICAL_RECEIPT)
LINE_ITEM_AMOUNT_FIELDS = frozenset({"unit_price", "line_total"})
LINE_ITEM_QTY_FIELDS = frozenset({"qty"})

_MONTH_NAMES = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_NAME_RE = re.compile(
    r"([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})"  # Apr 4, 1982
    r"|(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})",  # 4 Apr 1982
    re.IGNORECASE,
)
_NUMERIC_DATE_RE = re.compile(r"(\d{1,4})[/.-](\d{1,2})[/.-](\d{1,4})")
_CURRENCY_RE = re.compile(r"[$€£¥]|USD|EUR|GBP|JPY", re.IGNORECASE)


# --- scalar normalizers -----------------------------------------------------------


def normalize_date(value: object) -> str | None:
    """Normalize a date to ISO ``YYYY-MM-DD``; ``None`` when not a recognizable date.

    Accepted shapes (the datagen format-anomaly variants plus the obvious ones):

    - ``1990-01-01`` / ``1990/01/01`` / ``1990.01.01`` (year first)
    - ``01/02/1990`` / ``01-02-1990`` — day-first (datagen's ``%d/%m/%Y``
      convention; the ambiguity is documented, not guessed per-value)
    - ``Apr 4, 1982`` / ``April 4, 1982`` / ``4 Apr 1982`` / ``4th April 1982``

    Redaction tokens (``[DOB]`` …) and anything else return ``None`` — the
    caller keeps the original value rather than inventing one.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or text.startswith("["):
        return None

    m = _NUMERIC_DATE_RE.fullmatch(text)
    if m:
        a, b, c = (int(g) for g in m.groups())
        if len(m.group(1)) == 4:  # year first: 1990/01/01
            year, month, day = a, b, c
        else:  # day first: 01/02/1990 (datagen convention)
            day, month, year = a, b, c
        return _iso_or_none(year, month, day)

    m = _MONTH_NAME_RE.fullmatch(text)
    if m:
        if m.group(1):  # "Apr 4, 1982"
            month_name, day, year = m.group(1), int(m.group(2)), int(m.group(3))
        else:  # "4 Apr 1982"
            day, month_name, year = int(m.group(4)), m.group(5), int(m.group(6))
        month = _MONTH_NAMES.get(month_name[:3].lower())
        if month is None:
            return None
        return _iso_or_none(year, month, day)

    return None


def _iso_or_none(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def normalize_amount(value: object) -> float | None:
    """Normalize a monetary amount to a plain ``float``; ``None`` when not numeric.

    Handles the datagen format-anomaly shapes: currency symbols (``$4,153.04``),
    thousand separators (``4,153.04``), currency codes (``USD 100``), surrounding
    whitespace, and accounting negatives (``(1,234.00)`` → ``-1234.0``).
    Numbers pass through as ``float``.
    """
    if isinstance(value, bool):  # bool is an int subclass — never an amount
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    text = _CURRENCY_RE.sub("", value).strip()
    text = text.replace(",", "").replace(" ", "")
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1]
    if not text:
        return None
    try:
        amount = float(text)
    except ValueError:
        return None
    return -amount if negative else amount


def normalize_code(value: object) -> str | None:
    """Normalize an ICD-10-style code: trimmed + uppercase (``l30.9`` → ``L30.9``)."""
    if not isinstance(value, str):
        return None
    code = value.strip().upper()
    return code or None


# --- whole-fields normalization ----------------------------------------------------


def _keep(original: object, normalized: object) -> object:
    """Normalization never drops data: un-normalizable values keep the original."""
    return normalized if normalized is not None else original


def normalize_fields(doc_type: str, fields: dict) -> dict:
    """Normalize every extractable field of one document's field dict.

    Returns a NEW dict; the input is not mutated. Fields not listed here (or
    ``None``) pass through unchanged. Amounts/dates/codes that fail to
    normalize keep their original value — normalization never drops data (and
    an un-normalized value is a format-anomaly signal for M4 / a mismatch
    candidate at M5 eval).

    This is the single normalization point M3 persists and M5 evaluates against.
    """
    out: dict = {}
    for key, value in fields.items():
        if key in DATE_FIELDS and isinstance(value, str):
            out[key] = _keep(value, normalize_date(value))
        elif key in AMOUNT_FIELDS and value is not None:
            out[key] = _keep(value, normalize_amount(value))
        elif key in CODE_FIELDS:
            if isinstance(value, list):
                out[key] = [
                    _keep(v, normalize_code(v)) if isinstance(v, str) else v
                    for v in value
                ]
            elif isinstance(value, str):
                out[key] = _keep(value, normalize_code(value))
            else:
                out[key] = value
        elif key == "line_items" and isinstance(value, list):
            out[key] = [_normalize_line_item(item) for item in value]
        else:
            out[key] = value
    return out


def _normalize_line_item(item: object) -> object:
    """Normalize one receipt line item (qty → float, prices → float)."""
    if not isinstance(item, dict):
        return item
    out: dict = {}
    for key, value in item.items():
        if key in LINE_ITEM_QTY_FIELDS:
            out[key] = normalize_amount(value)
        elif key in LINE_ITEM_AMOUNT_FIELDS:
            out[key] = normalize_amount(value) if value is not None else value
        else:
            out[key] = value
    return out
