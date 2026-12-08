"""M3 normalization tests (DESIGN.md §4.2/§4.9): dates → ISO, amounts → float,
codes → uppercase, whole-fields normalization. Pure functions, no I/O.

These are the same functions M5 eval reuses, so the datagen format-anomaly
variants (mixed separators, month names, "$"/thousand separators) must all land
on the canonical forms the gold expected_fields already use.
"""

from __future__ import annotations

import pytest

from docintell.normalize import (
    normalize_amount,
    normalize_code,
    normalize_date,
    normalize_fields,
)

# --- dates --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # ISO passthrough
        ("1990-01-01", "1990-01-01"),
        ("1982-04-04", "1982-04-04"),
        # year-first with mixed separators
        ("1990/01/01", "1990-01-01"),
        ("1990.01.01", "1990-01-01"),
        ("1990-1-1", "1990-01-01"),
        # day-first (datagen %d/%m/%Y convention), mixed separators
        ("04/12/1982", "1982-12-04"),
        ("04-12-1982", "1982-12-04"),
        ("4.12.1982", "1982-12-04"),
        ("27/09/2026", "2026-09-27"),
        # month names (datagen "long" anomaly style), both orders
        ("Apr 4, 1982", "1982-04-04"),
        ("April 4, 1982", "1982-04-04"),
        ("Sep 27, 2026", "2026-09-27"),
        ("4 Apr 1982", "1982-04-04"),
        ("4th April 1982", "1982-04-04"),
        ("May 3, 2026", "2026-05-03"),
    ],
)
def test_normalize_date_variants(value: str, expected: str) -> None:
    assert normalize_date(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "not a date",
        "",
        "[DOB]",  # redaction token — keep as-is upstream, never invent a date
        "2026-13-01",  # month 13
        "02/30/1990",  # Feb 30
        "Foo 4, 1982",  # unknown month name
        None,
        19820404,
    ],
)
def test_normalize_date_unparseable(value: object) -> None:
    assert normalize_date(value) is None


# --- amounts ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("$4,153.04", 4153.04),  # datagen anomaly: symbol + thousand separators
        ("4,153.04", 4153.04),
        ("$82.71", 82.71),
        ("24.36", 24.36),
        ("USD 100", 100.0),
        ("1 234.50", 1234.5),
        ("(1,234.00)", -1234.0),  # accounting negative
        (82.71, 82.71),  # float passthrough
        (3, 3.0),  # int passthrough
    ],
)
def test_normalize_amount(value: object, expected: float) -> None:
    assert normalize_amount(value) == expected


@pytest.mark.parametrize("value", ["", "abc", "$", None, True, [1.0]])
def test_normalize_amount_unparseable(value: object) -> None:
    assert normalize_amount(value) is None


# --- codes --------------------------------------------------------------------------


def test_normalize_code_uppercases_and_trims() -> None:
    assert normalize_code("l30.9") == "L30.9"
    assert normalize_code(" e11.9 ") == "E11.9"
    assert normalize_code("M17.9") == "M17.9"


@pytest.mark.parametrize("value", [None, "", "   ", 5])
def test_normalize_code_invalid(value: object) -> None:
    assert normalize_code(value) is None


# --- whole-fields -------------------------------------------------------------------


def test_normalize_fields_claim_form() -> None:
    fields = {
        "claim_id": "CLM-2026-38657",
        "policy_number": "[ID-NO]",
        "patient_name": "[NAME]",
        "patient_dob": "Apr 4, 1982",
        "claim_date": "27/09/2026",
        "provider_name": "Willow Creek Family Practice",
        "diagnosis_codes": ["l30.9", "r51.9"],
        "procedure_description": "Colonoscopy with biopsy.",
        "amount_claimed": "$4,153.04",
    }
    original = dict(fields)
    out = normalize_fields("CLAIM_FORM", fields)
    assert out["patient_dob"] == "1982-04-04"
    assert out["claim_date"] == "2026-09-27"
    assert out["diagnosis_codes"] == ["L30.9", "R51.9"]
    assert out["amount_claimed"] == 4153.04
    assert out["policy_number"] == "[ID-NO]"  # tokens pass through
    assert fields == original  # input not mutated


def test_normalize_fields_medical_receipt_line_items() -> None:
    fields = {
        "receipt_no": "rcp-2026-98299",
        "service_date_from": "02/11/2026",
        "service_date_to": "Nov 6, 2026",
        "line_items": [
            {"description": "ECG", "qty": 1, "unit_price": "$82.71", "line_total": 82.71},
            {"description": "Fee", "qty": "3", "unit_price": "24.36", "line_total": "73.08"},
        ],
        "total_amount": "$155.79",
    }
    out = normalize_fields("MEDICAL_RECEIPT", fields)
    assert out["service_date_from"] == "2026-11-02"
    assert out["service_date_to"] == "2026-11-06"
    items = out["line_items"]
    assert items[0]["unit_price"] == 82.71
    assert items[1]["qty"] == 3.0
    assert items[1]["line_total"] == 73.08
    assert out["total_amount"] == 155.79


def test_normalize_fields_tolerant_of_unparseable_values() -> None:
    """Un-normalizable values keep their original string — normalization never drops data."""
    fields = {"patient_dob": "[DOB]", "amount_claimed": "on request", "notes": "x"}
    out = normalize_fields("DIAGNOSIS_SUMMARY", fields)
    assert out["patient_dob"] == "[DOB]"
    assert out["amount_claimed"] == "on request"
    assert out["notes"] == "x"


def test_normalize_fields_none_passthrough() -> None:
    fields = {"claim_id": None, "amount_claimed": None, "diagnosis_codes": None}
    out = normalize_fields("CLAIM_FORM", fields)
    assert out == fields
