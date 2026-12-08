"""Pydantic response models for the extraction call (DESIGN.md §4.2/§4.6, M3).

One response model per document type — ``doc_type`` is a ``Literal`` so the
three models form a pydantic **discriminated union** (``ExtractionResponse``):
validation fails fast with a precise error when the model emits a doc type whose
``fields`` do not match its schema.

Tolerance philosophy (§4.2 format-anomaly edge case): the models are strict about
STRUCTURE (types, required keys, the 0..1 ``self_confidence`` range, the doc_type
enum) but deliberately tolerant about VALUE FORMATS — amounts may arrive as
``"$4,153.04"`` strings and dates as ``"Apr 4, 1982"``; those are rewritten by
``docintell/normalize.py`` before persistence rather than rejected here. All
extracted fields are optional (``None``) so a genuinely missing field (the
datagen ``missing_required`` edge case) surfaces as ``null`` — an M4 degrade
input — instead of forcing a schema retry.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

DocType = Literal["CLAIM_FORM", "MEDICAL_RECEIPT", "DIAGNOSIS_SUMMARY"]

DOC_TYPES: tuple[str, ...] = ("CLAIM_FORM", "MEDICAL_RECEIPT", "DIAGNOSIS_SUMMARY")

# Amounts tolerate the format-anomaly string forms ("$4,153.04", "1,234.50");
# normalize_amount() rewrites them to plain floats before persistence.
LooseAmount = float | str


class ClaimFormFields(BaseModel):
    """CLAIM_FORM fields (§4.2). ★ fields are PII — redacted tokens by design."""

    claim_id: str | None = None
    policy_number: str | None = None  # ★ (redacted token, e.g. "[ID-NO]")
    patient_name: str | None = None  # ★
    patient_dob: str | None = None  # ★ (normalized to ISO downstream)
    claim_date: str | None = None
    provider_name: str | None = None
    diagnosis_codes: list[str] | None = None  # ICD-10
    procedure_description: str | None = None
    amount_claimed: LooseAmount | None = None


class LineItem(BaseModel):
    """One MEDICAL_RECEIPT line item (§4.2 line_items[{...}])."""

    description: str | None = None
    qty: LooseAmount | None = None
    unit_price: LooseAmount | None = None
    line_total: LooseAmount | None = None


class MedicalReceiptFields(BaseModel):
    """MEDICAL_RECEIPT fields (§4.2)."""

    receipt_no: str | None = None
    facility_name: str | None = None
    patient_name: str | None = None  # ★
    insurance_id: str | None = None  # ★
    service_date_from: str | None = None
    service_date_to: str | None = None
    line_items: list[LineItem] | None = None
    total_amount: LooseAmount | None = None


class DiagnosisSummaryFields(BaseModel):
    """DIAGNOSIS_SUMMARY fields (§4.2). ``notes`` is free text (PII-prone)."""

    patient_name: str | None = None  # ★
    patient_dob: str | None = None  # ★
    mrn: str | None = None  # ★
    diagnosis_code: str | None = None  # ICD-10
    diagnosis_text: str | None = None
    onset_date: str | None = None
    provider_name: str | None = None
    notes: str | None = None


class ClaimFormExtraction(BaseModel):
    """Full response when the document classifies as CLAIM_FORM."""

    doc_type: Literal["CLAIM_FORM"]
    fields: ClaimFormFields
    summary: str = ""
    self_confidence: float = Field(ge=0.0, le=1.0)


class MedicalReceiptExtraction(BaseModel):
    """Full response when the document classifies as MEDICAL_RECEIPT."""

    doc_type: Literal["MEDICAL_RECEIPT"]
    fields: MedicalReceiptFields
    summary: str = ""
    self_confidence: float = Field(ge=0.0, le=1.0)


class DiagnosisSummaryExtraction(BaseModel):
    """Full response when the document classifies as DIAGNOSIS_SUMMARY."""

    doc_type: Literal["DIAGNOSIS_SUMMARY"]
    fields: DiagnosisSummaryFields
    summary: str = ""
    self_confidence: float = Field(ge=0.0, le=1.0)


# Discriminated union on ``doc_type`` — pydantic picks the member whose Literal
# matches, then validates ``fields`` against that member's schema.
ExtractionResponse = Annotated[
    ClaimFormExtraction | MedicalReceiptExtraction | DiagnosisSummaryExtraction,
    Field(discriminator="doc_type"),
]
