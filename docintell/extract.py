"""Extraction / classification / summary stage (DESIGN.md §4.1, §4.2, §4.6, M3).

One LLM structured-output call per document classifies it into one of the three
claim document types AND extracts its fields AND writes a summary:

    ``{doc_type, fields, summary, self_confidence}``

- **Prompt (§4.6):** embeds the per-type field schemas, normalization rules
  (dates → ISO, amounts → plain floats, codes uppercase) and few-shot examples;
  asks for ONLY the JSON object. The input is the ``redacted_text`` from
  ``doc_text`` — NEVER ``raw_text`` (privacy-first; ``build_extraction_prompt``
  raises ``RedactionNotAppliedError`` when text still containing registered PII
  is passed as prompt input).
- **Validation + retry (§4.6):** pydantic discriminated-union validation
  (``docintell/schemas.py``); on JSON-parse or schema failure the validation
  errors are appended to the prompt and the call is retried (≤2 retries, ≤3
  attempts total); still failing → ``status='schema_error'`` (M4 review queue).
- **Zero-leak guard (§4.5):** before every LLM call the payload text is checked
  with ``pii.assert_no_leak`` against that document's ``pii_registry`` values;
  violations are recorded in ``extractions.llm_payload_log`` and counted in the
  runner summary (log + count — M5 reports them; the pipeline does not crash).
- **Normalization (§4.2):** extracted values are normalized via
  ``docintell/normalize.py`` (the same pure functions M5 eval reuses) before
  persistence, so eval comparison is apples-to-apples.

Runner (idempotent by ``extractions.status``):

    uv run python -m docintell.extract [--limit N] [--doc-type CLAIM_FORM]
                                       [--gold [--gold-dir PATH]]
                                       [--db PATH] [--mock]

``--gold`` (M5) restricts extraction to the gold-manifest doc_ids
(``docintell.goldset``) — the evaluation run processes exactly the 90 gold
docs, not the full 300-doc corpus.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from docintell import goldset, normalize, pii, store
from docintell.config import Settings
from docintell.llm import HttpLlmClient, LlmClient, MockLlmClient, extract_json_object
from docintell.schemas import ExtractionResponse

MAX_ATTEMPTS = 3  # §4.6: initial call + ≤2 retries

_RESPONSE_ADAPTER = TypeAdapter(ExtractionResponse)


class RedactionNotAppliedError(ValueError):
    """Prompt input still contains registered PII — raw (unredacted) text passed.

    The privacy-first guard of §4.5: ``build_extraction_prompt`` refuses to
    build an LLM prompt from text that still contains values from the document's
    ``pii_registry``. The pipeline itself uses the non-raising leak check (log +
    count) so a redaction miss degrades gracefully instead of crashing a run.
    """


# --- prompt building (§4.6) -------------------------------------------------------


_SYSTEM_PROMPT = """You are the extraction step of a health-insurance claims document pipeline.
For the document you receive, do THREE things in one reply:
(1) classify it, (2) extract its fields, (3) write a summary.

Classify into exactly one of: CLAIM_FORM, MEDICAL_RECEIPT, DIAGNOSIS_SUMMARY.

Return ONLY a JSON object — no prose, no code fences:
{"doc_type": "...", "fields": {...}, "summary": "...", "self_confidence": <float 0..1>}

Field schemas per type (use null for a field the document does not contain):
- CLAIM_FORM: claim_id (string), policy_number (string), patient_name (string),
  patient_dob (date), claim_date (date), provider_name (string),
  diagnosis_codes (array of ICD-10 strings), procedure_description (string),
  amount_claimed (number)
- MEDICAL_RECEIPT: receipt_no (string), facility_name (string),
  patient_name (string), insurance_id (string), service_date_from (date),
  service_date_to (date), line_items (array of
  {description, qty, unit_price, line_total}), total_amount (number)
- DIAGNOSIS_SUMMARY: patient_name (string), patient_dob (date), mrn (string),
  diagnosis_code (ICD-10 string), diagnosis_text (string), onset_date (date),
  provider_name (string), notes (free text)

Normalization rules — apply BEFORE outputting:
- Dates → ISO YYYY-MM-DD, even when the document shows another format
  ("Apr 4, 1982" → "1982-04-04", "04/12/1982" → day-first).
- Amounts → plain decimal numbers without currency symbols or thousand
  separators ("$4,153.04" → 4153.04).
- Codes and identifiers (ICD-10, MRN, policy/receipt numbers) → uppercase,
  copied verbatim.
- Personal data appears as typed tokens such as [NAME], [DOB], [ID-NO], [MRN];
  keep the token itself as the field value (e.g. "patient_dob": "[DOB]").
  A token means the field IS present (its value was redacted) — never output
  null for it, even though a token like [DOB] cannot be normalized to ISO.

Examples (illustrative; documents are redacted, so PII shows as tokens):
EXAMPLE 1 input: "CLAIM FORM / Patient Name: [NAME] / Date of Birth: [DOB] /
  Policy Number: [ID-NO] / Claim Date: Sep 27, 2026 / Provider: Willow Creek
  Family Practice / Diagnosis: L30.9, R51.9 / Amount Claimed: $4,153.04"
EXAMPLE 1 output: {"doc_type": "CLAIM_FORM", "fields": {"claim_id": null,
  "policy_number": "[ID-NO]", "patient_name": "[NAME]", "patient_dob": "[DOB]",
  "claim_date": "2026-09-27", "provider_name": "Willow Creek Family Practice",
  "diagnosis_codes": ["L30.9", "R51.9"], "procedure_description": null,
  "amount_claimed": 4153.04}, "summary": "Claim form for a redacted patient at
  Willow Creek Family Practice; dermatitis and headache codes, amount claimed
  4153.04.", "self_confidence": 0.85}
EXAMPLE 2 input: "MEDICAL RECEIPT / Receipt No: rcp-2026-98299 / Facility:
  Riverside Community Hospital / Patient: [NAME] / Insurance ID: [ID-NO] /
  Service: 02/11/2026 to 06/11/2026 / 1. ECG with interpretation, qty 1,
  unit 82.71, total 82.71 / Total Amount: $82.71"
EXAMPLE 2 output: {"doc_type": "MEDICAL_RECEIPT", "fields": {"receipt_no":
  "RCP-2026-98299", "facility_name": "Riverside Community Hospital",
  "patient_name": "[NAME]", "insurance_id": "[ID-NO]", "service_date_from":
  "2026-11-02", "service_date_to": "2026-11-06", "line_items":
  [{"description": "ECG with interpretation", "qty": 1, "unit_price": 82.71,
  "line_total": 82.71}], "total_amount": 82.71}, "summary": "Receipt from
  Riverside Community Hospital for one ECG line item totaling 82.71.",
  "self_confidence": 0.9}
EXAMPLE 3 input: "DIAGNOSIS SUMMARY / Patient: [NAME] / DOB: [DOB] /
  MRN: [MRN] / Diagnosis: E11.9 Type 2 diabetes mellitus without
  complications / Onset: May 3, 2026 / Provider: Lakeview Medical Group"
EXAMPLE 3 output: {"doc_type": "DIAGNOSIS_SUMMARY", "fields": {"patient_name":
  "[NAME]", "patient_dob": "[DOB]", "mrn": "[MRN]", "diagnosis_code": "E11.9",
  "diagnosis_text": "Type 2 diabetes mellitus without complications",
  "onset_date": "2026-05-03", "provider_name": "Lakeview Medical Group",
  "notes": null}, "summary": "Diagnosis summary recording type 2 diabetes
  (E11.9) with onset 2026-05-03.", "self_confidence": 0.9}

self_confidence guidance: 0.9+ when every field is present and unambiguous;
lower it when fields are missing/null, dates or amounts used unusual formats,
or the document looks incomplete or garbled."""

_USER_PROMPT = """Classify and process this document. It has ALREADY been PII-redacted
upstream (typed tokens like [NAME] replace personal data) — do not attempt to recover
personal data.

<document>
{text}
</document>

Return ONLY the JSON object {{"doc_type", "fields", "summary", "self_confidence"}}."""


def build_extraction_prompt(
    text: str,
    registry_values: Iterable[tuple[str, str] | str] = (),
) -> list[dict[str, str]]:
    """Build the chat messages for one extraction call (§4.6).

    ``text`` MUST be the redacted text (``doc_text.redacted_text``). When
    ``registry_values`` (the document's ``pii_registry`` values) is supplied, the
    input is checked first: text still containing a registered value — i.e. raw
    text — raises ``RedactionNotAppliedError`` (privacy-first guard). The
    pipeline passes no registry here and runs its own non-raising leak check
    before every call instead (log + count, §4.5).
    """
    if registry_values:
        violations = pii.assert_no_leak(text, registry_values)
        if violations:
            raise RedactionNotAppliedError(
                "prompt input still contains "
                f"{len(violations)} registered PII value(s) — pass the REDACTED text, "
                "never raw_text (DESIGN.md §4.5)"
            )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _USER_PROMPT.format(text=text)},
    ]


def _retry_messages(
    messages: Sequence[dict[str, str]], bad_response: str, error: str
) -> list[dict[str, str]]:
    """Append the failed reply + the validation errors, asking for a fix (§4.6)."""
    return [
        *messages,
        {"role": "assistant", "content": bad_response[:2000]},
        {
            "role": "user",
            "content": (
                "Your previous response failed validation:\n"
                f"{error}\n\n"
                "Return ONLY the corrected JSON object {\"doc_type\", \"fields\","
                " \"summary\", \"self_confidence\"} matching the schema. "
                "No prose, no code fences."
            ),
        },
    ]


# --- per-document pipeline ---------------------------------------------------------


@dataclass
class ExtractionOutcome:
    """Result of one document's extraction run (for the runner summary)."""

    doc_id: str
    status: str  # "extracted" | "schema_error" | "skipped"
    reason: str = ""
    attempts: int = 0
    leak_violations: list[dict] = field(default_factory=list)


def _persist(
    conn,
    doc_id: str,
    *,
    status: str,
    doc_type: str | None = None,
    fields: dict | None = None,
    summary: str = "",
    self_confidence: float | None = None,
    payload_log: dict | None = None,
    error_reason: str = "",
) -> None:
    """Write one extractions row (M3 defaults: merged=self, routing left to M4)."""
    store.upsert_extraction(
        conn,
        doc_id,
        doc_type=doc_type,
        fields_json=json.dumps(fields or {}, ensure_ascii=False),
        summary=summary,
        self_confidence=self_confidence,
        merged_confidence=self_confidence,  # M3: merged == self until M4 routing
        route_decision=None,  # M4 fills auto_pass / review
        degrade_reasons_json="[]",  # M4 fills the forced-downgrade reasons
        llm_payload_log=json.dumps(payload_log or {}, ensure_ascii=False),
        status=status,
        extraction_error_reason=error_reason,
    )


def run_extraction_for_doc(conn, doc_id: str, client: LlmClient) -> ExtractionOutcome:
    """Extract, classify and summarize ONE document; persist its extractions row.

    Never raises for expected failure modes (no text → skipped; bad JSON/schema
    after MAX_ATTEMPTS → schema_error); those are outcomes for the M4 review
    queue, not crashes.
    """
    doc = store.get_document(conn, doc_id)
    if doc is None:
        return ExtractionOutcome(doc_id, "skipped", reason="document not found")
    if doc["parse_status"] != "parsed":
        _persist(
            conn,
            doc_id,
            status="skipped",
            error_reason=f"parse_status={doc['parse_status']}",
        )
        return ExtractionOutcome(doc_id, "skipped", reason="not parsed")

    doc_text = store.get_doc_text(conn, doc_id)
    text = doc_text["redacted_text"] if doc_text is not None else ""
    if not text.strip():
        _persist(conn, doc_id, status="skipped", error_reason="no redacted text")
        return ExtractionOutcome(doc_id, "skipped", reason="no redacted text")

    registry = store.get_pii_registry_for_doc(conn, doc_id)
    registry_values = [(r["span_type"], r["value"]) for r in registry]

    # Zero-leak guard (§4.5): check the payload text before EVERY call; record
    # violations (log + count — M5 reports them), never crash on them.
    leak_violations = pii.assert_no_leak(text, registry_values)
    messages = build_extraction_prompt(text)  # no registry → pipeline logs, not raises

    payload_log: dict = {"leak_violations": leak_violations, "attempts": []}
    last_error = "no attempt made"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        record: dict = {"attempt": attempt, "request": {"messages": messages}}
        try:
            content = client.complete(messages)
        except Exception as exc:  # transport / endpoint failure → retryable
            last_error = f"llm_call_failed: {type(exc).__name__}: {exc}"
            record["error"] = last_error
            payload_log["attempts"].append(record)
            if attempt < MAX_ATTEMPTS:
                messages = _retry_messages(messages, "", last_error)
            continue
        record["response"] = content
        try:
            data = extract_json_object(content)
        except ValueError as exc:
            last_error = f"json_parse: {exc}"
            record["error"] = last_error
            payload_log["attempts"].append(record)
            if attempt < MAX_ATTEMPTS:
                messages = _retry_messages(messages, content, last_error)
            continue
        try:
            result = _RESPONSE_ADAPTER.validate_python(data)
        except ValidationError as exc:
            last_error = f"schema: {exc.errors(include_url=False)}"
            record["error"] = last_error
            payload_log["attempts"].append(record)
            if attempt < MAX_ATTEMPTS:
                messages = _retry_messages(messages, content, last_error)
            continue

        # Success: normalize, persist, write back the classified type.
        record["error"] = None
        payload_log["attempts"].append(record)
        fields = normalize.normalize_fields(result.doc_type, result.fields.model_dump())
        _persist(
            conn,
            doc_id,
            status="extracted",
            doc_type=result.doc_type,
            fields=fields,
            summary=result.summary,
            self_confidence=result.self_confidence,
            payload_log=payload_log,
        )
        store.update_document_doc_type(conn, doc_id, result.doc_type)
        return ExtractionOutcome(
            doc_id,
            "extracted",
            attempts=attempt,
            leak_violations=leak_violations,
        )

    _persist(
        conn,
        doc_id,
        status="schema_error",
        payload_log=payload_log,
        error_reason=last_error,
    )
    return ExtractionOutcome(
        doc_id,
        "schema_error",
        reason=last_error,
        attempts=MAX_ATTEMPTS,
        leak_violations=leak_violations,
    )


def run_extract(
    conn,
    *,
    client: LlmClient,
    limit: int | None = None,
    doc_type: str | None = None,
    doc_ids: Sequence[str] | None = None,
) -> dict:
    """Process parsed-but-unextracted documents; returns the runner summary dict.

    Idempotent: only documents with no extractions row or a 'skipped' row are
    selected (``store.list_unextracted_documents``); re-running processes 0 docs
    once every parsed document has an 'extracted' / 'schema_error' row.

    M5: ``doc_ids`` restricts the run to a subset (the ``--gold`` flag passes
    the gold-manifest doc_ids) — selection order stays ``doc_id`` order.
    """
    rows = store.list_unextracted_documents(conn, limit=limit, doc_type=doc_type)
    if doc_ids is not None:
        wanted = set(doc_ids)
        rows = [row for row in rows if row["doc_id"] in wanted]
    summary: dict = {
        "processed": 0,
        "extracted": 0,
        "schema_error": 0,
        "skipped": 0,
        "skip_reasons": {},
        "llm_attempts_total": 0,
        "llm_retries_total": 0,
        "docs_with_retries": 0,
        "leak_violations_total": 0,
        "leak_docs": [],
    }
    for row in rows:
        outcome = run_extraction_for_doc(conn, row["doc_id"], client)
        summary["processed"] += 1
        summary[outcome.status] += 1
        if outcome.status == "skipped":
            reasons = summary["skip_reasons"]
            reasons[outcome.reason] = reasons.get(outcome.reason, 0) + 1
        if outcome.attempts:
            summary["llm_attempts_total"] += outcome.attempts
            if outcome.attempts > 1:
                summary["llm_retries_total"] += outcome.attempts - 1
                summary["docs_with_retries"] += 1
        if outcome.leak_violations:
            summary["leak_violations_total"] += len(outcome.leak_violations)
            summary["leak_docs"].append(
                {"doc_id": outcome.doc_id, "violations": outcome.leak_violations}
            )
    return summary


def _print_summary(summary: dict) -> None:
    print(
        f"Processed {summary['processed']} docs: "
        f"extracted={summary['extracted']}, "
        f"schema_error={summary['schema_error']}, "
        f"skipped={summary['skipped']}"
    )
    for reason, count in sorted(summary["skip_reasons"].items()):
        print(f"  skipped reason: {reason} — {count}")
    print(
        f"LLM attempts: {summary['llm_attempts_total']} total "
        f"({summary['llm_retries_total']} retries across "
        f"{summary['docs_with_retries']} docs)"
    )
    print(f"Leak violations: {summary['leak_violations_total']}")
    for entry in summary["leak_docs"]:
        print(f"  {entry['doc_id']}: {entry['violations']}")


def _mock_client() -> LlmClient:
    """Canned-response client for offline end-to-end smoke runs (``--mock``)."""
    response = json.dumps(
        {
            "doc_type": "CLAIM_FORM",
            "fields": {
                "claim_id": "CLM-000000",
                "policy_number": "[ID-NO]",
                "patient_name": "[NAME]",
                "patient_dob": None,
                "claim_date": "2026-01-01",
                "provider_name": "Mock Provider",
                "diagnosis_codes": ["Z00.00"],
                "procedure_description": "Mock extraction (offline smoke run).",
                "amount_claimed": 0.0,
            },
            "summary": "Mock extraction for an offline smoke run.",
            "self_confidence": 0.5,
        }
    )
    return MockLlmClient(responses=[response] * 10_000)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract + classify + summarize parsed documents (M3)."
    )
    parser.add_argument("--db", default=None, help="SQLite path (default: settings DB_PATH)")
    parser.add_argument("--limit", type=int, default=None, help="max documents to process")
    parser.add_argument(
        "--doc-type",
        default=None,
        choices=["CLAIM_FORM", "MEDICAL_RECEIPT", "DIAGNOSIS_SUMMARY"],
        help="filter by document type (via doc_id prefix; documents.doc_type is "
        "NULL until this stage classifies it)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="use a canned MockLlmClient (offline smoke run; no endpoint needed)",
    )
    parser.add_argument(
        "--gold",
        action="store_true",
        help="restrict extraction to the gold-manifest doc_ids (eval/gold/; M5)",
    )
    parser.add_argument(
        "--gold-dir",
        default=goldset.DEFAULT_GOLD_DIR,
        help="gold-set directory (default: eval/gold)",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    db_path = args.db or settings.db_path
    if not Path(db_path).exists():
        print(f"error: database not found: {db_path} (run datagen + ingest first)",
              file=sys.stderr)
        return 1

    if args.mock:
        client: LlmClient = _mock_client()
    elif settings.llm_base_url:
        client = HttpLlmClient(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
        )
    else:
        print(
            "error: LLM_BASE_URL not set — extraction needs an OpenAI-compatible "
            "endpoint (or use --mock for an offline smoke run)",
            file=sys.stderr,
        )
        return 1

    gold_doc_ids: list[str] | None = None
    if args.gold:
        gold_doc_ids = goldset.load_gold_doc_ids(args.gold_dir)
        print(f"gold targeting: {len(gold_doc_ids)} doc_ids from {args.gold_dir}")

    conn = store.init_db(db_path)
    try:
        summary = run_extract(
            conn,
            client=client,
            limit=args.limit,
            doc_type=args.doc_type,
            doc_ids=gold_doc_ids,
        )
    finally:
        conn.close()
    _print_summary(summary)
    return 0  # schema errors are outcomes (M4 review queue), not crashes


if __name__ == "__main__":
    sys.exit(main())
