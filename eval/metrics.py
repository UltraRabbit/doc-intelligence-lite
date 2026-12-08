"""Pure metric computation for the M5 evaluation (DESIGN.md §4.9).

No DB, no network, no file I/O — every function here takes plain data and
returns plain data, so the whole metric layer is unit-testable offline
(``tests/test_eval.py`` builds a tiny fixture DB and exercises these).

Comparison philosophy
---------------------
Both sides are normalized through ``docintell.normalize`` before comparison
(the SAME normalization M3 persists with), then matched per field type:

- dates (``DATE_FIELDS``): ISO equality (``YYYY-MM-DD`` strings);
- amounts (``AMOUNT_FIELDS`` + line-item numerics): float tolerance 0.01;
- codes (``diagnosis_code``/``diagnosis_codes``): casefold (+ trim);
  ``diagnosis_codes`` compares as an unordered multiset (sorted lists);
- ``line_items``: unordered by description, per-item description
  casefold+trim and numerics within tolerance;
- names and all other strings: casefold + trim.

null-vs-null is NOT counted as correct — it is ``skip``ped (excluded from
both numerators and denominators). Exactly one side null is a mismatch
(counts in the respective denominator).

Token-aware gold mapping (§4.5 interaction)
-------------------------------------------
Gold documents are PII-redacted BEFORE the LLM sees them, and the extraction
prompt tells the model to keep typed tokens (``[NAME]`` …) as field values.
The gold ``expected_fields`` however hold the RAW ground-truth values. To
compare like with like, ``build_eval_expected`` rewrites the expected fields
into the redaction view the extractor actually saw:

- pure-PII fields (``patient_name`` → NAME, ``patient_dob`` → DOB,
  ``policy_number``/``insurance_id`` → ID_NO, ``mrn`` → MRN): when the
  expected value is registered for that span type in the document's
  ``pii_registry``, the expected value becomes the typed token;
- free-text fields (``procedure_description``, ``notes``) with PII mixed in
  (the ``pii_in_freetext`` edge case): every registered value occurring in
  the expected text is replaced by its typed token (whitespace-insensitive,
  longest match first).

Consequence (intentional): if redaction FAILED and the extractor echoes raw
PII back, that counts as a field mismatch — leaks are penalized here AND
reported separately by the zero-leak assertion.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

from docintell import normalize, pii
from docintell.normalize import AMOUNT_FIELDS, DATE_FIELDS

# --- constants ------------------------------------------------------------------

AMOUNT_TOLERANCE = 0.01

#: Pure-PII extraction fields → the registry span type whose redaction token is
#: the CORRECT extracted value (the document was redacted before the LLM call).
FIELD_SPAN_TYPES: dict[str, str] = {
    "patient_name": "NAME",
    "patient_dob": "DOB",
    "policy_number": "ID_NO",
    "insurance_id": "ID_NO",
    "mrn": "MRN",
}

#: Free-text fields where the ``pii_in_freetext`` edge case embeds PII.
FREETEXT_PII_FIELDS: frozenset[str] = frozenset({"procedure_description", "notes"})

LINE_ITEM_NUMERIC_FIELDS: tuple[str, ...] = ("qty", "unit_price", "line_total")

#: Predicted-type buckets for the confusion matrix (None prediction → "none").
CONFUSION_PREDICTIONS: tuple[str, ...] = (
    "CLAIM_FORM",
    "MEDICAL_RECEIPT",
    "DIAGNOSIS_SUMMARY",
    "none",
)


# --- token-aware expected mapping ------------------------------------------------


def _norm_ws(text: str) -> str:
    """Whitespace-normalized view (same collapse as the redaction matcher)."""
    return pii._normalize(text)[0]  # noqa: SLF001 — same-package internal reuse


def _date_eq(registry_value: str, expected_value: str) -> bool:
    """DOB registry match: rendered form may be an anomaly format, so compare
    normalized dates when both parse, else whitespace-insensitive literals."""
    if _norm_ws(registry_value) == _norm_ws(expected_value):
        return True
    return normalize.normalize_date(registry_value) == normalize.normalize_date(
        expected_value
    )


def _registry_match(span_type: str, value: str, registry: Iterable[tuple[str, str]]) -> bool:
    for reg_type, reg_value in registry:
        if reg_type != span_type or not isinstance(reg_value, str) or not reg_value.strip():
            continue
        if span_type == "DOB" and _date_eq(reg_value, value):
            return True
        if _norm_ws(reg_value) == _norm_ws(value):
            return True
    return False


def _substitute_tokens(text: str, pairs: Sequence[tuple[str, str]]) -> str:
    """Replace every occurrence of a normalized value with its token.

    ``pairs`` is ``(whitespace-normalized value, token)`` sorted longest-first;
    at each position the longest match wins. Matching is whitespace-insensitive
    (PDF line wrapping), but the ORIGINAL text is spliced — only the matched
    spans are replaced by tokens, all other characters (including whitespace)
    are preserved verbatim.
    """
    norm_text, index_map = pii._normalize(text)  # noqa: SLF001 — same-package reuse
    intervals: list[tuple[int, int, str]] = []
    i = 0
    while i < len(norm_text):
        for norm_value, token in pairs:
            if norm_value and norm_text.startswith(norm_value, i):
                intervals.append((i, i + len(norm_value), token))
                i += len(norm_value)
                break
        else:
            i += 1
    out = text
    for start, end, token in sorted(intervals, reverse=True):
        o_start, o_end = pii._orig_span(index_map, start, end)  # noqa: SLF001
        out = out[:o_start] + token + out[o_end:]
    return out


def build_eval_expected(
    expected_fields: dict,
    registry: Iterable[tuple[str, str]],
) -> dict:
    """Rewrite raw gold ``expected_fields`` into the redaction view (§4.5).

    ``registry`` is the document's ``pii_registry`` rows as ``(span_type,
    value)`` pairs. Pure-PII fields become their typed token when registered;
    free-text fields get every registered occurrence replaced by its token.
    """
    registry = [(t, v) for t, v in registry if isinstance(v, str) and v.strip()]
    out: dict = {}
    for name, value in expected_fields.items():
        if name in FIELD_SPAN_TYPES and value is not None and isinstance(value, str):
            span_type = FIELD_SPAN_TYPES[name]
            if _registry_match(span_type, value, registry):
                out[name] = pii.SPAN_TOKENS[span_type]
                continue
        if name in FREETEXT_PII_FIELDS and isinstance(value, str):
            pairs = sorted(
                ((_norm_ws(v), pii.SPAN_TOKENS.get(t, "[PII]")) for t, v in registry),
                key=lambda p: len(p[0]),
                reverse=True,
            )
            out[name] = _substitute_tokens(value, pairs)
            continue
        out[name] = value
    return out


# --- value comparison --------------------------------------------------------------


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numbers_close(a: object, b: object) -> bool:
    fa = normalize.normalize_amount(a)
    fb = normalize.normalize_amount(b)
    if fa is None or fb is None:
        return False
    return abs(fa - fb) <= AMOUNT_TOLERANCE


def _casefolded(value: object) -> str:
    return str(value).strip().casefold()


def _line_items_match(a: list, b: list) -> bool:
    """Unordered (by description) line-item comparison; numerics within tolerance."""

    def sort_key(item: object) -> str:
        if isinstance(item, dict):
            return _casefolded(item.get("description", ""))
        return str(item)

    if len(a) != len(b):
        return False
    for item_a, item_b in zip(sorted(a, key=sort_key), sorted(b, key=sort_key), strict=True):
        if not isinstance(item_a, dict) or not isinstance(item_b, dict):
            return False
        if _casefolded(item_a.get("description", "")) != _casefolded(
            item_b.get("description", "")
        ):
            return False
        for sub in LINE_ITEM_NUMERIC_FIELDS:
            va, vb = item_a.get(sub), item_b.get(sub)
            if va is None and vb is None:
                continue
            if va is None or vb is None:
                return False
            if not _numbers_close(va, vb):
                return False
    return True


def compare_values(field_name: str, expected: object, extracted: object) -> bool:
    """Type-aware value match (both sides already normalized; both non-null)."""
    if field_name in DATE_FIELDS:
        if isinstance(expected, str) and isinstance(extracted, str):
            return expected.strip() == extracted.strip()
        return expected == extracted
    if field_name in AMOUNT_FIELDS or field_name in LINE_ITEM_NUMERIC_FIELDS:
        return _numbers_close(expected, extracted)
    if field_name == "diagnosis_codes":
        if isinstance(expected, list) and isinstance(extracted, list):
            return sorted(_casefolded(v) for v in expected) == sorted(
                _casefolded(v) for v in extracted
            )
        return _casefolded(expected) == _casefolded(extracted)
    if field_name == "diagnosis_code":
        return _casefolded(expected) == _casefolded(extracted)
    if field_name == "line_items":
        if isinstance(expected, list) and isinstance(extracted, list):
            return _line_items_match(expected, extracted)
        return False
    if isinstance(expected, str) or isinstance(extracted, str):
        # names + all other strings: casefold + trim
        return _casefolded(expected) == _casefolded(extracted)
    return expected == extracted


def compare_field(field_name: str, expected: object, extracted: object) -> str:
    """``"match"`` / ``"mismatch"`` / ``"skip"`` (skip = both null, not scored)."""
    if expected is None and extracted is None:
        return "skip"
    if expected is None or extracted is None:
        return "mismatch"
    return "match" if compare_values(field_name, expected, extracted) else "mismatch"


# --- per-document field comparison ---------------------------------------------------


def compare_doc_fields(
    gold_doc_type: str,
    expected_fields: dict,
    extracted_fields: dict | None,
) -> dict:
    """Compare one document's fields; returns counters + per-field results.

    ``extracted_fields=None`` (no extraction row / not ``extracted``) means
    every expected non-null field is a recall miss and nothing counts toward
    precision. Expected keys AND extracted keys are both iterated (an extra
    extracted key is a precision miss).
    """
    expected_norm = normalize.normalize_fields(gold_doc_type, expected_fields or {})
    extracted_norm = (
        normalize.normalize_fields(gold_doc_type, extracted_fields)
        if extracted_fields is not None
        else {}
    )
    field_results: dict[str, dict] = {}
    matched = 0
    expected_nonnull = 0
    extracted_nonnull = 0
    mismatched_fields: list[str] = []
    for name in sorted(set(expected_norm) | set(extracted_norm)):
        exp = expected_norm.get(name)
        ext = extracted_norm.get(name)
        result = compare_field(name, exp, ext)
        exp_nn = exp is not None
        ext_nn = ext is not None
        field_results[name] = {
            "result": result,
            "expected_nonnull": exp_nn,
            "extracted_nonnull": ext_nn,
        }
        if result == "skip":
            continue
        if exp_nn:
            expected_nonnull += 1
        if ext_nn:
            extracted_nonnull += 1
        if result == "match":
            matched += 1
        else:
            mismatched_fields.append(name)
    return {
        "matched": matched,
        "expected_nonnull": expected_nonnull,
        "extracted_nonnull": extracted_nonnull,
        "mismatched_fields": mismatched_fields,
        "field_results": field_results,
        "has_field_error": bool(mismatched_fields),
    }


def per_field_counts(comparison: dict) -> dict[str, dict[str, int]]:
    """``compare_doc_fields`` output → per-field counters for aggregation."""
    return {
        name: {
            "matched": 1 if info["result"] == "match" else 0,
            "expected_nonnull": 1 if info["expected_nonnull"] else 0,
            "extracted_nonnull": 1 if info["extracted_nonnull"] else 0,
        }
        for name, info in comparison["field_results"].items()
    }


# --- aggregation: extraction P/R/F1 ---------------------------------------------------


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None and recall is None:
        return None  # field never scored on either side
    p = precision or 0.0
    r = recall or 0.0
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def _prf(matched: int, expected_nonnull: int, extracted_nonnull: int) -> dict:
    precision = matched / extracted_nonnull if extracted_nonnull else None
    recall = matched / expected_nonnull if expected_nonnull else None
    return {
        "matched": matched,
        "expected_nonnull": expected_nonnull,
        "extracted_nonnull": extracted_nonnull,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
    }


def extraction_metrics(doc_results: Sequence[dict]) -> dict:
    """Field-level P/R/F1 per doc_type and per field, + overall.

    ``doc_results`` entries: ``{"doc_type": <gold type>, "fields": {name:
    {"matched", "expected_nonnull", "extracted_nonnull"}}}`` — one per gold
    doc. Documents WITHOUT an extraction contribute their expected non-null
    counts to the recall denominator (end-to-end extraction recall includes
    parse/schema failures — honest degradation), but nothing to precision.

    - ``by_type[type]``: micro P/R/F1 over that type's fields;
    - ``per_field[type][field]``: the same per field;
    - ``overall_micro``: micro over ALL types;
    - ``weighted_overall_f1``: type F1s weighted by gold-doc count per type.
    """
    by_type: dict[str, dict[str, dict[str, int]]] = {}
    type_doc_counts: dict[str, int] = {}
    for entry in doc_results:
        doc_type = entry["doc_type"]
        type_doc_counts[doc_type] = type_doc_counts.get(doc_type, 0) + 1
        field_counts = by_type.setdefault(doc_type, {})
        for name, counts in entry["fields"].items():
            agg = field_counts.setdefault(
                name, {"matched": 0, "expected_nonnull": 0, "extracted_nonnull": 0}
            )
            for key in ("matched", "expected_nonnull", "extracted_nonnull"):
                agg[key] += counts[key]

    out: dict = {"by_type": {}, "per_field": {}, "overall_micro": {}, "weighted_overall_f1": None}
    total_matched = total_exp = total_ext = 0
    weighted_sum = 0.0
    weight_total = 0
    for doc_type in sorted(by_type):
        field_counts = by_type[doc_type]
        matched = sum(c["matched"] for c in field_counts.values())
        exp = sum(c["expected_nonnull"] for c in field_counts.values())
        ext = sum(c["extracted_nonnull"] for c in field_counts.values())
        total_matched += matched
        total_exp += exp
        total_ext += ext
        type_prf = _prf(matched, exp, ext)
        out["by_type"][doc_type] = type_prf
        out["per_field"][doc_type] = {
            name: _prf(c["matched"], c["expected_nonnull"], c["extracted_nonnull"])
            for name, c in sorted(field_counts.items())
        }
        if type_prf["f1"] is not None:
            docs = type_doc_counts.get(doc_type, 0)
            weighted_sum += type_prf["f1"] * docs
            weight_total += docs
    out["overall_micro"] = _prf(total_matched, total_exp, total_ext)
    if weight_total:
        out["weighted_overall_f1"] = weighted_sum / weight_total
    return out


# --- aggregation: classification ------------------------------------------------------


def classification_metrics(doc_results: Sequence[dict]) -> dict:
    """doc_type accuracy + 3x3(+none) confusion matrix (gold vs extracted).

    ``doc_results`` entries: ``{"gold_doc_type": str, "extracted_doc_type":
    str | None}`` — None means no extraction row, ``schema_error`` or
    ``skipped`` (counted as an error, per the metric definition).
    """
    matrix = {
        gold: {pred: 0 for pred in CONFUSION_PREDICTIONS}
        for gold in ("CLAIM_FORM", "MEDICAL_RECEIPT", "DIAGNOSIS_SUMMARY")
    }
    correct = 0
    total = 0
    for entry in doc_results:
        gold = entry["gold_doc_type"]
        pred = entry["extracted_doc_type"] or "none"
        if pred not in matrix[gold]:
            pred = "none"
        matrix[gold][pred] += 1
        total += 1
        if entry["extracted_doc_type"] == entry["gold_doc_type"]:
            correct += 1
    return {
        "accuracy": correct / total if total else None,
        "correct": correct,
        "total": total,
        "confusion_matrix": matrix,  # rows = gold expected, cols = extracted (or "none")
    }


# --- aggregation: PII ------------------------------------------------------------------


def redaction_recall(
    registry_by_doc: dict[str, list[tuple[str, str]]],
    redacted_text_by_doc: dict[str, str | None],
) -> dict:
    """Redaction recall over gold docs' registry rows (§4.5).

    A registry row counts as REDACTED when its whitespace-normalized value no
    longer occurs in the document's ``redacted_text`` (whitespace-insensitive,
    same matcher as the zero-leak assertion).

    Documents with NO redacted text (parse_error — never parsed, e.g. scanned
    without an OCR endpoint) are NOT assessable: their registry rows are
    counted separately (``rows_without_text``) instead of silently polluting
    the recall — you cannot redact text that was never parsed, and no LLM ever
    saw it either. ``recall`` is over assessable rows only.
    """
    total = 0
    redacted = 0
    by_span_type: dict[str, dict[str, int]] = {}
    docs_without_text = 0
    rows_without_text = 0
    for doc_id, rows in sorted(registry_by_doc.items()):
        text = redacted_text_by_doc.get(doc_id)
        has_text = text is not None and text.strip() != ""
        if not has_text:
            docs_without_text += 1
            rows_without_text += sum(
                1 for _t, v in rows if isinstance(v, str) and v.strip()
            )
            continue
        norm_text = _norm_ws(text)
        for span_type, value in rows:
            if not isinstance(value, str) or not value.strip():
                continue
            is_redacted = _norm_ws(value) not in norm_text
            total += 1
            stats = by_span_type.setdefault(span_type, {"total": 0, "redacted": 0})
            stats["total"] += 1
            if is_redacted:
                redacted += 1
                stats["redacted"] += 1
    return {
        "registry_rows_assessed": total,
        "redacted": redacted,
        "recall": redacted / total if total else None,
        "by_span_type": dict(sorted(by_span_type.items())),
        "docs_without_text": docs_without_text,
        "rows_without_text": rows_without_text,
    }


def over_redaction(
    rule_hits_by_doc: dict[str, list[str]],
    registry_by_doc: dict[str, list[tuple[str, str]]],
) -> dict:
    """Over-redaction rate: rule-channel hits matching NO registry value / total hits.

    ``rule_hits_by_doc`` maps doc_id → the VALUES of the rule-channel hits
    (recomputed at eval time via ``pii.apply_rule_channel`` — the stored
    redaction report deliberately contains no values). A hit matches when its
    whitespace-normalized value equals a normalized registry value for that doc.
    """
    total = 0
    unmatched = 0
    for doc_id in sorted(rule_hits_by_doc):
        registry = {
            _norm_ws(v) for t, v in registry_by_doc.get(doc_id, []) if isinstance(v, str)
        }
        for value in rule_hits_by_doc[doc_id]:
            if not isinstance(value, str) or not value.strip():
                continue
            total += 1
            if _norm_ws(value) not in registry:
                unmatched += 1
    return {
        "rule_hits_total": total,
        "unmatched": unmatched,
        "over_redaction_rate": unmatched / total if total else None,
    }


def zero_leak_metrics(
    payload_log_by_doc: dict[str, dict | None],
    registry_by_doc: dict[str, list[tuple[str, str]]],
) -> dict:
    """Zero-leak assertion (§4.5): leaks in recorded LLM request payloads.

    Primary count (``leaks_found``): docs whose stored ``llm_payload_log``
    records ≥1 ``leak_violation`` (the guard ``extract.py`` runs before every
    call). Additionally, every recorded request payload is INDEPENDENTLY
    re-checked against the registry (``payload_recheck``) — a stricter superset
    that also covers retry messages. ``offending_docs`` lists doc_id + span
    types (no PII values) for any violation. Target: 0.
    """
    leaks_found = 0
    offending_docs: list[dict] = []
    recheck_leak_docs = 0
    recheck_offending: list[dict] = []
    docs_checked = 0
    for doc_id in sorted(payload_log_by_doc):
        log = payload_log_by_doc[doc_id]
        registry = registry_by_doc.get(doc_id, [])
        if log is None:
            continue
        docs_checked += 1
        violations = log.get("leak_violations") or []
        if violations:
            leaks_found += 1
            offending_docs.append(
                {
                    "doc_id": doc_id,
                    "span_types": sorted({v.get("span_type", "") for v in violations}),
                    "count": len(violations),
                }
            )
        # Independent re-check of every recorded request payload.
        recheck_violations: list[dict] = []
        for attempt in log.get("attempts") or []:
            request = attempt.get("request") or {}
            for message in request.get("messages") or []:
                content = message.get("content")
                if isinstance(content, str):
                    recheck_violations.extend(pii.assert_no_leak(content, registry))
        if recheck_violations:
            recheck_leak_docs += 1
            recheck_offending.append(
                {
                    "doc_id": doc_id,
                    "span_types": sorted({v.get("span_type", "") for v in recheck_violations}),
                    "count": len(recheck_violations),
                }
            )
    return {
        "docs_checked": docs_checked,
        "leaks_found": leaks_found,
        "offending_docs": offending_docs,
        "payload_recheck_leak_docs": recheck_leak_docs,
        "payload_recheck_offending_docs": recheck_offending,
        "verdict": "PASS" if leaks_found == 0 else "FAIL",
    }


# --- aggregation: routing ---------------------------------------------------------------


def routing_metrics(
    doc_routing: Sequence[dict],
) -> dict:
    """Auto-pass/review rates + miss rate + catch rate (DESIGN.md §4.7).

    ``doc_routing`` entries: ``{"doc_id": str, "decision": "auto_pass"|"review",
    "has_comparable_extraction": bool, "has_field_error": bool}`` — one per
    gold doc (parse_error docs without extraction are ``review`` with
    ``has_comparable_extraction=False``).

    - ``miss_rate``: auto_pass docs with ≥1 field error / all auto_pass docs;
    - ``catch_rate``: review docs WITH a comparable extraction and ≥1 field
      error / review docs with a comparable extraction (schema_error /
      parse_error review docs are reported separately as ``forced_review_docs``
      — they are router catches by construction but carry no field comparison).
    """
    auto_pass = [d for d in doc_routing if d["decision"] == "auto_pass"]
    review = [d for d in doc_routing if d["decision"] == "review"]
    auto_errors = [d for d in auto_pass if d["has_field_error"]]
    review_comparable = [d for d in review if d["has_comparable_extraction"]]
    review_errors = [d for d in review_comparable if d["has_field_error"]]
    forced = [d for d in review if not d["has_comparable_extraction"]]
    total = len(doc_routing)
    return {
        "total": total,
        "auto_pass": len(auto_pass),
        "review": len(review),
        "auto_pass_rate": len(auto_pass) / total if total else None,
        "review_rate": len(review) / total if total else None,
        "miss_rate": len(auto_errors) / len(auto_pass) if auto_pass else None,
        "miss_count": len(auto_errors),
        "catch_rate": len(review_errors) / len(review_comparable) if review_comparable else None,
        "catch_count": len(review_errors),
        "review_comparable": len(review_comparable),
        "forced_review_docs": len(forced),
        "miss_doc_ids": sorted(d["doc_id"] for d in auto_errors),
    }


def threshold_sweep(
    doc_rows: Sequence[dict],
    thresholds: Sequence[float],
    route_document,  # docintell.route.route_document (injected → testable)
) -> list[dict]:
    """Recompute the routing split at each threshold (pure, no re-LLM).

    ``doc_rows`` entries: ``{"doc_id": str, "extraction_row": dict | None,
    "document_row": dict}``. Uses the STORED ``self_confidence`` + rule caps via
    ``route_document`` — deterministic given the same DB state.
    """
    sweep: list[dict] = []
    for threshold in thresholds:
        auto_pass = 0
        review = 0
        auto_errors = 0
        for row in doc_rows:
            result = route_document(row["extraction_row"], row["document_row"], threshold)
            if result.decision == "auto_pass":
                auto_pass += 1
                if row.get("has_field_error"):
                    auto_errors += 1
            else:
                review += 1
        total = len(doc_rows)
        sweep.append(
            {
                "threshold": threshold,
                "auto_pass": auto_pass,
                "review": review,
                "auto_pass_rate": auto_pass / total if total else None,
                "review_rate": review / total if total else None,
                "miss_rate": auto_errors / auto_pass if auto_pass else None,
                "miss_count": auto_errors,
            }
        )
    return sweep


# --- robustness ---------------------------------------------------------------------------


def retry_stats(payload_log_by_doc: dict[str, dict | None]) -> dict:
    """Retry statistics from the recorded payload logs (§4.6 retries)."""
    docs_with_retries = 0
    retries_total = 0
    attempts_total = 0
    for log in payload_log_by_doc.values():
        if log is None:
            continue
        attempts = len(log.get("attempts") or [])
        attempts_total += attempts
        if attempts > 1:
            docs_with_retries += 1
            retries_total += attempts - 1
    return {
        "docs_logged": sum(1 for log in payload_log_by_doc.values() if log is not None),
        "attempts_total": attempts_total,
        "retries_total": retries_total,
        "docs_with_retries": docs_with_retries,
    }


def parse_payload_logs(raw_logs: dict[str, str | None]) -> dict[str, dict | None]:
    """Parse stored ``llm_payload_log`` JSON defensively (bad JSON → None)."""
    out: dict[str, dict | None] = {}
    for doc_id, raw in raw_logs.items():
        if not raw:
            out[doc_id] = None
            continue
        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError):
            out[doc_id] = None
            continue
        out[doc_id] = parsed if isinstance(parsed, dict) else None
    return out
