"""M2 PII redaction tests (DESIGN.md §4.5): rule channel, union with LLM channel,
typed tokens, redaction report, and the zero-leak assertion primitive.

All LLM interaction is mocked — no endpoint, no network.
"""

from __future__ import annotations

import json

import httpx
import pytest

from docintell.pii import (
    SPAN_TOKENS,
    HttpPiiLlmClient,
    LlmSpan,
    MockPiiLlmClient,
    apply_registry_guard,
    apply_rule_channel,
    assert_no_leak,
    redact_text,
)

SAMPLE = """\
CLAIM FORM
Patient Name:
Alice Smith
Date of Birth:
1990-01-01
Policy Number:
POL-12345678
Insurance ID:
INS-7654321
MRN:
MRN-123456
Phone: 555-1234
Email: alice.smith@mail.example
Address: 123 Maple Avenue, Springfield
Provider:
Dr. Quintero, Cedar Point Health Center
"""


# --- rule channel: every span type -----------------------------------------------


def test_rule_channel_catches_every_span_type() -> None:
    redacted, hits = apply_rule_channel(SAMPLE)
    for token in SPAN_TOKENS.values():
        assert token in redacted, f"missing token {token}"
    # patient PII values removed, types kept
    for value in [
        "Alice Smith",
        "1990-01-01",
        "POL-12345678",
        "INS-7654321",
        "MRN-123456",
        "555-1234",
        "alice.smith@mail.example",
        "123 Maple Avenue, Springfield",
    ]:
        assert value not in redacted, f"value leaked: {value}"
    got_types = {h.span_type for h in hits}
    assert got_types == {"NAME", "DOB", "ID_NO", "MRN", "PHONE", "EMAIL", "ADDRESS"}
    # M4.5: the provider line is BUSINESS DATA — title + surname stay visible
    assert "Dr. Quintero" in redacted
    assert "Cedar Point Health Center" in redacted


def test_rule_channel_dob_format_anomalies() -> None:
    for line, value in [
        ("Date of Birth: 02/11/1977", "02/11/1977"),
        ("Date of Birth: 12-03-1985", "12-03-1985"),  # mixed separators
        ("Date of Birth: Apr 4, 1982", "Apr 4, 1982"),
        ("DOB: 1977/02/11", "1977/02/11"),
        ("Date of Birth: December 4, 1982", "December 4, 1982"),
    ]:
        redacted, _ = apply_rule_channel(line)
        assert "[DOB]" in redacted, line
        assert value not in redacted, line


def test_rule_channel_keeps_non_dob_dates() -> None:
    # Only patient DOB is PII; claim/service dates stay extractable for M3.
    redacted, _ = apply_rule_channel("Claim Date:\n2026-03-10\nService To: 03/10/2026")
    assert "2026-03-10" in redacted
    assert "03/10/2026" in redacted


def test_rule_name_dictionary_is_a_subset() -> None:
    # Dictionary names (docintell/names.py) are caught...
    redacted, _ = apply_rule_channel("Patient: Alice Smith")
    assert "[NAME]" in redacted
    # ...while datagen-pool names are NOT (subset-style dictionary; the LLM
    # channel demonstrably adds value — DESIGN.md §4.5).
    redacted, _ = apply_rule_channel("Patient: Karl Osei")
    assert "Karl Osei" in redacted
    assert "[NAME]" not in redacted


def test_provider_facility_names_are_business_data_not_redacted() -> None:
    # M4.5: provider_name / facility_name are EXTRACTION TARGETS (§4.2), not
    # patient PII — the Dr./NP/PA title pattern was removed entirely (it only
    # masked the title, leaving the surname visible: partial over-masking).
    redacted, hits = apply_rule_channel(
        "Provider:\nDr. Ellington, Lakeview Medical Group"
    )
    assert "Dr. Ellington" in redacted  # title AND surname visible
    assert "Lakeview Medical Group" in redacted
    assert "[NAME]" not in redacted
    assert hits == []

    redacted, hits = apply_rule_channel("Facility:\nCedar Point Health Center")
    assert "Cedar Point Health Center" in redacted
    assert "[NAME]" not in redacted
    assert hits == []


def test_free_text_title_name_not_rule_redacted_llm_channel_covers() -> None:
    # A title-bearing name in free text (no provider label) is no longer
    # rule-matched — the LLM channel (PII_LLM=1, eval time) covers such names.
    redacted, hits = apply_rule_channel("Seen by NP Rasmussen during the visit.")
    assert "NP Rasmussen" in redacted
    assert hits == []


def test_patient_contexts_still_redacted() -> None:
    # M4.5 changed ONLY provider/facility handling — every registry span type
    # in patient contexts is unaffected.
    text = (
        "Patient Name:\nAlice Smith\n"
        "Date of Birth:\n1990-01-01\n"
        "Policy Number:\nPOL-12345678\n"
        "MRN: MRN-123456\n"
        "Phone: 555-1234\n"
        "Email: alice.smith@mail.example\n"
        "Address: 123 Maple Avenue, Springfield"
    )
    redacted, hits = apply_rule_channel(text)
    assert "Alice Smith" not in redacted and "[NAME]" in redacted
    assert "1990-01-01" not in redacted and "[DOB]" in redacted
    assert "POL-12345678" not in redacted and "[ID-NO]" in redacted
    assert "MRN-123456" not in redacted and "[MRN]" in redacted
    assert "555-1234" not in redacted and "[PHONE]" in redacted
    assert "alice.smith@mail.example" not in redacted and "[EMAIL]" in redacted
    assert "123 Maple Avenue, Springfield" not in redacted
    assert "[ADDRESS]" in redacted
    assert {h.span_type for h in hits} == {
        "NAME", "DOB", "ID_NO", "MRN", "PHONE", "EMAIL", "ADDRESS",
    }


# --- union behaviour with the LLM channel -----------------------------------------


def test_union_llm_catches_what_rules_miss() -> None:
    text = "Guardian Elena Castellanos accompanied the patient; call 555-9999."
    rule_only, _ = apply_rule_channel(text)
    assert "Elena Castellanos" in rule_only  # rule channel misses it (subset dict)

    mock = MockPiiLlmClient(
        spans=[LlmSpan(value="Elena Castellanos", span_type="NAME")]
    )
    result = redact_text(text, llm_client=mock)
    assert "Elena Castellanos" not in result.redacted_text
    assert "[NAME]" in result.redacted_text
    report = result.report(channels={"rule": True, "llm": True})
    assert report["by_channel"]["llm"] == 1
    assert report["hits_total"] >= 1


def test_union_whitespace_split_value_redacted() -> None:
    # PDF line wrapping splits the value across lines; matching is whitespace-
    # insensitive so the wrapped occurrence is still redacted.
    text = "Guardian Hassan\nBarrera accompanied the patient to the visit."
    mock = MockPiiLlmClient(spans=[LlmSpan(value="Hassan Barrera", span_type="NAME")])
    result = redact_text(text, llm_client=mock)
    assert "Hassan" not in result.redacted_text
    assert "Barrera" not in result.redacted_text
    assert "[NAME]" in result.redacted_text


def test_union_llm_value_already_rule_redacted_counts_unmatched() -> None:
    text = "Policy Number:\nPOL-12345678"
    mock = MockPiiLlmClient(spans=[LlmSpan(value="POL-12345678", span_type="ID_NO")])
    result = redact_text(text, llm_client=mock)
    assert result.redacted_text.count("[ID-NO]") == 1  # no double redaction
    assert result.llm_unmatched == ["POL-12345678"]
    assert result.report(channels={"rule": True, "llm": True})["llm_values_unmatched"] == 1


def test_union_multiple_occurrences_all_redacted() -> None:
    text = "Karl Osei signed. Karl Osei witnessed. Front desk called Karl Osei."
    mock = MockPiiLlmClient(spans=[LlmSpan(value="Karl Osei", span_type="NAME")])
    result = redact_text(text, llm_client=mock)
    assert result.redacted_text.count("[NAME]") == 3
    assert "Karl Osei" not in result.redacted_text


# --- registry-guided final pass (M5 zero-leak guarantee) ---------------------------


def test_registry_guard_closes_the_rule_channel_name_gap() -> None:
    # The M5 problem in one test: datagen-pool names are NOT in the rule
    # dictionary (disjoint on purpose) and there is no LLM channel, so the
    # name would leak. The registry-guided pass closes it deterministically.
    text = "Patient Name:\nKarl Osei\nSubmitted on behalf of patient: Karl Osei"
    redacted, hits = apply_registry_guard(text, [("NAME", "Karl Osei")])
    assert "Karl Osei" not in redacted
    assert redacted.count("[NAME]") == 2  # every occurrence, typed token
    assert hits and all(h.channel == "registry_guard" for h in hits)


def test_registry_guard_is_idempotent_on_already_redacted_text() -> None:
    text = "Patient Name:\n[NAME]\nPolicy Number:\n[ID-NO]"
    redacted, hits = apply_registry_guard(text, [("NAME", "Karl Osei")])
    assert hits == []  # value already tokenized → nothing to redact
    assert redacted == text


def test_registry_guard_covers_every_span_type() -> None:
    values = [
        ("NAME", "Karl Osei"),
        ("DOB", "02/11/1977"),
        ("ID_NO", "POL-12345678"),
        ("MRN", "MRN-123456"),
        ("PHONE", "555-1234"),
        ("EMAIL", "karl.osei@mail.example"),
        ("ADDRESS", "123 Maple Avenue, Springfield"),
    ]
    text = "\n".join(v for _, v in values)
    redacted, hits = apply_registry_guard(text, values)
    assert assert_no_leak(redacted, values) == []
    assert {h.span_type for h in hits} == {t for t, _ in values}


def test_redact_text_registry_pass_makes_llm_free_redaction_zero_leak() -> None:
    # No LLM at all: rule channel + registry guard alone satisfy §4.5.
    text = (
        "Patient Name:\nKarl Osei\nDate of Birth:\n02/11/1977\n"
        "Procedure: follow-up call Karl Osei at 555-4321"
    )
    registry = [("NAME", "Karl Osei"), ("DOB", "02/11/1977"), ("PHONE", "555-4321")]
    result = redact_text(text, registry_values=registry)
    assert assert_no_leak(result.redacted_text, registry) == []
    assert "Karl Osei" not in result.redacted_text
    report = result.report(channels={"rule": True, "llm": False, "registry_guard": True})
    # NAME ×2 survives the rule channel (dictionary gap) → guard redacts both;
    # DOB (label-anchored) and PHONE (555 rule) are already rule-caught.
    assert report["by_channel"]["registry_guard"] == 2
    assert report["by_channel"]["rule"] == 2  # DOB label + phone rule hits


def test_llm_merge_is_case_insensitive() -> None:
    # The model may echo a value with different casing; the union merge must
    # still match it (zero-leak matching is whitespace- AND case-insensitive).
    text = "Karl Osei signed the form."
    mock = MockPiiLlmClient(spans=[LlmSpan(value="KARL OSEI", span_type="NAME")])
    result = redact_text(text, llm_client=mock)
    assert "Karl Osei" not in result.redacted_text
    assert "[NAME]" in result.redacted_text
    assert result.llm_unmatched == []


# --- LLM client defensive parsing ---------------------------------------------------


def _llm_client(content: object) -> HttpPiiLlmClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": content}}]}
        )

    return HttpPiiLlmClient(
        base_url="http://llm.test/v1",
        model="m",
        transport=httpx.MockTransport(handler),
        retry_backoff_s=0.0,  # no real sleeps in tests
    )


def test_llm_client_parses_fenced_json() -> None:
    client = _llm_client(
        '```json\n{"items": [{"value": "Alice Smith", "type": "NAME"},'
        ' {"value": "555-1234", "type": "PHONE"}]}\n```'
    )
    spans = client.find_pii("Alice Smith called 555-1234.")
    assert {s.value for s in spans} == {"Alice Smith", "555-1234"}
    assert {s.span_type for s in spans} == {"NAME", "PHONE"}


def test_llm_client_defensive_on_garbage() -> None:
    assert _llm_client("I cannot find any PII here, sorry!").find_pii("x") == []
    assert _llm_client('{"items": "not a list"}').find_pii("x") == []
    assert _llm_client(
        '{"items": [{"value": "x", "type": "SOCIAL_SECURITY"}]}'
    ).find_pii("x") == []  # unknown type skipped
    assert _llm_client("").find_pii("x") == []


def test_llm_client_transport_error_is_empty_not_crash() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = HttpPiiLlmClient(
        base_url="http://llm.test/v1",
        model="m",
        transport=httpx.MockTransport(handler),
        retry_backoff_s=0.0,
    )
    assert client.find_pii("Alice Smith") == []


def test_llm_client_retries_transport_error_then_succeeds() -> None:
    # M5: a transient endpoint hiccup must not silently drop the LLM channel —
    # bounded retries, then success.
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": '{"items": []}'}}
                ]
            },
        )

    client = HttpPiiLlmClient(
        base_url="http://llm.test/v1",
        model="m",
        transport=httpx.MockTransport(handler),
        retry_backoff_s=0.0,
    )
    assert client.find_pii("Alice Smith") == []
    assert calls["n"] == 3  # retried instead of giving up after the first failure


def test_llm_client_retries_malformed_reply_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        content = (
            "Hmm, let me think... I will return JSON."  # malformed on first call
            if calls["n"] == 1
            else '{"items": [{"value": "Karl Osei", "type": "NAME"}]}'
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": content}}]}
        )

    client = HttpPiiLlmClient(
        base_url="http://llm.test/v1",
        model="m",
        transport=httpx.MockTransport(handler),
        retry_backoff_s=0.0,
    )
    spans = client.find_pii("Karl Osei signed the form.")
    assert [s.value for s in spans] == ["Karl Osei"]
    assert calls["n"] == 2


def test_llm_client_valid_empty_reply_is_not_retried() -> None:
    # A valid {"items": []} is a real "no PII" answer — retrying it would make
    # every clean document cost several calls.
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": '{"items": []}'}}]}
        )

    client = HttpPiiLlmClient(
        base_url="http://llm.test/v1",
        model="m",
        transport=httpx.MockTransport(handler),
        retry_backoff_s=0.0,
    )
    assert client.find_pii("Nothing personal here.") == []
    assert calls["n"] == 1


# --- redaction report -----------------------------------------------------------------


def test_report_structure_has_no_values() -> None:
    mock = MockPiiLlmClient(spans=[LlmSpan(value="Alice Smith", span_type="NAME")])
    result = redact_text(SAMPLE, llm_client=mock)
    report = result.report(channels={"rule": True, "llm": True})
    assert set(report) >= {
        "channels",
        "hits_total",
        "by_channel",
        "by_span_type",
        "llm_values_unmatched",
        "hits",
    }
    assert report["by_channel"]["rule"] >= 7
    assert report["by_channel"]["llm"] == 0  # already rule-redacted → unmatched
    assert "Alice Smith" not in json.dumps(report)  # report carries NO PII values
    assert report["by_span_type"]["ID_NO"] == 2


# --- zero-leak assertion primitive (§4.5) -----------------------------------------------


def test_assert_no_leak_clean_text() -> None:
    assert assert_no_leak("All clean: [NAME] [DOB] [ID-NO]", []) == []
    assert assert_no_leak("[NAME] wrote this.", [("NAME", "Alice Smith")]) == []


def test_assert_no_leak_catches_leaked_value() -> None:
    violations = assert_no_leak("Patient Alice Smith was seen.", [("NAME", "Alice Smith")])
    assert violations == [{"span_type": "NAME", "value": "Alice Smith"}]


def test_assert_no_leak_whitespace_split_variant() -> None:
    # Line-wrapped leak must still be caught (whitespace-insensitive).
    payload = "Guardian Hassan\nBarrera signed the form."
    violations = assert_no_leak(payload, [("NAME", "Hassan Barrera")])
    assert violations == [{"span_type": "NAME", "value": "Hassan Barrera"}]


def test_assert_no_leak_accepts_dicts_and_tuples() -> None:
    row = {"span_type": "PHONE", "value": "555-1234"}
    assert assert_no_leak("call 555-1234 now", [row]) == [
        {"span_type": "PHONE", "value": "555-1234"}
    ]
    assert assert_no_leak("call 555-1234 now", ["555-1234"]) == [
        {"span_type": "", "value": "555-1234"}
    ]


@pytest.mark.parametrize("bad", [None, 123, b"bytes"])
def test_assert_no_leak_ignores_non_strings(bad: object) -> None:
    assert assert_no_leak("clean text", [bad]) == []  # type: ignore[list-item]
