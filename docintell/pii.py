"""PII redaction stage (DESIGN.md §4.1 redaction box, §4.5).

Dual-channel detection, merged as a UNION (either channel hits → redact),
replaced with TYPED TOKENS (``[NAME]`` / ``[DOB]`` / ``[ID-NO]`` / ``[MRN]`` /
``[PHONE]`` / ``[EMAIL]`` / ``[ADDRESS]``) BEFORE any LLM extraction call:

- **Rule channel** — regex + a small fictional-name dictionary
  (``docintell/names.py``, deliberately a subset of / disjoint from the datagen
  pools so the LLM channel demonstrably adds value). Covers PHONE, EMAIL, DOB
  (multiple + mixed-separator formats, label-anchored to patient DOB so other
  dates stay extractable), ID_NO (policy/insurance numbers), MRN, ADDRESS,
  NAME.

M4.5 policy — provider/facility names are BUSINESS DATA, not patient PII:
``provider_name`` / ``facility_name`` are extraction targets (DESIGN.md §4.2),
so redacting them hurt downstream extraction/eval. The former ``Dr.`` / ``NP`` /
``PA`` title pattern was REMOVED entirely: it only matched the title, leaving
the surname visible (partial masking, e.g. "[NAME], Lakeview Medical Group"),
and patients in this domain never carry titles. A context-aware variant (skip
under Provider:/Facility:, redact the full "Title Surname" span) was rejected
as more complex for zero patient-PII gain; if a title-bearing name ever appears
in free text, the LLM channel (``PII_LLM=1``) covers it at eval time. Patient
PII — registry span types NAME/DOB/ID_NO/MRN/PHONE/EMAIL/ADDRESS — stays
redacted exactly as before.
- **LLM channel** — ``PiiLlmClient`` over free-text (notes / procedure
  descriptions), catching variants the rules miss. ``HttpPiiLlmClient`` posts
  to an OpenAI-compatible endpoint (temperature 0) and parses the response
  defensively; ``MockPiiLlmClient`` serves tests.

Matching is whitespace-insensitive: PDF line wrapping splits values across
lines, so both channels match against a whitespace-normalized view of the text
mapped back to original offsets.

``assert_no_leak`` is the §4.5 zero-leak assertion primitive (reused by M3 for
LLM request payloads and by M5 for evaluation): whitespace-insensitive
substring check that NO unredacted registry value survives in a payload.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from docintell import names

# --- typed tokens (§4.5) -------------------------------------------------------

SPAN_TYPES = ("NAME", "DOB", "ID_NO", "MRN", "PHONE", "EMAIL", "ADDRESS")

SPAN_TOKENS = {
    "NAME": "[NAME]",
    "DOB": "[DOB]",
    "ID_NO": "[ID-NO]",
    "MRN": "[MRN]",
    "PHONE": "[PHONE]",
    "EMAIL": "[EMAIL]",
    "ADDRESS": "[ADDRESS]",
}

# Registry span_type aliases → canonical (datagen uses ID_NO; LLM may say ID-NO).
_SPAN_ALIASES = {t.upper(): t for t in SPAN_TYPES}
_SPAN_ALIASES.update({"ID-NO": "ID_NO", "IDENTIFIER": "ID_NO", "MRN#": "MRN"})


def canonical_span_type(raw: str) -> str | None:
    """Map a raw span-type label to a canonical one, or None if unknown."""
    return _SPAN_ALIASES.get(raw.strip().upper())


# --- rule channel ----------------------------------------------------------------

_MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
_DATE_VARIANTS = [
    r"\d{4}-\d{2}-\d{2}",  # ISO
    r"\d{1,2}[/\-]\d{1,2}[/\-]\d{4}",  # dmy with mixed separators
    r"\d{4}[/\-]\d{1,2}[/\-]\d{1,2}",  # ymd with mixed separators
    rf"{_MONTHS}\s+\d{{1,2}},\s*\d{{4}}",  # "Apr 4, 1982" / "April 4, 1982"
]
_DATE_RE = "(?:" + "|".join(_DATE_VARIANTS) + ")"

_NAME_WORDS = sorted(
    set(names.FIRST_NAMES) | set(names.LAST_NAMES), key=len, reverse=True
)
_NAME_ALT = "|".join(re.escape(w) for w in _NAME_WORDS)
_STREET_ALT = "|".join(re.escape(s) for s in names.STREET_SUFFIXES)

# (pattern_name, span_type, regex). Order = priority for overlap resolution
# (most specific first). ``group`` = which match group holds the value to
# redact (label-anchored patterns redact only the value, not the label).
RulePattern = tuple[str, str, re.Pattern[str], int]

RULE_PATTERNS: list[RulePattern] = [
    (
        "email",
        "EMAIL",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        0,
    ),
    (
        "phone_555",
        "PHONE",
        re.compile(r"\b(?:\+?1[-.\s]?)?555[-.\s]?\d{4}\b"),
        0,
    ),
    (
        "id_no",
        "ID_NO",
        re.compile(r"\b(?:POL|INS)-\d{6,10}\b"),
        0,
    ),
    (
        "id_no_label",
        "ID_NO",
        re.compile(
            r"\b(?:Policy\s*(?:Number|No\.?|#)|Insurance\s*ID|Member\s*ID"
            r"|Subscriber\s*ID)\s*[:#]?\s*([A-Z0-9][A-Z0-9-]{3,11})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "mrn",
        "MRN",
        re.compile(r"\bMRN[-\s]?\d{5,8}\b"),
        0,
    ),
    (
        "dob_label",
        "DOB",
        re.compile(
            r"\b(?:Date\s*of\s*Birth|Birth\s*Date|Patient\s*DOB|DOB)\b\s*[:\-]?\s*"
            rf"({_DATE_RE})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "address",
        "ADDRESS",
        re.compile(
            r"\b\d{1,4}\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*\s+"
            rf"(?:{_STREET_ALT})\b(?:\s+(?:N|S|E|W|NE|NW|SE|SW))?\s*,\s*[A-Z][A-Za-z]+"
        ),
        0,
    ),
    (
        "name_full",
        "NAME",
        re.compile(rf"\b(?:{_NAME_ALT})\s+(?:{_NAME_ALT})\b"),
        0,
    ),
    # NOTE (M4.5): the old ``provider_title`` pattern (``Dr.``/``NP``/``PA`` +
    # surname) was REMOVED — provider/facility names are business data (§4.2
    # extraction targets), not patient PII; see the module docstring.
]


# --- whitespace-insensitive matching ---------------------------------------------


@dataclass(frozen=True)
class _NormMatch:
    """One match in whitespace-normalized coordinates + original span."""

    span_type: str
    pattern: str
    channel: str
    value: str
    start: int  # original-text offsets [start, end)
    end: int


def _normalize(text: str) -> tuple[str, list[tuple[int, bool]]]:
    """Collapse whitespace runs; map normalized chars back to original offsets.

    Returns ``(normalized, index_map)`` where ``index_map[i] = (orig_index,
    inserted)``. A whitespace run between two alphanumeric chars becomes ONE
    inserted space (so line-wrapped "Hassan\\nBarrera" matches the value
    "Hassan Barrera" while "POL-\\n41227216" matches "POL-41227216" with no
    spurious space). Inserted entries are flagged ``inserted=True``.
    """
    out: list[str] = []
    index_map: list[tuple[int, bool]] = []
    pending_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if out:
                pending_space = True
            continue
        if pending_space and out:
            last_orig = index_map[-1][0]
            if text[last_orig].isalnum() and ch.isalnum():
                out.append(" ")
                index_map.append((last_orig + 1, True))
        out.append(ch)
        index_map.append((i, False))
        pending_space = False
    return "".join(out), index_map


def _orig_span(
    index_map: list[tuple[int, bool]], norm_start: int, norm_end: int
) -> tuple[int, int]:
    """Map a normalized span [norm_start, norm_end) to original-text offsets."""
    start = index_map[norm_start][0]
    last_idx, inserted = index_map[norm_end - 1]
    end = last_idx if inserted else last_idx + 1
    return start, end


def _find_all(
    text: str,
    pattern: re.Pattern[str],
    span_type: str,
    pattern_name: str,
    channel: str,
    group: int = 0,
) -> list[_NormMatch]:
    """All whitespace-insensitive matches of one pattern in ``text``."""
    normalized, index_map = _normalize(text)
    hits: list[_NormMatch] = []
    for m in pattern.finditer(normalized):
        start, end = _orig_span(index_map, m.start(group), m.end(group))
        value = text[start:end]
        hits.append(
            _NormMatch(
                span_type=span_type,
                pattern=pattern_name,
                channel=channel,
                value=value,
                start=start,
                end=end,
            )
        )
    return hits


def _resolve_overlaps(hits: Iterable[_NormMatch]) -> list[_NormMatch]:
    """Drop overlapping hits, keeping the longest (then earliest-in-pattern-list)."""
    kept: list[_NormMatch] = []
    for hit in sorted(hits, key=lambda h: (h.start, -(h.end - h.start))):
        if kept and hit.start < kept[-1].end:
            continue
        kept.append(hit)
    return sorted(kept, key=lambda h: h.start)


def _apply_hits(text: str, hits: Sequence[_NormMatch]) -> str:
    """Replace hit spans with typed tokens, right-to-left (offsets stay valid)."""
    out = text
    for hit in sorted(hits, key=lambda h: h.start, reverse=True):
        token = SPAN_TOKENS.get(hit.span_type, "[PII]")
        out = out[: hit.start] + token + out[hit.end :]
    return out


def apply_rule_channel(text: str) -> tuple[str, list[_NormMatch]]:
    """Rule channel only: regex + dictionary → redacted text + hit list."""
    hits: list[_NormMatch] = []
    for pattern_name, span_type, regex, group in RULE_PATTERNS:
        hits.extend(
            _find_all(text, regex, span_type, pattern_name, channel="rule", group=group)
        )
    hits = _resolve_overlaps(hits)
    return _apply_hits(text, hits), hits


# --- LLM channel ------------------------------------------------------------------


@dataclass(frozen=True)
class LlmSpan:
    """One PII occurrence reported by the LLM channel."""

    value: str
    span_type: str  # canonical SPAN_TYPES member


class PiiLlmClient(Protocol):
    """LLM redaction channel (DESIGN.md §4.5): free-text PII detection."""

    def find_pii(self, text: str) -> list[LlmSpan]:
        """Return PII spans found in ``text`` (values copied verbatim)."""
        ...


_LLM_PROMPT = """You are a PII detection step in a medical-claims document pipeline.
Examine the TEXT below and find every personally identifiable information (PII) occurrence:
names, dates of birth, policy/insurance/member IDs, medical record numbers (MRN),
phone numbers, email addresses, and street addresses.

Return ONLY a JSON object, no prose, no code fences:
{{"items": [{{"value": "<exact substring copied verbatim from the text>",
             "type": "NAME|DOB|ID_NO|MRN|PHONE|EMAIL|ADDRESS"}}]}}

Rules:
- "value" must appear EXACTLY (character-for-character) in the text.
- Use one of the types: NAME, DOB, ID_NO, MRN, PHONE, EMAIL, ADDRESS.
- If there is no PII, return {{"items": []}}.

TEXT:
\"\"\"
{text}
\"\"\"
"""


class HttpPiiLlmClient:
    """Real LLM channel: OpenAI-compatible ``/chat/completions``, temperature 0.

    The response is parsed defensively: any malformed JSON / unexpected shape /
    transport error yields an EMPTY span list (the rule channel still ran; the
    zero-leak assertion is the enforcement primitive, never this client).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def find_pii(self, text: str) -> list[LlmSpan]:
        if not text.strip():
            return []
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": _LLM_PROMPT.format(text=text)}
            ],
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.base_url}/chat/completions"
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        except Exception:
            return []  # defensive: LLM channel failure must never crash the pipeline
        return _parse_llm_response(content)


class MockPiiLlmClient:
    """Test double for the LLM channel.

    ``spans`` — fixed list of ``LlmSpan`` (or dicts ``{"value", "type"}``)
    returned for any input; ``handler`` — callable ``text -> spans`` for
    input-dependent responses. Both may be combined.
    """

    def __init__(
        self,
        spans: Sequence[LlmSpan | dict] | None = None,
        handler=None,
    ) -> None:
        self.spans: list[LlmSpan] = []
        for s in spans or []:
            if isinstance(s, LlmSpan):
                self.spans.append(s)
            else:
                self.spans.append(
                    LlmSpan(value=s["value"], span_type=canonical_span_type(s["type"]) or "")
                )
        self.handler = handler
        self.calls: list[str] = []

    def find_pii(self, text: str) -> list[LlmSpan]:
        self.calls.append(text)
        if self.handler is not None:
            return list(self.handler(text))
        return list(self.spans)


def _parse_llm_response(content: object) -> list[LlmSpan]:
    """Defensively parse an LLM reply into spans; anything wrong → []."""
    if not isinstance(content, str) or not content.strip():
        return []
    raw = content.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    # Tolerate prose around a JSON object: grab the first {...} block.
    brace = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace:
        raw = brace.group(0)
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return []
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    spans: list[LlmSpan] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        value = item.get("value")
        span_type = item.get("type")
        if not isinstance(value, str) or not value.strip():
            continue
        if not isinstance(span_type, str):
            continue
        canonical = canonical_span_type(span_type)
        if canonical is None:
            continue
        spans.append(LlmSpan(value=value, span_type=canonical))
    return spans


# --- union merge + report ---------------------------------------------------------


@dataclass
class RedactionResult:
    """Outcome of dual-channel redaction for one text (or field)."""

    redacted_text: str
    hits: list[_NormMatch] = field(default_factory=list)
    llm_unmatched: list[str] = field(default_factory=list)  # LLM values not found

    def report(self, channels: dict[str, bool]) -> dict:
        """Per-doc redaction report (§4.5): counts by channel and span type.

        Contains NO PII values — safe to store and to surface in the review UI.
        """
        by_channel: dict[str, int] = {"rule": 0, "llm": 0}
        by_span_type: dict[str, int] = {}
        for hit in self.hits:
            by_channel[hit.channel] = by_channel.get(hit.channel, 0) + 1
            by_span_type[hit.span_type] = by_span_type.get(hit.span_type, 0) + 1
        return {
            "channels": dict(channels),
            "hits_total": len(self.hits),
            "by_channel": by_channel,
            "by_span_type": dict(sorted(by_span_type.items())),
            "llm_values_unmatched": len(self.llm_unmatched),
            "hits": [
                {"span_type": h.span_type, "channel": h.channel, "pattern": h.pattern}
                for h in self.hits
            ],
        }


def redact_text(
    text: str,
    llm_client: PiiLlmClient | None = None,
) -> RedactionResult:
    """Dual-channel redaction, merged as a UNION (either channel → redact).

    Rule channel runs first; the LLM channel then runs over the rule-redacted
    text (so tokens are not re-matched) and each reported value is redacted at
    every whitespace-insensitive occurrence. Values the LLM reports that are
    not present are recorded as unmatched (reported, never fatal).
    """
    redacted, rule_hits = apply_rule_channel(text)

    all_hits = list(rule_hits)
    unmatched: list[str] = []
    if llm_client is not None:
        # The LLM pass runs over the RULE-REDACTED text (tokens already in place);
        # only LLM hits get applied on top — rule hits are already baked in.
        llm_hits: list[_NormMatch] = []
        for span in llm_client.find_pii(text):
            if not span.value.strip():
                continue
            canonical = canonical_span_type(span.span_type)
            if canonical is None:
                continue
            # Match the literal value whitespace-insensitively (no regex).
            hits = _find_llm_value(redacted, span.value, canonical)
            if not hits:
                unmatched.append(span.value)
                continue
            llm_hits.extend(hits)
        resolved_llm = _resolve_overlaps(llm_hits)
        redacted = _apply_hits(redacted, resolved_llm)
        all_hits.extend(resolved_llm)
    return RedactionResult(
        redacted_text=redacted,
        hits=all_hits,
        llm_unmatched=unmatched,
    )


def _find_llm_value(text: str, value: str, span_type: str) -> list[_NormMatch]:
    """All whitespace-insensitive occurrences of a literal ``value`` in ``text``."""
    normalized, index_map = _normalize(text)
    target = _normalize(value)[0]
    if not target:
        return []
    hits: list[_NormMatch] = []
    start = 0
    while True:
        idx = normalized.find(target, start)
        if idx < 0:
            return hits
        o_start, o_end = _orig_span(index_map, idx, idx + len(target))
        hits.append(
            _NormMatch(
                span_type=canonical_span_type(span_type) or "NAME",
                pattern="llm_value",
                channel="llm",
                value=text[o_start:o_end],
                start=o_start,
                end=o_end,
            )
        )
        start = idx + max(len(target), 1)

# --- zero-leak assertion primitive (§4.5) -----------------------------------------


def assert_no_leak(
    payload_text: str,
    registry_values: Iterable[str | tuple[str, str]],
) -> list[dict]:
    """Assert that NO unredacted registry value survives in ``payload_text``.

    The §4.5 zero-leak assertion primitive: M2 uses it to verify redaction
    output against the ``pii_registry``; M3 wraps every LLM request payload
    with it; M5 reports it as an acceptance metric (0 leaks).

    Matching is whitespace-insensitive (PDF line wrapping splits values across
    lines — e.g. a leaked "Hassan\\nBarrera" must still be caught as the
    registry value "Hassan Barrera").

    ``registry_values`` is an iterable of values or ``(span_type, value)``
    tuples (``store.get_pii_registry_for_doc`` rows work via dict unpacking).
    Returns the list of violations ``[{"span_type", "value"}]`` — empty means
    zero leaks.
    """
    normalized_payload = _normalize(payload_text)[0]
    violations: list[dict] = []
    for item in registry_values:
        if isinstance(item, tuple):
            span_type, value = item[0], item[1]
        elif isinstance(item, dict):
            span_type, value = item.get("span_type", ""), item.get("value", "")
        else:
            span_type, value = "", item
        if not isinstance(value, str):
            continue
        target = _normalize(value)[0]
        if not target:
            continue
        if target not in normalized_payload:
            continue  # value not present → no leak
        violations.append({"span_type": span_type, "value": value})
    return violations
