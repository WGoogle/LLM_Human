"""Deterministic checks for small edits with potentially large consequences."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import re


@dataclass(frozen=True)
class CriticalChange:
    kind: str
    removed: list[str]
    added: list[str]
    severity: str

    def to_dict(self) -> dict:
        return asdict(self)


MONTHS = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?"
)

PATTERNS: dict[str, re.Pattern[str]] = {
    "money": re.compile(r"(?i)(?:[$€£]\s?\d[\d,]*(?:\.\d{1,2})?|\d[\d,]*(?:\.\d{1,2})?\s?(?:usd|cad|eur|gbp|dollars?))"),
    "percentage": re.compile(r"(?i)\b\d+(?:\.\d+)?\s?(?:%(?!\w)|percent\b)"),
    "date_or_deadline": re.compile(rf"(?i)\b(?:\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}|(?:{MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?|\d+\s+(?:calendar\s+|business\s+)?days?)\b"),
    "identifier": re.compile(r"(?i)\b(?:policy|claim|case|reference|member|account)\s*(?:(?:number|no\.?|#|id)\s*[:#-]?\s*[a-z0-9][a-z0-9-]{2,}|[:#-]\s*[a-z0-9][a-z0-9-]{2,}|(?=[a-z0-9-]*\d)[a-z0-9][a-z0-9-]{3,})\b"),
    "negation": re.compile(r"(?i)\b(?:no|not|never|neither|nor|cannot|can't|won't|isn't|aren't|wasn't|weren't|without|excluded?|denied?)\b"),
    "obligation": re.compile(r"(?i)\b(?:must|required|shall|should|may|might|could|will|need(?:s|ed)?\s+to)\b"),
}

SEVERITY = {
    "negation": "high",
    "obligation": "high",
    "money": "high",
    "percentage": "high",
    "date_or_deadline": "high",
    "identifier": "medium",
}


def _canonical(value: str, kind: str) -> str:
    normalized = re.sub(r"[\s,]+", "", value.casefold()).replace("percent", "%")
    if kind == "money":
        suffixes = {
            "dollars": "$",
            "dollar": "$",
            "usd": "$",
            "eur": "€",
            "gbp": "£",
            "cad": "cad",
        }
        for suffix, prefix in suffixes.items():
            if normalized.endswith(suffix):
                return prefix + normalized[: -len(suffix)]
    return normalized


def _values(kind: str, pattern: re.Pattern[str], text: str) -> Counter[str]:
    if kind == "obligation":
        # "Could you please send..." is a polite imperative, not a weakening of
        # the underlying request.
        text = re.sub(
            r"(?i)\b(?:could|would|can)\s+you(?:\s+please)?\b",
            "request",
            text,
        )
    return Counter(_canonical(match.group(0), kind) for match in pattern.finditer(text))


def critical_changes(original: str, reviewed: str) -> list[CriticalChange]:
    changes: list[CriticalChange] = []
    for kind, pattern in PATTERNS.items():
        before, after = _values(kind, pattern, original), _values(kind, pattern, reviewed)
        if before == after:
            continue
        changes.append(
            CriticalChange(
                kind=kind,
                removed=sorted((before - after).elements()),
                added=sorted((after - before).elements()),
                severity=SEVERITY[kind],
            )
        )
    return changes
