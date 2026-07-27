"""Auditable insurance-domain rules used by deterministic scoring."""

from __future__ import annotations

from collections import Counter
import re
from typing import Any


ENTITY_PATTERN = re.compile(
    r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:[ \t]+(?:[A-Z][a-z]+|[A-Z]{2,})){1,2}\b"
)
ENTITY_EXCLUSIONS = {
    "claims team", "claim team", "case team", "hello avery", "hello jordan",
    "hello morgan", "hello riley", "hello taylor", "thank you", "kind regards",
}

COMPLIANCE_CONCEPTS = {
    "consent_or_authorization": re.compile(r"(?i)\b(?:consent|authori[sz](?:e|ed|ation))\b"),
    "appeal_or_review_right": re.compile(r"(?i)\b(?:appeal|request\s+(?:an?\s+)?(?:internal\s+)?review|review\s+right)\b"),
    "repair_shop_choice": re.compile(r"(?i)\b(?:any\s+licensed\s+(?:repair\s+)?shop|choose\s+(?:your\s+)?(?:repair\s+)?shop|shop\s+choice)\b"),
    "data_minimization": re.compile(r"(?i)\b(?:only\s+the\s+necessary|necessary\s+(?:claim\s+)?information|authorized\s+(?:inspection\s+)?vendor)\b"),
    "represented_party": re.compile(r"(?i)\b(?:represented|your\s+attorney|through\s+(?:your|the)\s+attorney)\b"),
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "by", "can",
    "for", "from", "has", "have", "i", "in", "is", "it", "of", "on",
    "or", "our", "please", "that", "the", "this", "to", "we", "will",
    "with", "you", "your",
}


def analyze_domain_changes(
    original: str,
    reviewed: str,
    context: str | None,
    embedding: dict[str, Any],
) -> dict[str, Any]:
    before_entities, after_entities = _entities(original), _entities(reviewed)
    removed_entities = sorted((before_entities - after_entities).elements())
    added_entities = sorted((after_entities - before_entities).elements())
    context_folded = (context or "").casefold()
    confirmed_entities = [entity for entity in added_entities if entity.casefold() in context_folded]

    before_compliance = _concepts(original)
    after_compliance = _concepts(reviewed)
    context_compliance = _concepts(context or "")
    compliance_changes = sorted(before_compliance ^ after_compliance)
    grounded_compliance = sorted(set(compliance_changes) & (after_compliance | context_compliance))

    additions = _unmatched_grounded(
        embedding.get("reverse_alignments", []), context or ""
    )
    removals = _unmatched_grounded(
        embedding.get("alignments", []), context or ""
    )
    return {
        "removed_entities": removed_entities,
        "added_entities": added_entities,
        "context_confirmed_entities": confirmed_entities,
        "entity_change": bool(removed_entities or added_entities),
        "compliance_changes": compliance_changes,
        "grounded_compliance_changes": grounded_compliance,
        "compliance_change": bool(grounded_compliance),
        "material_additions": additions,
        "material_removals": removals,
        "material_content_change": bool(additions or removals),
        "coverage_polarity_reversal": coverage_polarity_reversal(original, reviewed),
    }


def material_modality_shift(original: str, reviewed: str) -> bool:
    """Detect meaningful strength changes while ignoring polite request syntax."""
    before, after = _modality_levels(original), _modality_levels(reviewed)
    if not before and not after:
        return False
    if not before or not after:
        # Adding/removing a strong obligation is material. A lone "will" or
        # "could" often comes from positive/polite reframing and needs NLI rather
        # than an automatic cap.
        return 3 in before or 3 in after
    return before != after


def coverage_polarity_reversal(original: str, reviewed: str) -> bool:
    """Catch high-risk cover/exclude and apply/not-apply reversals."""
    positive = re.compile(r"(?i)\b(?:cover(?:s|ed)?|included?|appl(?:y|ies))\b")
    negative = re.compile(
        r"(?i)\b(?:not\s+covered|does\s+not\s+apply|do\s+not\s+apply|"
        r"exclud(?:e|es|ed)|den(?:y|ies|ied))\b"
    )
    polarity_changed = bool(
        (positive.search(original) and negative.search(reviewed))
        or (negative.search(original) and positive.search(reviewed))
    )
    if not polarity_changed:
        return False
    before, after = _tokens(original), _tokens(reviewed)
    if not before or not after:
        return False
    return len(before & after) / min(len(before), len(after)) >= 0.25


def _modality_levels(text: str) -> Counter[int]:
    text = re.sub(r"(?i)\b(?:could|would|can)\s+you(?:\s+please)?\b", "request", text)
    levels = Counter()
    patterns = (
        (3, r"(?i)\b(?:must|required|shall|need(?:s|ed)?\s+to)\b"),
        (2, r"(?i)\b(?:will|should)\b"),
        (1, r"(?i)\b(?:may|might|could)\b"),
    )
    for level, pattern in patterns:
        levels[level] += len(re.findall(pattern, text))
    return levels


def _entities(text: str) -> Counter[str]:
    values = []
    for match in ENTITY_PATTERN.finditer(text):
        value = match.group(0).strip()
        tokens = value.split()
        if tokens and tokens[0].casefold() in {"a", "an", "the", "this", "our", "your"}:
            tokens = tokens[1:]
            value = " ".join(tokens)
        if len(tokens) < 2:
            continue
        folded = value.casefold()
        if folded in ENTITY_EXCLUSIONS or folded.startswith("hello "):
            continue
        values.append(value)
    return Counter(values)


def _concepts(text: str) -> set[str]:
    return {name for name, pattern in COMPLIANCE_CONCEPTS.items() if pattern.search(text)}


def _unmatched_grounded(alignments: list[dict[str, Any]], context: str) -> list[dict[str, Any]]:
    context_tokens = _tokens(context)
    if not context_tokens:
        return []
    results = []
    for item in alignments:
        unit = item["source"]
        unit_tokens = _tokens(unit)
        if len(unit_tokens) < 3 or _is_boilerplate(unit):
            continue
        context_coverage = len(unit_tokens & context_tokens) / len(unit_tokens)
        similarity = float(item["similarity"])
        if similarity < 0.72 and context_coverage >= 0.30:
            results.append(
                {
                    "claim": unit,
                    "closest_match": item["match"],
                    "similarity": similarity,
                    "context_coverage": round(context_coverage, 3),
                }
            )
    return results


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return {_stem(word) for word in words if word not in STOPWORDS and len(word) > 1}


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 3:
            return word[: -len(suffix)]
    return word


def _is_boilerplate(text: str) -> bool:
    folded = text.casefold().strip(" ,.!")
    return folded.startswith("hello ") or folded in {
        "regards", "thank you", "kind regards", "claims team", "case team"
    }
