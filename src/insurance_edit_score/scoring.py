"""Composite scoring policy."""

from __future__ import annotations

from typing import Any, Callable, Literal

from .critical import critical_changes
from .domain import analyze_domain_changes, material_modality_shift
from .gateway import judge_changes
from .normalization import normalize_cosmetic, token_preservation
from .nli import analyze_nli
from .semantic import embedding_comparison


Judge = Callable[[str, str, str | None], dict[str, Any]]
SemanticScorer = Callable[[str, str], dict[str, Any]]
NLIScorer = Callable[[str, str, str | None, dict[str, Any]], dict[str, Any]]
Mode = Literal["deterministic", "ai"]


def score_edit(
    original: str,
    reviewed: str,
    context: str | None = None,
    *,
    mode: Mode = "deterministic",
    judge: Judge = judge_changes,
    semantic_scorer: SemanticScorer = embedding_comparison,
    nli_scorer: NLIScorer = analyze_nli,
) -> dict[str, Any]:
    """Return a transparent 0-100 AI draft retention score."""
    if mode not in {"deterministic", "ai"}:
        raise ValueError("mode must be 'deterministic' or 'ai'")
    if original == reviewed or normalize_cosmetic(original) == normalize_cosmetic(reviewed):
        return {
            "mode": mode,
            "score": 100.0,
            "reviewer_effort": 0.0,
            "band": "accepted_as_is",
            "surface_preservation": 100.0,
            "semantic_preservation": 100.0,
            "embedding": None,
            "nli": None,
            "domain": None,
            "critical_changes": [],
            "penalized_critical_categories": [],
            "caps_applied": [],
            "judge": None,
        }

    surface = token_preservation(original, reviewed)
    critical = critical_changes(original, reviewed)
    embedding = semantic_scorer(original, reviewed) if mode == "deterministic" else None
    nli = nli_scorer(original, reviewed, context, embedding) if mode == "deterministic" else None
    domain = analyze_domain_changes(original, reviewed, context, embedding) if embedding else None
    assessment = judge(original, reviewed, context) if mode == "ai" else None
    semantic = float(embedding["score"] if embedding else assessment["semantic_preservation"])

    # Surface measures hands-on rewrite effort; semantic measures content retention.
    kinds = {item.kind for item in critical}
    modality_shift = material_modality_shift(original, reviewed)
    contradiction_signal = bool(
        (nli and nli["contradiction"])
        or (assessment and assessment["contradiction"])
        or (domain and domain["coverage_polarity_reversal"])
    )
    penalized_kinds = set(kinds)
    if not contradiction_signal:
        penalized_kinds.discard("negation")
    if not modality_shift and not contradiction_signal:
        penalized_kinds.discard("obligation")
    raw_score = 0.45 * surface + 0.55 * semantic
    # Each distinct critical category carries a modest penalty. Caps below protect
    # against a one-word material reversal being hidden by a long unchanged reply.
    raw_score -= min(20, 4 * len(penalized_kinds))

    caps: list[dict[str, Any]] = []
    if "obligation" in kinds and modality_shift:
        caps.append({"max_score": 60, "reason": "material_obligation_strength_changed"})
    if kinds & {"money", "percentage", "date_or_deadline"}:
        caps.append({"max_score": 70, "reason": "numeric_or_deadline_value_changed"})

    if nli:
        if nli["contradiction"]:
            caps.append({"max_score": 40, "reason": "local_nli_contradiction"})
        if nli["factual_correction"]:
            caps.append({"max_score": 55, "reason": "local_nli_factual_correction"})

    if domain:
        if domain["coverage_polarity_reversal"]:
            caps.append({"max_score": 40, "reason": "insurance_coverage_polarity_reversal"})
        if domain["context_confirmed_entities"]:
            caps.append({"max_score": 55, "reason": "context_confirmed_entity_correction"})
        elif domain["entity_change"]:
            caps.append({"max_score": 60, "reason": "named_entity_changed"})
        if domain["compliance_change"]:
            caps.append({"max_score": 50, "reason": "insurance_compliance_concept_changed"})
        if domain["material_content_change"]:
            caps.append({"max_score": 65, "reason": "context_grounded_material_content_changed"})

    if assessment:
        if assessment["contradiction"]:
            caps.append({"max_score": 40, "reason": "contradiction"})
        if assessment["factual_correction"]:
            caps.append({"max_score": 55, "reason": "factual_correction"})
        if assessment["compliance_change"]:
            caps.append({"max_score": 50, "reason": "compliance_change"})
        if assessment["missing_content"] and assessment["severity"] in {"medium", "high"}:
            caps.append({"max_score": 65, "reason": "material_content_changed"})

    final = max(0.0, min(100.0, raw_score))
    for cap in caps:
        final = min(final, cap["max_score"])
    final = round(final, 1)
    return {
        "mode": mode,
        "score": final,
        "reviewer_effort": round(100 - final, 1),
        "band": _band(final),
        "surface_preservation": surface,
        "semantic_preservation": semantic,
        "embedding": embedding,
        "nli": nli,
        "domain": domain,
        "critical_changes": [item.to_dict() for item in critical],
        "penalized_critical_categories": sorted(penalized_kinds),
        "caps_applied": caps,
        "judge": assessment,
    }


def _band(score: float) -> str:
    if score >= 95:
        return "accepted_as_is"
    if score >= 80:
        return "light_edit"
    if score >= 60:
        return "meaningful_edit"
    if score >= 40:
        return "major_edit"
    return "rewrite_or_critical_fix"
