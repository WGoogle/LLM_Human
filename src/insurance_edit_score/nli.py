"""Local contradiction and context-entailment analysis."""

from __future__ import annotations

from functools import lru_cache
from math import exp
from typing import Any

from .semantic import split_units


DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
LABELS = ("contradiction", "entailment", "neutral")


class NLIModelError(RuntimeError):
    pass


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise NLIModelError("sentence-transformers is required for the deterministic mode") from exc
    try:
        return CrossEncoder(model_name)
    except Exception as exc:
        raise NLIModelError(f"Could not load NLI model {model_name!r}: {exc}") from exc


def analyze_nli(
    original: str,
    reviewed: str,
    context: str | None,
    embedding: dict[str, Any],
    *,
    model_name: str = DEFAULT_NLI_MODEL,
) -> dict[str, Any]:
    """Analyze aligned claims and, when present, ground both texts in context."""
    aligned = [
        (item["source"], item["match"])
        for item in [
            *embedding.get("alignments", []),
            *embedding.get("reverse_alignments", []),
        ]
        if item["source"].casefold() != item["match"].casefold()
        # NLI is unreliable for weakly aligned sentences (for example a status
        # statement aligned to a courtesy phrase). Critical rules still handle
        # small, high-risk edits even when alignment falls below this threshold.
        and float(item["similarity"]) >= 0.55
        and _is_content_claim(item["source"])
        and _is_content_claim(item["match"])
    ]
    aligned = list(dict.fromkeys(aligned))
    pairs = []
    pair_kinds = []
    for source, match in aligned:
        pairs.extend([(source, match), (match, source)])
        pair_kinds.extend(["a_to_b", "b_to_a"])

    source_units = _content_units(original)
    reviewed_units = _content_units(reviewed)
    if context:
        pairs.extend((context, unit) for unit in source_units)
        pair_kinds.extend("context_to_a" for _ in source_units)
        pairs.extend((context, unit) for unit in reviewed_units)
        pair_kinds.extend("context_to_b" for _ in reviewed_units)

    if not pairs:
        return _empty_result(model_name)

    logits = _load_model(model_name).predict(pairs, show_progress_bar=False)
    probabilities = [_softmax([float(value) for value in row]) for row in logits]
    records = [
        {
            "kind": kind,
            "premise": premise,
            "hypothesis": hypothesis,
            **{label: round(probability, 4) for label, probability in zip(LABELS, probs)},
        }
        for kind, (premise, hypothesis), probs in zip(pair_kinds, pairs, probabilities)
    ]

    pair_records = [item for item in records if item["kind"] in {"a_to_b", "b_to_a"}]
    context_a = [item for item in records if item["kind"] == "context_to_a"]
    context_b = [item for item in records if item["kind"] == "context_to_b"]
    contradiction = max((item["contradiction"] for item in pair_records), default=0.0)
    source_support = max((item["entailment"] for item in context_a), default=0.0)
    reviewed_support = max((item["entailment"] for item in context_b), default=0.0)
    source_conflict = max((item["contradiction"] for item in context_a), default=0.0)
    reviewed_conflict = max((item["contradiction"] for item in context_b), default=0.0)
    factual_correction = (
        reviewed_support >= 0.65
        and (source_conflict >= 0.60 or reviewed_support - source_support >= 0.35)
        and reviewed_conflict < 0.35
    )
    return {
        "model": model_name,
        "contradiction_probability": round(contradiction, 4),
        "contradiction": contradiction >= 0.70,
        "factual_correction": factual_correction,
        "source_context_support": round(source_support, 4),
        "reviewed_context_support": round(reviewed_support, 4),
        "source_context_conflict": round(source_conflict, 4),
        "reviewed_context_conflict": round(reviewed_conflict, 4),
        "comparisons": records,
    }


def _content_units(text: str) -> list[str]:
    units = split_units(text)
    # Greetings and sign-offs are poor NLI hypotheses and create noisy maxima.
    return [unit for unit in units if len(unit.split()) >= 4][:12]


def _is_content_claim(text: str) -> bool:
    folded = text.casefold().strip()
    if len(folded.split()) < 3:
        return False
    return not folded.startswith(("hello ", "thank you", "regards", "kind regards", "claims team"))


def _softmax(values: list[float]) -> list[float]:
    peak = max(values)
    exponentials = [exp(value - peak) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _empty_result(model_name: str) -> dict[str, Any]:
    return {
        "model": model_name,
        "contradiction_probability": 0.0,
        "contradiction": False,
        "factual_correction": False,
        "source_context_support": 0.0,
        "reviewed_context_support": 0.0,
        "source_context_conflict": 0.0,
        "reviewed_context_conflict": 0.0,
        "comparisons": [],
    }
