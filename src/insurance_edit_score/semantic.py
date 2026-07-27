"""Local semantic comparison using Sentence Transformers."""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Any


DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"

DOMAIN_TERMS = (
    (r"\bPOL\s+form\b|\bproof[- ]of[- ]loss(?:\s+form)?\b", "proof of loss form"),
    (r"\bACV\b|\bactual cash value\b", "actual cash value"),
    (r"\bALE(?:\s+expenses)?\b|\badditional living expenses\b", "additional living expenses"),
    (r"\bOEM\b|\boriginal equipment manufacturer\b", "original equipment manufacturer"),
    (r"\bEOB\b|\bexplanation of benefits\b", "explanation of benefits"),
    (r"\b(?:photographs|photos|pictures)\b", "photographs"),
    (r"\bget in touch\b|\bcontact\b", "contact"),
)


class SemanticModelError(RuntimeError):
    """Raised when the optional local semantic model cannot be used."""


def split_units(text: str) -> list[str]:
    """Split a reply into short sentence/claim units suitable for MPNet."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Newlines, sentence endings, semicolons, and list markers are useful claim
    # boundaries. Avoid comma splitting because it destroys ordinary prose.
    pieces = re.split(
        r"(?:\n+|(?<=[.!?])\s+|\s*;\s*|^\s*(?:[-*•]|\d+[.)])\s+)",
        normalized,
        flags=re.MULTILINE,
    )
    return [re.sub(r"\s+", " ", piece).strip() for piece in pieces if piece.strip()]


def canonicalize_domain_terms(text: str) -> str:
    """Normalize a small, auditable insurance vocabulary for embedding only."""
    for pattern, replacement in DOMAIN_TERMS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SemanticModelError(
            "sentence-transformers is required for deterministic scoring; "
            "install the project dependencies"
        ) from exc
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:  # model loading errors vary across torch/transformers
        raise SemanticModelError(f"Could not load embedding model {model_name!r}: {exc}") from exc


def embedding_comparison(
    original: str,
    reviewed: str,
    *,
    model_name: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Return bidirectional, token-weighted semantic preservation.

    Each claim in A selects its closest claim in B and vice versa. Averaging both
    directions penalizes additions and removals while remaining insensitive to order.
    """
    source_units, reviewed_units = split_units(original), split_units(reviewed)
    if not source_units and not reviewed_units:
        return _empty_result(100.0)
    if not source_units or not reviewed_units:
        return _empty_result(0.0)

    model = _load_model(model_name)
    source_candidates = _alignment_candidates(source_units)
    reviewed_candidates = _alignment_candidates(reviewed_units)
    texts_to_embed = list(
        dict.fromkeys(
            canonicalize_domain_terms(text)
            for text in [
                *source_units,
                *reviewed_units,
                *(item["text"] for item in source_candidates),
                *(item["text"] for item in reviewed_candidates),
                original,
                reviewed,
            ]
        )
    )
    encoded = model.encode(
        texts_to_embed,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = dict(zip(texts_to_embed, encoded))

    def vector(text: str):
        return vectors[canonicalize_domain_terms(text)]

    forward_matches = []
    for unit in source_units:
        scored = [(float(vector(unit) @ vector(item["text"])), item) for item in reviewed_candidates]
        similarity, best = max(scored, key=lambda item: item[0])
        forward_matches.append(
            {
                "source": unit,
                "match": best["text"],
                "similarity": round(similarity, 4),
            }
        )
    reverse_matches = []
    for unit in reviewed_units:
        scored = [(float(vector(unit) @ vector(item["text"])), item) for item in source_candidates]
        similarity, best = max(scored, key=lambda item: item[0])
        reverse_matches.append(
            {
                "source": unit,
                "match": best["text"],
                "similarity": round(similarity, 4),
            }
        )

    forward = _weighted_average(forward_matches)
    reverse = _weighted_average(reverse_matches)
    alignment = (forward + reverse) / 2
    document_similarity = max(0.0, min(1.0, float(vector(original) @ vector(reviewed))))
    # Whole-document similarity rescues sentence split/merge and prose-to-list
    # formatting. Claim alignment still supplies at least 30% of the result so a
    # globally similar reply cannot entirely hide unmatched details.
    combined = 0.7 * max(alignment, document_similarity) + 0.3 * alignment
    score = round(100 * combined, 2)
    return {
        "score": max(0.0, min(100.0, score)),
        "source_coverage": round(100 * forward, 2),
        "reviewed_coverage": round(100 * reverse, 2),
        "alignment_score": round(100 * alignment, 2),
        "document_similarity": round(100 * document_similarity, 2),
        "model": model_name,
        "source_units": len(source_units),
        "reviewed_units": len(reviewed_units),
        "alignments": forward_matches,
        "reverse_alignments": reverse_matches,
    }


def _weighted_average(matches: list[dict[str, Any]]) -> float:
    weights = [max(1, len(item["source"].split())) for item in matches]
    similarities = [max(0.0, min(1.0, item["similarity"])) for item in matches]
    return sum(weight * similarity for weight, similarity in zip(weights, similarities)) / sum(weights)


def _alignment_candidates(units: list[str]) -> list[dict[str, Any]]:
    candidates = [{"text": unit, "unit_count": 1} for unit in units]
    candidates.extend(
        {"text": f"{units[index]} {units[index + 1]}", "unit_count": 2}
        for index in range(len(units) - 1)
    )
    return candidates


def _empty_result(score: float) -> dict[str, Any]:
    return {
        "score": score,
        "source_coverage": score,
        "reviewed_coverage": score,
        "alignment_score": score,
        "document_similarity": score,
        "model": DEFAULT_MODEL,
        "source_units": 0,
        "reviewed_units": 0,
        "alignments": [],
        "reverse_alignments": [],
    }
