"""Conservative normalization and one non-redundant surface metric."""

from __future__ import annotations

import re
import unicodedata


def normalize_cosmetic(text: str) -> str:
    """Remove differences that generally do not represent reviewer effort."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(
        r"\b(\d[\d,]*(?:\.\d{1,2})?)\s*(?:usd|dollars?)\b",
        r"$\1",
        text,
    )
    # Normalize currency separators without changing its value.
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    # Surface scoring ignores punctuation. Critical values (including decimals and
    # identifiers) are compared separately before score caps are applied.
    text = re.sub(r"[^\w%$€£]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    return normalize_cosmetic(text).split()


def token_preservation(original: str, reviewed: str) -> float:
    """Normalized token-level Levenshtein similarity, in [0, 100]."""
    left, right = tokens(original), tokens(reviewed)
    if not left and not right:
        return 100.0
    if not left or not right:
        return 0.0

    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, start=1):
        current = [i]
        for j, b in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (a != b),
                )
            )
        previous = current
    distance = previous[-1]
    return round(100 * (1 - distance / max(len(left), len(right))), 2)
