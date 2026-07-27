from __future__ import annotations

import argparse
import json
from pathlib import Path

from .scoring import score_edit


def _read(value: str) -> str:
    return Path(value).read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a reviewed insurance reply")
    parser.add_argument("original", help="path to the AI-generated reply")
    parser.add_argument("reviewed", help="path to the human-reviewed reply")
    parser.add_argument("--context", help="path to relevant case/policy facts")
    parser.add_argument(
        "--mode", choices=("deterministic", "ai"), default="deterministic",
        help="scoring implementation to run (default: deterministic)",
    )
    args = parser.parse_args()
    result = score_edit(
        _read(args.original),
        _read(args.reviewed),
        _read(args.context) if args.context else None,
        mode=args.mode,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
