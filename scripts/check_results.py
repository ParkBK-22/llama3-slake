from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check JSONL result counts.")
    parser.add_argument("--input", type=str, default="outputs/raw/slake_llava_next_results.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.input)
    counter = Counter()
    errors = 0
    seen = set()
    dups = 0
    rows = 0

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            key = (row.get("prompt_style"), row.get("condition"), row.get("unique_sample_key", row.get("sample_id")))
            if key in seen:
                dups += 1
            seen.add(key)
            counter[(row.get("prompt_style"), row.get("condition"))] += 1
            if row.get("error"):
                errors += 1

    print(f"file: {path}")
    print(f"total rows: {rows}")
    print(f"duplicate rows: {dups}")
    print(f"error rows: {errors}")
    print("counts:")
    for key, value in sorted(counter.items()):
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
