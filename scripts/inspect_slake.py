from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.datasets.load_slake import extract_slake_sample, get_split, load_slake_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect SLAKE dataset structure.")
    parser.add_argument("--dataset_repo", type=str, default="mdwiratathya/SLAKE-vqa-english")
    parser.add_argument("--split", type=str, default="test")
    return parser.parse_args()


def safe_preview(value):
    text = str(value)
    if len(text) > 300:
        return text[:300] + "..."
    return text


def main() -> None:
    args = parse_args()
    ds_all = load_slake_dataset(args.dataset_repo, split=None)

    print(f"Dataset repo: {args.dataset_repo}")
    if hasattr(ds_all, "keys"):
        print(f"Split names: {list(ds_all.keys())}")
    else:
        print("Split names: single Dataset object")

    ds = get_split(ds_all, args.split)
    print(f"Selected split: {args.split}")
    print(f"Num rows: {len(ds)}")
    print(f"Columns: {ds.column_names}")

    raw = ds[0]
    print("\nFirst raw sample preview:")
    for k, v in raw.items():
        print(f"  {k}: {type(v)} | {safe_preview(v)}")

    sample = extract_slake_sample(raw, idx=0, split=args.split)
    print("\nExtracted sample:")
    print(json.dumps({
        "sample_id": sample.sample_id,
        "image_id": sample.image_id,
        "split": sample.split,
        "question": sample.question,
        "answer": sample.answer,
        "has_image": sample.image is not None,
        "image_size": sample.image.size if sample.image is not None else None,
        "raw_keys": sample.raw_keys,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
