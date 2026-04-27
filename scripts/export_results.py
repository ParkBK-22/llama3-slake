from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export JSONL results to CSV/XLSX without scoring.")
    parser.add_argument("--input", type=str, default="outputs/raw/slake_llava_next_results.jsonl")
    parser.add_argument("--output_dir", type=str, default="outputs/tables")
    parser.add_argument("--prefix", type=str, default="slake_llava_next_results")
    parser.add_argument("--top_k", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    seen = set()
    duplicates = 0

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (
                row.get("prompt_style"),
                row.get("condition"),
                row.get("unique_sample_key", row.get("sample_id")),
            )
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            rows.append(row)

    df = pd.DataFrame(rows)

    preferred_cols = [
        "prompt_style",
        "condition",
        "split",
        "sample_id",
        "unique_sample_key",
        "question",
        "gt_answer",
        "pred_answer",
        "input_prompt",
        "prompt_instruction",
        "error",
        "image_id",
        "model_name",
        "dataset",
        "max_new_tokens",
        "image_size",
        "patch_size",
        "do_sample",
        "temperature",
        "random_seed",
    ]
    cols = [c for c in preferred_cols if c in df.columns]
    df = df[cols + [c for c in df.columns if c not in cols]]

    csv_path = output_dir / f"{args.prefix}.csv"
    xlsx_path = output_dir / f"{args.prefix}.xlsx"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    summary_rows = []
    if len(df) > 0:
        for (prompt_style, condition), group in df.groupby(["prompt_style", "condition"], dropna=False):
            preds = group["pred_answer"].fillna("").astype(str)
            summary_rows.append({
                "prompt_style": prompt_style,
                "condition": condition,
                "num_rows": len(group),
                "num_errors": int(group["error"].notna().sum()) if "error" in group.columns else 0,
                "avg_pred_len_chars": float(preds.str.len().mean()),
                "avg_pred_len_words": float(preds.apply(lambda x: len(x.split())).mean()),
            })
    summary_df = pd.DataFrame(summary_rows)

    freq_rows = []
    if len(df) > 0:
        for (prompt_style, condition), group in df.groupby(["prompt_style", "condition"], dropna=False):
            counts = Counter(group["pred_answer"].fillna("").astype(str))
            for answer, count in counts.most_common(args.top_k):
                freq_rows.append({
                    "prompt_style": prompt_style,
                    "condition": condition,
                    "pred_answer": answer,
                    "count": count,
                })
    freq_df = pd.DataFrame(freq_rows)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        df.to_excel(writer, sheet_name="Results", index=False)
        freq_df.to_excel(writer, sheet_name="Frequent Answers", index=False)

    print(f"input: {input_path}")
    print(f"rows exported: {len(df)}")
    print(f"duplicates skipped: {duplicates}")
    print(f"saved csv: {csv_path}")
    print(f"saved xlsx: {xlsx_path}")
    if len(summary_df) > 0:
        print(summary_df)


if __name__ == "__main__":
    main()
