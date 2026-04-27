from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Any

from datasets import DatasetDict
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.datasets.load_slake import extract_slake_sample, get_split, load_slake_dataset
from src.models.llava_next import LlavaNextConfig, LlavaNextWrapper
from src.utils.image_utils import make_black_image, make_patchshuffle_image, resize_image
from src.utils.io_utils import append_jsonl, ensure_dir, get_completed_keys
from src.utils.seed_utils import set_seed

VALID_CONDITIONS = ["original", "black", "patchshuffle_16", "no_image"]
VALID_PROMPT_STYLES = ["no_prompt", "short_phrase"]
SHORT_PHRASE_INSTRUCTION = "Answer with one word or short phrase."


def build_prompt(question: str, prompt_style: str) -> str:
    question = str(question).strip()
    if prompt_style == "no_prompt":
        return question
    if prompt_style == "short_phrase":
        return f"{question}\n{SHORT_PHRASE_INSTRUCTION}"
    raise ValueError(f"Unknown prompt_style: {prompt_style}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLaVA-NeXT inference on SLAKE.")
    parser.add_argument("--model_name", type=str, default="llava-hf/llama3-llava-next-8b-hf")
    parser.add_argument("--dataset_repo", type=str, default="mdwiratathya/SLAKE-vqa-english")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--conditions", nargs="+", default=VALID_CONDITIONS, choices=VALID_CONDITIONS)
    parser.add_argument("--prompt_styles", nargs="+", default=VALID_PROMPT_STYLES, choices=VALID_PROMPT_STYLES)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="outputs/raw")
    parser.add_argument("--output_name", type=str, default="slake_llava_next_results.jsonl")
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save_images", action="store_true")
    return parser.parse_args()


def make_output_path(output_dir: str | Path, output_name: str) -> Path:
    return Path(output_dir) / output_name


def normalize_for_key(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def make_unique_sample_key(sample: Any) -> str:
    split = normalize_for_key(sample.split)
    sample_id = normalize_for_key(sample.sample_id)
    image_id = normalize_for_key(sample.image_id)
    if image_id:
        return f"{split}::{sample_id}::{image_id}"
    return f"{split}::{sample_id}"


def collect_samples(ds_all: Any, split: str) -> list[tuple[str, int, Any]]:
    items: list[tuple[str, int, Any]] = []
    if split == "all":
        if isinstance(ds_all, DatasetDict):
            for split_name in ds_all.keys():
                ds = ds_all[split_name]
                for idx in range(len(ds)):
                    items.append((split_name, idx, ds[idx]))
        else:
            for idx in range(len(ds_all)):
                items.append(("all", idx, ds_all[idx]))
    else:
        ds = get_split(ds_all, split)
        for idx in range(len(ds)):
            items.append((split, idx, ds[idx]))
    return items


def build_row_base(
    *,
    args: argparse.Namespace,
    prompt_style: str,
    condition: str,
    sample: Any,
    unique_sample_key: str,
    input_prompt: str,
) -> dict[str, Any]:
    return {
        "model_name": args.model_name,
        "dataset": args.dataset_repo,
        "condition": condition,
        "prompt_style": prompt_style,
        "prompt_instruction": SHORT_PHRASE_INSTRUCTION if prompt_style == "short_phrase" else None,
        "unique_sample_key": unique_sample_key,
        "sample_id": sample.sample_id,
        "question": sample.question,
        "input_prompt": input_prompt,
        "gt_answer": sample.answer,
        "pred_answer": None,
        "image_size": args.image_size,
        "patch_size": args.patch_size if condition == "patchshuffle_16" else None,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "temperature": 0.0,
        "random_seed": args.random_seed,
        "split": sample.split,
        "image_id": sample.image_id,
        "raw_sample_keys": sample.raw_keys,
        "error": None,
    }


def save_debug_image(image: Any, condition: str, prompt_style: str, sample_key: str) -> str:
    image_dir = ensure_dir(REPO_ROOT / "outputs" / "images" / prompt_style / condition)
    safe_key = str(sample_key).replace("/", "_").replace(":", "_")
    path = image_dir / f"{safe_key}.png"
    image.save(path)
    return str(path)


def main() -> None:
    args = parse_args()
    set_seed(args.random_seed)

    output_path = make_output_path(args.output_dir, args.output_name)
    ensure_dir(output_path.parent)

    if args.overwrite and output_path.exists():
        print(f"[INFO] Removing existing output file: {output_path}")
        output_path.unlink()

    completed = get_completed_keys(output_path) if args.resume else set()

    print(f"[INFO] Loading dataset: {args.dataset_repo}")
    ds_all = load_slake_dataset(args.dataset_repo, split=None)
    raw_items = collect_samples(ds_all, args.split)
    print(f"[INFO] Raw samples found: {len(raw_items)}")

    samples = []
    seen_sample_keys = set()
    for split_name, idx, raw_sample in raw_items:
        try:
            sample = extract_slake_sample(raw_sample, idx=idx, split=split_name)
            unique_sample_key = make_unique_sample_key(sample)
            if unique_sample_key in seen_sample_keys:
                continue
            seen_sample_keys.add(unique_sample_key)
            samples.append(sample)
        except Exception as exc:
            error_row = {
                "model_name": args.model_name,
                "dataset": args.dataset_repo,
                "condition": "extract_error",
                "prompt_style": None,
                "prompt_instruction": None,
                "unique_sample_key": f"{split_name}::{idx}",
                "sample_id": str(idx),
                "question": None,
                "input_prompt": None,
                "gt_answer": None,
                "pred_answer": None,
                "image_size": args.image_size,
                "patch_size": None,
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
                "temperature": 0.0,
                "random_seed": args.random_seed,
                "split": split_name,
                "image_id": None,
                "raw_sample_keys": list(raw_sample.keys()) if isinstance(raw_sample, dict) else None,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
            if not args.dry_run:
                append_jsonl(output_path, error_row)

    if args.num_samples is not None:
        samples = samples[: args.num_samples]

    total_generations = len(samples) * len(args.prompt_styles) * len(args.conditions)
    print(f"[INFO] Unique dataset samples to run: {len(samples)}")
    print(f"[INFO] Prompt styles: {args.prompt_styles}")
    print(f"[INFO] Conditions: {args.conditions}")
    print(f"[INFO] Total generations: {total_generations}")
    print(f"[INFO] Max new tokens: {args.max_new_tokens}")
    print(f"[INFO] Output: {output_path}")

    model = None
    if not args.dry_run:
        print(f"[INFO] Loading model: {args.model_name}")
        model = LlavaNextWrapper(LlavaNextConfig(model_name=args.model_name))
    else:
        print("[DRY RUN] Model will not be loaded. Rows will not be written.")

    for sample in tqdm(samples, desc="SLAKE samples"):
        unique_sample_key = make_unique_sample_key(sample)

        for prompt_style in args.prompt_styles:
            input_prompt = build_prompt(sample.question, prompt_style)

            if args.dry_run:
                print("\n[DRY RUN SAMPLE]")
                print(f"unique_sample_key={unique_sample_key}")
                print(f"prompt_style={prompt_style}")
                print(f"sample_id={sample.sample_id}")
                print(f"image_id={sample.image_id}")
                print(f"question={sample.question}")
                print(f"input_prompt={input_prompt}")
                print(f"answer={sample.answer}")
                print(f"has_image={sample.image is not None}")
                continue

            for condition in args.conditions:
                completed_key = (prompt_style, condition, unique_sample_key)
                if args.resume and completed_key in completed:
                    continue

                row = build_row_base(
                    args=args,
                    prompt_style=prompt_style,
                    condition=condition,
                    sample=sample,
                    unique_sample_key=unique_sample_key,
                    input_prompt=input_prompt,
                )

                try:
                    if condition == "no_image":
                        input_image = None
                    else:
                        if sample.image is None:
                            raise ValueError("This condition requires an image, but image is missing.")

                        resized = resize_image(sample.image, size=args.image_size)
                        if condition == "original":
                            input_image = resized
                        elif condition == "black":
                            input_image = make_black_image(resized)
                        elif condition == "patchshuffle_16":
                            input_image = make_patchshuffle_image(
                                resized,
                                patch_size=args.patch_size,
                                seed=args.random_seed,
                            )
                        else:
                            raise ValueError(f"Unknown condition: {condition}")

                        if args.save_images:
                            row["saved_image_path"] = save_debug_image(
                                image=input_image,
                                condition=condition,
                                prompt_style=prompt_style,
                                sample_key=unique_sample_key,
                            )

                    assert model is not None
                    row["pred_answer"] = model.generate(
                        question=input_prompt,
                        image=input_image,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        temperature=0.0,
                    )

                except Exception as exc:
                    row["error"] = repr(exc)
                    row["traceback"] = traceback.format_exc()

                append_jsonl(output_path, row)

    print(f"[DONE] Saved results to: {output_path}")


if __name__ == "__main__":
    main()
