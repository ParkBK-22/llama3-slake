from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from PIL import Image

from src.utils.image_utils import to_pil_image


@dataclass
class SlakeSample:
    image: Image.Image | None
    question: str
    answer: Any
    sample_id: str
    image_id: str | None
    split: str
    raw_keys: list[str]


def load_slake_dataset(dataset_repo: str, split: str | None = None) -> Dataset | DatasetDict:
    if split is None:
        return load_dataset(dataset_repo)
    return load_dataset(dataset_repo, split=split)


def get_split(ds_all: Dataset | DatasetDict, split: str) -> Dataset:
    if isinstance(ds_all, DatasetDict):
        if split in ds_all:
            return ds_all[split]
        available = list(ds_all.keys())
        raise KeyError(f"Split '{split}' not found. Available splits: {available}")
    return ds_all


def _first_existing(sample: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in sample and sample[key] is not None:
            return sample[key]
    return None


def extract_slake_sample(sample: dict[str, Any], idx: int | None = None, split: str = "test") -> SlakeSample:
    """
    Robustly extract image, question, answer, sample_id, image_id from SLAKE-like samples.
    """
    raw_keys = list(sample.keys()) if isinstance(sample, dict) else []

    image_obj = _first_existing(
        sample,
        ["image", "img", "Image", "image_data", "pil_image", "jpg", "png"],
    )
    image = to_pil_image(image_obj) if image_obj is not None else None

    question = _first_existing(
        sample,
        ["question", "Question", "q", "query", "text", "prompt"],
    )
    if question is None:
        raise KeyError(f"Could not find question field. keys={raw_keys}")
    question = str(question)

    answer = _first_existing(
        sample,
        ["answer", "Answer", "answers", "label", "gt_answer", "gt"],
    )

    sample_id = _first_existing(
        sample,
        ["sample_id", "id", "qid", "question_id", "questionId", "qid_en", "uid"],
    )
    if sample_id is None:
        sample_id = idx
    sample_id = str(sample_id)

    image_id = _first_existing(
        sample,
        ["image_id", "img_id", "imageId", "img_name", "image_name", "filename", "file_name"],
    )
    image_id = None if image_id is None else str(image_id)

    return SlakeSample(
        image=image,
        question=question,
        answer=answer,
        sample_id=sample_id,
        image_id=image_id,
        split=split,
        raw_keys=raw_keys,
    )
