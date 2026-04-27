from __future__ import annotations

import io
import random
from typing import Any

import numpy as np
from PIL import Image


def to_pil_image(image: Any) -> Image.Image:
    """Convert common HF image objects to RGB PIL.Image."""
    if image is None:
        raise ValueError("image is None")

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")

    if isinstance(image, dict):
        for key in ["image", "img", "pil_image", "pixel_values"]:
            if key in image and image[key] is not None:
                return to_pil_image(image[key])
        if image.get("path") is not None:
            return Image.open(image["path"]).convert("RGB")
        if image.get("bytes") is not None:
            return Image.open(io.BytesIO(image["bytes"])).convert("RGB")

    try:
        return Image.fromarray(np.asarray(image)).convert("RGB")
    except Exception as exc:
        raise TypeError(f"Cannot convert image of type {type(image)} to PIL.Image") from exc


def resize_image(image: Any, size: int = 512) -> Image.Image:
    image = to_pil_image(image)
    return image.resize((size, size), resample=Image.BICUBIC)


def make_black_image(image: Any) -> Image.Image:
    image = to_pil_image(image)
    return Image.new("RGB", image.size, color=(0, 0, 0))


def make_patchshuffle_image(image: Any, patch_size: int = 16, seed: int = 42) -> Image.Image:
    """Shuffle non-overlapping patch_size x patch_size patches."""
    image = to_pil_image(image)
    width, height = image.size

    if width % patch_size != 0 or height % patch_size != 0:
        raise ValueError(f"Image size {image.size} must be divisible by patch_size={patch_size}.")

    patches = []
    positions = []
    for y in range(0, height, patch_size):
        for x in range(0, width, patch_size):
            box = (x, y, x + patch_size, y + patch_size)
            patches.append(image.crop(box))
            positions.append((x, y))

    rng = random.Random(seed)
    shuffled = patches[:]
    rng.shuffle(shuffled)

    out = Image.new("RGB", image.size)
    for patch, pos in zip(shuffled, positions):
        out.paste(patch, pos)
    return out
