# Modified for PureLoRA+ (2026): portable configuration and host integration.
"""Resolve user-provided image paths and require a complete population."""
from __future__ import annotations

import os


def normalize_image_file(image_file: str) -> str:
    return os.path.normpath(str(image_file))


def resolve_image_path(image_folder: str, image_file: str) -> str:
    image_file = normalize_image_file(image_file)
    return image_file if os.path.isabs(image_file) else os.path.join(image_folder, image_file)


def is_missing_image(image_folder: str, image_file: str) -> bool:
    return not os.path.isfile(resolve_image_path(image_folder, image_file))


def filter_samples_with_existing_images(samples: list[dict], image_folder: str, *, data_path: str = ""):
    """Keep every configured sample or fail; never rewrite aliases or drop rows."""
    missing = [str(row["image"]) for row in samples if row.get("image") and is_missing_image(image_folder, row["image"])]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images in {data_path}: {missing[:5]}")
    return samples, []
