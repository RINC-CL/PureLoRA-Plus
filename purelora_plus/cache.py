"""Answer-free FP16 feature buffers with a global source-group partition.

``prepare_cache`` takes frozen features, integer ``task``, and string
``unit_id`` / ``group_id`` arrays. Stored buffers contain ``image``, ``text``,
``image_present``, ``text_present``, ``task``, ``partition`` (0 geometry,
1 calibration), ``unit_hash`` and ``group_hash``. No pickle is used.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np

MODALITIES = ("image", "text")


def identifier(value: str) -> bytes:
    return hashlib.blake2b(str(value).encode(), digest_size=16).digest()


def integer_vector(values, name: str, *, length: int | None = None) -> np.ndarray:
    x = np.asarray(values)
    if x.ndim != 1 or x.dtype.kind not in "iu" or (length is not None and len(x) != length):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return x.astype(np.int64)


def unit_vectors(values, present) -> np.ndarray:
    """Normalize observed rows in FP64; zero all unobserved feature slots."""
    x = np.asarray(values, dtype=np.float64).copy()
    mask = np.asarray(present)
    if x.ndim != 2 or not x.shape[1] or mask.shape != (len(x),):
        raise ValueError("Invalid feature or presence-mask dimensions")
    if mask.dtype.kind not in "biu" or np.any((mask != 0) & (mask != 1)):
        raise ValueError("Presence masks must contain only booleans or 0/1 integers")
    mask = mask.astype(bool)
    norms = np.linalg.norm(x[mask], axis=1)
    if not np.isfinite(x[mask]).all() or not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Observed features must be finite and nonzero")
    x[~mask] = 0
    x[mask] /= norms[:, None]
    return x


def quantize(values, present) -> np.ndarray:
    """Normalize once before FP16 storage; geometry renormalizes these values."""
    return unit_vectors(values, present).astype(np.float16)


def feature_arrays(features: Mapping, *, quantized: bool = False) -> dict[str, np.ndarray]:
    """Validate two modality matrices and make their numerical representation explicit."""
    result = {}
    rows = None
    for m in MODALITIES:
        if m not in features or m + "_present" not in features:
            raise ValueError(f"Missing {m} features or {m}_present mask")
        raw = np.asarray(features[m])
        observed = np.asarray(features[m + "_present"])
        normalized = unit_vectors(raw, observed)
        if rows is not None and len(raw) != rows:
            raise ValueError("Modality row counts differ")
        rows = len(raw)
        if quantized:
            if raw.dtype != np.float16:
                raise ValueError("Quantized caches must contain FP16 features; use prepare_cache first")
            result[m] = raw.copy()
            result[m][~observed.astype(bool)] = 0
        else:
            result[m] = normalized.astype(np.float16)
        result[m + "_present"] = observed.astype(bool)
    return result


def _hash_array(values, name: str, n: int) -> np.ndarray:
    x = np.asarray(values)
    if x.shape != (n,) or x.dtype.kind not in "VSU" or not x.dtype.itemsize:
        raise ValueError(f"{name} must contain one nonempty hash per row")
    if any(not bytes(value) if x.dtype.kind == "V" else not str(value) for value in x):
        raise ValueError(f"{name} contains an empty identifier")
    return x


def validate_cache(buffer: Mapping) -> tuple[dict[str, np.ndarray], int]:
    """Validate labels, observed modalities and source-group separation globally."""
    result = feature_arrays(buffer, quantized=True)
    n = len(result["image"])
    if not n:
        raise ValueError("Feature cache is empty")
    for name in ("task", "partition", "unit_hash", "group_hash"):
        if name not in buffer:
            raise ValueError(f"Feature cache is missing {name}")
    task = integer_vector(buffer["task"], "task", length=n)
    labels = np.unique(task)
    if not np.array_equal(labels, np.arange(len(labels))):
        raise ValueError("Task labels must be contiguous integers starting at zero")
    part = integer_vector(buffer["partition"], "partition", length=n)
    if not np.isin(part, (0, 1)).all():
        raise ValueError("partition must be 0 (geometry) or 1 (calibration)")
    for t in labels:
        if not all(np.any((task == t) & (part == p)) for p in (0, 1)):
            raise ValueError(f"Task {t} needs independent nonempty geometry and calibration rows")
    if np.any(~(result["image_present"] | result["text_present"])):
        raise ValueError("Each stored row must have an observed modality")
    unit = _hash_array(buffer["unit_hash"], "unit_hash", n)
    group = _hash_array(buffer["group_hash"], "group_hash", n)
    if len(np.unique(unit)) != n:
        raise ValueError("Duplicate unit hashes in cache")
    if np.intersect1d(group[part == 0], group[part == 1]).size:
        raise ValueError("Source-group leakage between geometry and calibration partitions")
    result.update(task=task, partition=part.astype(np.uint8), unit_hash=unit, group_hash=group)
    return result, len(labels)


def prepare_cache(features: Mapping, *, per_partition: int = 512) -> dict[str, np.ndarray]:
    """Globally hash groups, then independently sample <=512 rows/task/partition.

    The split and sampling salts match the released research implementation:
    ``split42:`` and ``sample42:``. A group always belongs to one partition,
    even when its rows have different task labels. Sampling never fills across
    partitions. Inputs must use globally unique, stable unit identifiers.
    """
    if isinstance(per_partition, bool) or not isinstance(per_partition, (int, np.integer)) or per_partition <= 0:
        raise ValueError("per_partition must be a positive integer")
    result = feature_arrays(features)
    n = len(result["image"])
    if "task" not in features or "unit_id" not in features or "group_id" not in features:
        raise ValueError("Raw features require task, unit_id and group_id arrays")
    task = integer_vector(features["task"], "task", length=n)
    ids = {}
    for name in ("unit_id", "group_id"):
        a = np.asarray(features[name])
        if a.shape != (n,) or a.dtype.kind != "U" or np.any(np.char.str_len(a) == 0):
            raise ValueError(f"{name} must contain one nonempty Unicode string per row")
        ids[name] = a
    if len(set(ids["unit_id"].tolist())) != n:
        raise ValueError("Duplicate unit identifiers")
    part = np.array([identifier("split42:" + g)[0] % 2 for g in ids["group_id"]], np.uint8)
    picked = []
    for t in np.unique(task):
        for p in (0, 1):
            indices = np.flatnonzero((task == t) & (part == p))
            if not len(indices):
                raise ValueError(f"Task {t} cannot form independent nonempty source-group partitions")
            picked.extend(sorted(indices, key=lambda i: identifier("sample42:" + ids["unit_id"][i]))[:per_partition])
    ix = np.asarray(picked, dtype=np.int64)
    result = {k: v[ix] for k, v in result.items()}
    result.update(task=task[ix], partition=part[ix],
                  unit_hash=np.array([identifier(u) for u in ids["unit_id"][ix]], dtype="V16"),
                  group_hash=np.array([identifier(g) for g in ids["group_id"][ix]], dtype="V16"))
    return validate_cache(result)[0]


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load plain arrays only; object arrays and pickle payloads are rejected."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def load_cache(paths: str | Path | list[str | Path]) -> dict[str, np.ndarray]:
    """Load one combined cache or concatenate task caches, then audit globally."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    if not paths:
        raise ValueError("At least one feature cache is required")
    buffers = [load_npz(p) for p in paths]
    keys = {m for m in MODALITIES} | {m + "_present" for m in MODALITIES} | {"task", "partition", "unit_hash", "group_hash"}
    if any(not keys.issubset(b) for b in buffers):
        raise ValueError("Input cache is missing required fields")
    merged = {k: np.concatenate([b[k] for b in buffers], axis=0) for k in sorted(keys)}
    return validate_cache(merged)[0]


def save_npz(path: str | Path, arrays: Mapping) -> None:
    """Write to exactly the requested file name, without implicit suffixes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
