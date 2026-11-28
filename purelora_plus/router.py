"""Within-task OAS geometry (WPM) and task-equal soft-target RSC.

This module uses frozen feature arrays only. It does not train experts, encode
images/text, run a language model, or generate answers.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Mapping

import numpy as np
from sklearn.covariance import OAS

from .cache import MODALITIES, feature_arrays, integer_vector, load_npz, save_npz, unit_vectors, validate_cache

PROTOCOL = "feature1024_group_split_soft_target_newton_v1"
STATE_VERSION = 1
EPS = 1e-8


def fit_geometry(buffer: Mapping, tasks: int) -> tuple[dict, dict]:
    """Fit FP32 means/center/whitener from partition 0, with within-task OAS.

    Observed FP16 rows are renormalized in FP64 before fitting. A completely
    absent modality has no expert support. A present but degenerate covariance
    raises an error rather than adding an unreported ridge or fallback metric.
    """
    selected = np.asarray(buffer["partition"]) == 0
    targets = np.asarray(buffer["task"])
    state, diagnostics = {}, {}
    for m in MODALITIES:
        mask = np.asarray(buffer[m + "_present"], bool) & selected
        x = unit_vectors(buffer[m], mask)
        counts = np.bincount(targets[mask], minlength=tasks)
        means = np.zeros((tasks, x.shape[1]), dtype=np.float64)
        for t in range(tasks):
            if counts[t]:
                means[t] = x[mask & (targets == t)].mean(0)
        if not np.any(mask):
            center = np.zeros(x.shape[1], np.float32)
            whitener = np.eye(x.shape[1], dtype=np.float32)
            diagnostics[m] = {"observed_fit": 0, "available": False}
        else:
            residual = x[mask] - means[targets[mask]]
            if len(residual) < 2:
                raise ValueError(f"Insufficient observed {m} geometry features")
            oas = OAS(assume_centered=True, store_precision=False).fit(residual)
            eigenvalues, eigenvectors = np.linalg.eigh(oas.covariance_)
            if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
                raise ValueError(f"Degenerate within-task OAS covariance for {m}")
            center = x[mask].mean(0).astype(np.float32)
            whitener = ((eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T).astype(np.float32)
            diagnostics[m] = dict(observed_fit=int(mask.sum()), available=True, shrinkage=float(oas.shrinkage_),
                                  eigen_min=float(eigenvalues[0]), eigen_max=float(eigenvalues[-1]))
        state.update({m + "_means": means.astype(np.float32), m + "_counts": counts,
                      m + "_center": center, m + "_whitener": whitener})
    return state, diagnostics


class Scorer:
    """Average valid image/text cosine evidence per expert.

    Centered prototypes or queries of norm <=1e-8 are omitted, following the
    prefix-stage scorer. Unsupported experts receive -inf; rows with no usable
    expert evidence receive zero scores, giving an equal prior over all experts.
    """

    def __init__(self, geometry: Mapping, *, white: bool = True):
        self.tasks = len(geometry["image_counts"])
        self.parts = {}
        for m in MODALITIES:
            counts = integer_vector(geometry[m + "_counts"], m + "_counts", length=self.tasks)
            means = np.asarray(geometry[m + "_means"], np.float64)
            center = np.asarray(geometry[m + "_center"], np.float64)
            w = np.asarray(geometry[m + "_whitener"], np.float64)
            if (means.ndim != 2 or means.shape[0] != self.tasks or not means.shape[1]
                    or center.shape != (means.shape[1],) or w.shape != (means.shape[1], means.shape[1])
                    or np.any(counts < 0) or not all(np.isfinite(a).all() for a in (means, center, w))):
                raise ValueError(f"Invalid {m} geometry")
            centered = means - center if white else means
            transformed = centered @ w if white else centered
            norms = np.linalg.norm(transformed, axis=1)
            valid = (counts > 0) & (np.linalg.norm(centered, axis=1) > EPS) & (norms > EPS)
            if not np.isfinite(transformed).all():
                raise ValueError("Nonfinite transformed prototype")
            anchors = np.zeros_like(transformed)
            anchors[valid] = transformed[valid] / norms[valid, None]
            self.parts[m] = (anchors, valid, center if white else None, w if white else None)

    def __call__(self, features: Mapping) -> np.ndarray:
        n = len(features["image"])
        total = np.zeros((n, self.tasks), np.float64)
        count = np.zeros((n, self.tasks), np.uint8)
        for m in MODALITIES:
            anchors, valid, center, w = self.parts[m]
            present = np.asarray(features[m + "_present"], bool)
            raw = unit_vectors(features[m], present)
            if len(raw) != n or raw.shape[1] != anchors.shape[1]:
                raise ValueError(f"{m} query dimensions differ from fitted geometry")
            centered = raw - center if center is not None else raw
            transformed = centered @ w if w is not None else centered
            norms = np.linalg.norm(transformed, axis=1)
            live = present & (np.linalg.norm(centered, axis=1) > EPS) & (norms > EPS)
            if not np.isfinite(transformed).all():
                raise ValueError("Nonfinite transformed query")
            query = np.zeros_like(transformed)
            query[live] = transformed[live] / norms[live, None]
            mask = live[:, None] & valid[None, :]
            total += (query @ anchors.T) * mask
            count += mask
        scores = np.where(count > 0, total / np.maximum(count, 1), -np.inf)
        scores[~(count > 0).any(axis=1)] = 0.0
        return scores


def probabilities(scores, alpha: float) -> np.ndarray:
    """Softmax on finite support; alpha=0 is uniform on that support only."""
    s = np.asarray(scores, np.float64)
    one = s.ndim == 1
    if one:
        s = s[None, :]
    if (s.ndim != 2 or not s.shape[1] or np.ndim(alpha) != 0 or not np.isfinite(alpha) or alpha < 0
            or np.isnan(s).any() or np.isposinf(s).any()):
        raise ValueError("Invalid scores or nonnegative absolute scale")
    valid = np.isfinite(s)
    if np.any(~valid.any(axis=1)):
        raise ValueError("Every score row needs at least one supported expert")
    centered = np.where(valid, s - s.max(axis=1, keepdims=True), 0.0)
    e = np.where(valid, np.exp(alpha * centered), 0.0)
    q = e / e.sum(axis=1, keepdims=True)
    return q[0] if one else q


class Objective:
    """FP64 task-equal soft cross-entropy and its analytic first two derivatives."""

    def __init__(self, scores, targets, *, soft: bool = True):
        s = np.asarray(scores, np.float64)
        t = integer_vector(targets, "calibration targets")
        if s.ndim != 2 or t.shape != (len(s),) or not len(s) or np.any(t < 0) or np.any(t >= s.shape[1]):
            raise ValueError("Invalid calibration table")
        probabilities(s, 0.0)
        support = np.isfinite(s)
        if not support[np.arange(len(s)), t].all():
            raise ValueError("True expert not in observed modality support")
        labels, counts = np.unique(t, return_counts=True)
        if not np.array_equal(labels, np.arange(s.shape[1])):
            raise ValueError("Calibration must represent all active experts")
        self.s = np.where(support, s - s.max(axis=1, keepdims=True), 0.0)
        self.support = support
        self.weights = 1.0 / (len(labels) * counts[t])
        k = support.sum(axis=1)
        off_mass = np.where(k > 1, 1.0 / (counts[t] + 2) if soft else 0.0, 0.0)
        true_score = self.s[np.arange(len(t)), t]
        other_mean = (self.s.sum(axis=1) - true_score) / np.maximum(k - 1, 1)
        self.b = (1 - off_mass) * true_score + off_mass * other_mean
        self.identifiable = bool(np.any(np.ptp(self.s, axis=1) > 0))

    def evaluate(self, alpha: float) -> tuple[float, float, float]:
        if np.ndim(alpha) != 0 or not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite nonnegative scalar")
        e = np.where(self.support, np.exp(alpha * self.s), 0.0)
        z = e.sum(axis=1)
        q = e / z[:, None]
        mu = (q * self.s).sum(axis=1)
        loss = self.weights @ (np.log(z) - alpha * self.b)
        gradient = self.weights @ (mu - self.b)
        hessian = self.weights @ (q * (self.s - mu[:, None]) ** 2).sum(axis=1)
        return float(loss), float(gradient), float(hessian)


def solve(scores, targets, *, soft: bool = True, max_iterations: int = 100) -> dict:
    """Projected Newton from zero with Armijo backtracking; no fixed-alpha fallback."""
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)) or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer")
    started = time.perf_counter()
    obj = Objective(scores, targets, soft=soft)
    alpha, trace = 0.0, []
    for iteration in range(max_iterations):
        loss, g, h = obj.evaluate(alpha)
        trace.append(dict(alpha=alpha, loss=loss, gradient=g, hessian=h))
        if (alpha == 0 and g >= 0) or abs(g) <= 1e-11:
            return dict(selected_alpha=alpha, objective=loss, gradient=g, hessian=h,
                        iterations=iteration, identifiable=obj.identifiable, converged=True,
                        seconds=time.perf_counter() - started, trace=trace)
        if h <= 0 or not np.isfinite(h):
            raise ValueError("Newton curvature vanished before convergence")
        direction = max(0.0, alpha - g / h) - alpha
        step = 1.0
        for _ in range(60):
            candidate = alpha + step * direction
            candidate_loss = obj.evaluate(candidate)[0]
            if np.isfinite(candidate_loss) and candidate_loss <= loss + 1e-4 * step * g * direction + 1e-14:
                alpha = candidate
                break
            step *= 0.5
        else:
            raise ValueError("Newton backtracking failed")
    raise ValueError("Newton failed to converge; no fixed-alpha fallback")


class Router:
    """Portable fitted routing state, independent of any expert-training framework.

    ``Router.fit(cache)`` consumes prepared FP16 buffers. ``route(features)``
    normalizes and quantizes new frozen features identically. For already
    quantized cache rows, pass ``quantized=True`` to avoid a second quantization.
    """

    def __init__(self, *, tasks: int, dimensions: Mapping[str, int], geometry: Mapping,
                 alpha: float, white: bool, diagnostics: Mapping):
        if isinstance(tasks, bool) or not isinstance(tasks, (int, np.integer)) or tasks < 1:
            raise ValueError("tasks must be a positive integer")
        if not np.isfinite(alpha) or alpha < 0 or (tasks == 1 and alpha != 0):
            raise ValueError("Invalid fitted alpha")
        if any(m not in dimensions or isinstance(dimensions[m], bool)
               or not isinstance(dimensions[m], (int, np.integer)) or dimensions[m] < 1 for m in MODALITIES):
            raise ValueError("Invalid feature dimensions")
        self.tasks, self.dimensions = int(tasks), dict(dimensions)
        self.geometry, self.alpha = dict(geometry), float(alpha)
        self.white, self.diagnostics = bool(white), dict(diagnostics)
        self._scorer = Scorer(self.geometry, white=self.white) if tasks > 1 else None
        if self._scorer is not None:
            if self._scorer.tasks != tasks or any(self.geometry[m + "_means"].shape[1] != dimensions[m] for m in MODALITIES):
                raise ValueError("Geometry does not match fitted task count or feature dimensions")

    @classmethod
    def fit(cls, buffer: Mapping, *, white: bool = True) -> "Router":
        cache, tasks = validate_cache(buffer)
        dimensions = {m: cache[m].shape[1] for m in MODALITIES}
        if tasks == 1:
            return cls(tasks=1, dimensions=dimensions, geometry={}, alpha=0.0, white=white,
                       diagnostics={"stage_one": True, "calibration": {"selected_alpha": 0.0,
                                    "identifiable": False, "converged": True,
                                    "reason": "Only one expert; routing probability is exactly one"}})
        geometry, stats = fit_geometry(cache, tasks)
        scorer = Scorer(geometry, white=white)
        cal = cache["partition"] == 1
        scores = scorer({k: v[cal] for k, v in cache.items()})
        solved = solve(scores, cache["task"][cal])
        return cls(tasks=tasks, dimensions=dimensions, geometry=geometry, alpha=solved["selected_alpha"],
                   white=white, diagnostics={"stage_one": False, "geometry": stats, "calibration": solved})

    def scores(self, features: Mapping, *, quantized: bool = False) -> np.ndarray:
        arrays = feature_arrays(features, quantized=quantized)
        if any(arrays[m].shape[1] != self.dimensions[m] for m in MODALITIES):
            raise ValueError("Query feature dimensions differ from fitted router")
        if self.tasks == 1:
            return np.zeros((len(arrays["image"]), 1), np.float64)
        return self._scorer(arrays)

    def route(self, features: Mapping, *, quantized: bool = False) -> np.ndarray:
        return probabilities(self.scores(features, quantized=quantized), self.alpha)

    def save(self, path: str | Path) -> None:
        metadata = dict(state_version=STATE_VERSION, protocol=PROTOCOL, tasks=self.tasks,
                        dimensions=self.dimensions, alpha=self.alpha, white=self.white, diagnostics=self.diagnostics)
        save_npz(path, {**self.geometry, "metadata": np.array(json.dumps(metadata, allow_nan=False))})

    @classmethod
    def load(cls, path: str | Path) -> "Router":
        arrays = load_npz(path)
        if "metadata" not in arrays:
            raise ValueError("Router state is missing metadata")
        try:
            metadata = json.loads(str(arrays.pop("metadata").item()))
            if metadata.pop("state_version") != STATE_VERSION or metadata.pop("protocol") != PROTOCOL:
                raise ValueError("Unsupported router state format")
            return cls(geometry=arrays, **metadata)
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid router state metadata") from exc
