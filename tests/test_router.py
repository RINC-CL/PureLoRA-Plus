"""Portable scientific checks; an optional original-source parity audit uses
PURELORA_REFERENCE=/path/to/feature_newton.py without importing the host stack.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from purelora_plus import Objective, Router, Scorer, load_cache, prepare_cache, probabilities, quantize, save_npz, select_epochs, solve
from purelora_plus.cache import identifier, validate_cache


def raw_features(tasks=3, per_task=120, dim=7, seed=42):
    rng = np.random.default_rng(seed)
    target = np.repeat(np.arange(tasks), per_task)
    raw = dict(task=target, unit_id=np.array([f"unit-{i}" for i in range(len(target))]),
               group_id=np.array([f"group-{i // 2}" for i in range(len(target))]))
    for m in ("image", "text"):
        anchors = rng.normal(size=(tasks, dim))
        raw[m] = anchors[target] + rng.normal(scale=0.8, size=(len(target), dim))
        raw[m + "_present"] = np.ones(len(target), bool)
    return raw


def feature_subset(features, index):
    return {k: v[index] for k, v in features.items() if k in ("image", "text", "image_present", "text_present")}


@pytest.fixture
def cache():
    return prepare_cache(raw_features(), per_partition=32)


def test_group_split_sampling_and_task_budget(cache):
    assert not np.intersect1d(cache["group_hash"][cache["partition"] == 0], cache["group_hash"][cache["partition"] == 1]).size
    for task in range(3):
        for partition in (0, 1):
            assert ((cache["task"] == task) & (cache["partition"] == partition)).sum() == 32
    assert cache["image"].dtype == np.float16
    assert cache["unit_hash"].dtype == np.dtype("V16")


def test_sampling_is_stable_under_input_permutation():
    raw = raw_features()
    shuffled = {k: v[::-1] for k, v in raw.items()}
    first, second = prepare_cache(raw, per_partition=12), prepare_cache(shuffled, per_partition=12)
    for k in first:
        np.testing.assert_array_equal(first[k], second[k])


def test_group_split_across_tasks_is_global():
    raw = raw_features()
    raw["group_id"] = np.array([f"shared-{i % 60}" for i in range(len(raw["task"]))])
    cache = prepare_cache(raw, per_partition=15)
    assert not np.intersect1d(cache["group_hash"][cache["partition"] == 0], cache["group_hash"][cache["partition"] == 1]).size


def test_prepare_drops_answers_and_paths():
    raw = raw_features()
    raw["answers"] = np.array(["private answer"] * len(raw["task"]))
    raw["paths"] = np.array(["private path"] * len(raw["task"]))
    assert set(prepare_cache(raw)) == {"image", "text", "image_present", "text_present", "task", "partition", "unit_hash", "group_hash"}


@pytest.mark.parametrize("change,match", [
    ("group_leak", "leakage"), ("duplicate_unit", "Duplicate"), ("label_gap", "contiguous"),
    ("float_labels", "integer"), ("missing_partition", "nonempty"),
    ("both_missing", "observed modality"), ("non_fp16", "FP16"), ("invalid_partition", "partition"),
])
def test_cache_validation(cache, change, match):
    b = {k: v.copy() for k, v in cache.items()}
    if change == "group_leak":
        b["group_hash"][np.flatnonzero(b["partition"] == 1)[0]] = b["group_hash"][b["partition"] == 0][0]
    elif change == "duplicate_unit":
        b["unit_hash"][1] = b["unit_hash"][0]
    elif change == "label_gap":
        b["task"][b["task"] == 1] = 3
    elif change == "float_labels":
        b["task"] = b["task"].astype(float)
    elif change == "missing_partition":
        b["partition"][b["task"] == 1] = 0
    elif change == "both_missing":
        b["image_present"][0] = b["text_present"][0] = False
    elif change == "non_fp16":
        b["image"] = b["image"].astype(np.float32)
    else:
        b["partition"][0] = 2
    with pytest.raises(ValueError, match=match):
        Router.fit(b)


def test_no_fill_across_partitions():
    raw = raw_features(tasks=1)
    raw["group_id"][:] = "one-source"
    with pytest.raises(ValueError, match="independent nonempty"):
        prepare_cache(raw)


def test_quantize_and_missing_feature_slots():
    values = np.array([[3.0, 4.0], [np.nan, np.inf]])
    q = quantize(values, [1, 0])
    np.testing.assert_array_equal(q[1], [0, 0])
    np.testing.assert_allclose(q[0].astype(float), [0.6, 0.8], atol=3e-4)
    for bad in (np.zeros((1, 2)), np.array([[np.nan, 1]])):
        with pytest.raises(ValueError, match="finite and nonzero"):
            quantize(bad, [1])
    with pytest.raises(ValueError, match="0/1"):
        quantize([[1, 1]], [2])


@pytest.mark.parametrize("alpha", [0.01, 0.5, 1.0, 17.0, 300.0])
def test_positive_alpha_preserves_rank(alpha):
    scores = np.array([[0.12, 0.91, -0.3, -np.inf], [0.83, -0.5, 0.11, -np.inf]])
    q = probabilities(scores, alpha)
    np.testing.assert_array_equal(np.argsort(q, axis=1), np.argsort(scores, axis=1))
    np.testing.assert_allclose(q.sum(axis=1), 1)
    assert np.all(q[:, -1] == 0)


def test_zero_alpha_is_uniform_only_on_observed_support():
    q = probabilities([[0.5, -np.inf, 0.3]], 0)
    np.testing.assert_array_equal(q, [[0.5, 0, 0.5]])


@pytest.mark.parametrize("scores,alpha", [([np.nan, 1], 1), ([np.inf, 1], 1), ([-np.inf, -np.inf], 1), ([0, 1], -1), ([0, 1], np.nan)])
def test_probabilities_reject_invalid_values(scores, alpha):
    with pytest.raises(ValueError):
        probabilities(scores, alpha)


def test_masked_multimodal_scoring_and_no_evidence():
    geometry = {}
    for m in ("image", "text"):
        geometry.update({m + "_means": np.array([[1, 0], [0, 1]], np.float32),
                         m + "_center": np.zeros(2, np.float32),
                         m + "_whitener": np.eye(2, dtype=np.float32),
                         m + "_counts": np.array([1, 0] if m == "image" else [0, 1])})
    scorer = Scorer(geometry)
    features = dict(image=np.array([[1, 0], [1, 0], [0, 0]]), text=np.array([[0, 1], [0, 0], [0, 0]]),
                    image_present=np.array([True, True, False]), text_present=np.array([True, False, False]))
    scores = scorer(features)
    np.testing.assert_array_equal(scores, [[1, 1], [1, -np.inf], [0, 0]])
    np.testing.assert_array_equal(probabilities(scores, 12), [[0.5, 0.5], [1, 0], [0.5, 0.5]])


def test_zero_centered_prototype_and_query_are_omitted():
    geometry = {}
    for m in ("image", "text"):
        geometry.update({m + "_means": np.array([[1, 0], [0, 1]], np.float32),
                         m + "_center": np.array([1, 0], np.float32),
                         m + "_whitener": np.eye(2, dtype=np.float32), m + "_counts": np.array([2, 2])})
    features = dict(image=np.array([[1, 0], [0, 1]]), text=np.zeros((2, 2)),
                    image_present=np.ones(2, bool), text_present=np.zeros(2, bool))
    scores = Scorer(geometry)(features)
    np.testing.assert_array_equal(scores[0], [0, 0])
    assert np.isneginf(scores[1, 0])
    assert scores[1, 1] == pytest.approx(1)


def test_solver_matches_numerical_stationarity_and_minimum():
    scores = np.array([[0.9, 0.2, -0.1], [0.7, 0.4, -0.2], [0.1, 0.8, 0.3],
                       [0.3, 0.7, 0.1], [0.1, 0.2, 0.9], [0.5, 0.1, 0.8]])
    target = np.repeat(np.arange(3), 2)
    result, obj = solve(scores, target), Objective(scores, target)
    alpha = result["selected_alpha"]
    assert alpha > 0 and result["trace"][0]["alpha"] == 0
    assert abs(obj.evaluate(alpha)[1]) < 1e-10
    epsilon = 1e-4
    loss, gradient, hessian = obj.evaluate(alpha)
    low, high = obj.evaluate(alpha - epsilon), obj.evaluate(alpha + epsilon)
    assert gradient == pytest.approx((high[0] - low[0]) / (2 * epsilon), abs=1e-9)
    assert hessian == pytest.approx((high[1] - low[1]) / (2 * epsilon), rel=1e-7)
    assert all(obj.evaluate(a)[0] >= loss - 1e-12 for a in np.linspace(0, 2 * alpha, 200))
    # Independent bisection of the numerical loss derivative.
    left, right = 0.0, 2 * alpha
    for _ in range(50):
        middle = (left + right) / 2
        g = (obj.evaluate(middle + epsilon)[0] - obj.evaluate(max(0, middle - epsilon))[0]) / (2 * epsilon)
        if g > 0:
            right = middle
        else:
            left = middle
    assert alpha == pytest.approx((left + right) / 2, abs=2e-7)


def test_solver_boundary_and_unidentifiable_objective():
    result = solve([[0, 1], [1, 0]], np.array([0, 1]))
    assert result["selected_alpha"] == 0 and result["gradient"] >= 0
    flat = solve(np.zeros((4, 2)), np.array([0, 0, 1, 1]))
    assert flat["selected_alpha"] == 0 and not flat["identifiable"]


def test_objective_is_task_equal_and_row_shift_invariant():
    scores = np.array([[0.9, 0.1], [0.8, 0.3], [0.2, 0.7], [0.3, 0.8], [0.4, 0.6]])
    targets = np.array([0, 0, 1, 1, 1])
    obj = Objective(scores, targets)
    np.testing.assert_allclose([obj.weights[targets == t].sum() for t in (0, 1)], [0.5, 0.5])
    shifted = Objective(scores + np.arange(5)[:, None] * 9, targets)
    np.testing.assert_allclose(obj.evaluate(1.5), shifted.evaluate(1.5), atol=2e-15)


def test_calibration_requires_full_label_support():
    with pytest.raises(ValueError, match="all active"):
        solve([[0, 1], [0, 1]], np.array([0, 0]))
    with pytest.raises(ValueError, match="True expert"):
        solve([[0, -np.inf], [-np.inf, 0]], np.array([1, 0]))
    with pytest.raises(ValueError, match="integer"):
        solve([[0, 1], [0, 1]], [0.1, 1.0])


def test_state_roundtrip_and_once_quantized_query_parity(cache, tmp_path):
    router = Router.fit(cache)
    path = tmp_path / "state.npz"
    router.save(path)
    loaded = Router.load(path)
    raw = raw_features(seed=81)
    np.testing.assert_array_equal(router.route(raw), loaded.route(raw))
    q = {m: quantize(raw[m], raw[m + "_present"]) for m in ("image", "text")}
    q.update({m + "_present": raw[m + "_present"] for m in ("image", "text")})
    np.testing.assert_array_equal(router.route(raw), router.route(q, quantized=True))
    assert loaded.alpha == router.alpha
    for key in router.geometry:
        np.testing.assert_array_equal(router.geometry[key], loaded.geometry[key])


def test_stage_one_exact_unit_probability_without_geometry_fit(tmp_path):
    cache = prepare_cache(raw_features(tasks=1), per_partition=2)
    for m in ("image", "text"):
        cache[m][:] = np.eye(1, cache[m].shape[1], dtype=np.float16)
    router = Router.fit(cache)
    assert router.alpha == 0 and router.geometry == {} and router.diagnostics["stage_one"]
    query = feature_subset(cache, slice(0, 3))
    query["image_present"][:] = query["text_present"][:] = False
    np.testing.assert_array_equal(router.route(query, quantized=True), np.ones((3, 1)))
    router.save(tmp_path / "stage1.npz")
    np.testing.assert_array_equal(Router.load(tmp_path / "stage1.npz").route(query, quantized=True), np.ones((3, 1)))


def test_entire_absent_modality_is_supported(cache):
    cache["image_present"][:] = False
    cache["image"][:] = 0
    router = Router.fit(cache)
    assert not router.geometry["image_counts"].any()
    assert not router.diagnostics["geometry"]["image"]["available"]
    np.testing.assert_allclose(router.route(cache, quantized=True).sum(1), 1)


def test_present_degenerate_geometry_is_not_silently_regularized(cache):
    cache["image"][:] = np.eye(1, cache["image"].shape[1], dtype=np.float16)
    with pytest.raises(ValueError, match="Degenerate"):
        Router.fit(cache)


def test_multiple_cache_files_and_global_audit(cache, tmp_path):
    paths = []
    for task in range(3):
        path = tmp_path / f"task{task}.npz"
        save_npz(path, {k: v[cache["task"] == task] for k, v in cache.items()})
        paths.append(path)
    merged = load_cache(paths)
    for k in cache:
        np.testing.assert_array_equal(cache[k], merged[k])


def test_state_rejects_unsupported_format(cache, tmp_path):
    router = Router.fit(cache)
    path = tmp_path / "bad.npz"
    save_npz(path, {"metadata": np.array(json.dumps({"state_version": 99, "protocol": "unknown"}))})
    with pytest.raises(ValueError, match="Unsupported"):
        Router.load(path)


def test_cli_end_to_end(tmp_path):
    raw_path, cache_path, state_path, routes_path = [tmp_path / x for x in ("raw.npz", "cache.npz", "state.npz", "routes.npz")]
    save_npz(raw_path, raw_features())
    calls = [
        ["prepare", "--features", str(raw_path), "--output", str(cache_path), "--per-partition", "20"],
        ["fit", "--cache", str(cache_path), "--output", str(state_path)],
        ["route", "--state", str(state_path), "--features", str(raw_path), "--output", str(routes_path)],
    ]
    for args in calls:
        result = subprocess.run([sys.executable, "-B", "-m", "purelora_plus", *args], capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["output"] == args[args.index("--output") + 1]
    with np.load(routes_path, allow_pickle=False) as routes:
        np.testing.assert_allclose(routes["probabilities"].sum(1), 1)
        assert routes["probabilities"].shape == (360, 3)


def test_ecs_validation_selection_and_deterministic_ties():
    records = [dict(task=t, epoch=e, validation_score=s, split="validation")
               for t in ("first", "second") for e, s in ((1, 0.8), (2, 0.7), (3, 0.8), (4, 0.8))]
    assert [r["epoch"] for r in select_epochs(records)] == [1, 1]
    assert [r["epoch"] for r in select_epochs(records[::-1], tie_policy="prefer-epoch")] == [3, 3]
    assert [r["epoch"] for r in select_epochs(records, tie_policy="prefer-epoch", preferred_epoch=4)] == [4, 4]
    records[-1]["validation_score"] += 1e-12
    assert select_epochs(records, tie_policy="prefer-epoch")[-1]["epoch"] == 4


@pytest.mark.parametrize("record,match", [
    (dict(task=0, epoch=1, validation_score=0.5, split="test"), "validation"),
    (dict(task=0, epoch=1, validation_score=0.5, split="validation", test_score=1), "test scores"),
    (dict(task=0, epoch=1, validation_score=np.nan, split="validation"), "finite"),
])
def test_ecs_rejects_test_evidence_and_invalid_scores(record, match):
    with pytest.raises(ValueError, match=match):
        select_epochs([record])


def test_optional_original_scientific_parity(cache):
    reference = os.environ.get("PURELORA_REFERENCE")
    if not reference:
        pytest.skip("Set PURELORA_REFERENCE to the original feature_newton.py for source parity audit")
    spec = importlib.util.spec_from_file_location("original_feature_newton", Path(reference))
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    raw = raw_features()
    for m in ("image", "text"):
        np.testing.assert_array_equal(quantize(raw[m], raw[m + "_present"]), original.quantize(raw[m], raw[m + "_present"]))
    for task in range(3):
        ix = np.flatnonzero(raw["task"] == task)
        rows = [dict(unit_id=raw["unit_id"][i], group_id=raw["group_id"][i]) for i in ix]
        selected, _ = original.select_units(rows, per_partition=32)
        np.testing.assert_array_equal(cache["unit_hash"][cache["task"] == task],
                                      np.array([identifier(r["unit_id"]) for r, _ in selected], "V16"))
    geometry, _ = original.fit_geometry(cache, 3)
    router = Router.fit(cache)
    for k in geometry:
        np.testing.assert_array_equal(router.geometry[k], geometry[k])
    cal = cache["partition"] == 1
    original_scores = original.score_features(feature_subset(cache, cal), geometry, white=True)
    np.testing.assert_allclose(router.scores(feature_subset(cache, cal), quantized=True), original_scores, atol=2e-15)
    result = original.solve(original_scores, cache["task"][cal])
    assert router.alpha == pytest.approx(result["selected_alpha"], rel=2e-13)
    np.testing.assert_allclose(router.route(feature_subset(cache, cal), quantized=True),
                               original.probabilities(original_scores, result["selected_alpha"]), atol=2e-14)
