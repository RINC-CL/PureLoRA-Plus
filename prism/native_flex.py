#!/usr/bin/env python3
"""Evaluate TextFingerprintBench predictions without external judges.

The evaluator accepts the TriGap/LLaVA-style TFP annotation files:
``instructions/<Dataset>/test.json`` and prediction jsonl files whose rows
contain ``question_id`` (or ``id``) and ``text``.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import string
from pathlib import Path
from typing import Any


DATASET_METRIC = {
    "AI2D": "choice",
    "AI2D_v2": "choice",
    "AOKVQA": "multi_vqa",
    "ArtVQA": "exact",
    "FashionVQA": "exact",
    "FoodVQA": "anls",
    "MathVista": "relaxed",
    "MathVista_v2": "relaxed",
    "OKVQA": "multi_vqa",
    "PathVQA": "exact",
    "PlantVillageVQA": "exact",
    "RSVQA": "exact",
    "SLAKE": "exact",
    "VQARAD": "exact",
    "ACL_OCR": "exact",
    "ACL_OCR_v2": "ocr_exact",
    "ACL_Math": "relaxed",
    "ACL_VP": "exact",
    "DocVQA_v2": "anls",
    "DCL_RS": "exact",
    "DCL_Med": "exact",
    "DCL_Sci": "exact",
    "DCL_Fin": "finvis",
    "DCL_AD": "anls",
    "VQAMed2019": "exact",
    "MapQA": "mapqa",
    "StockQA": "finvis",
    "TQA": "choice",
    # FLEX-MathInterference: all scores are local and deterministic.  The
    # relaxed metric handles numeric answers and falls back to normalized
    # exact matching for textual/choice answers.
    "Geometry3K": "relaxed",
    "GeoQA": "relaxed",
    "TabMWP": "relaxed",
    "ChartQA": "relaxed",
    "CLEVR": "exact",
    "AI2D_v2": "choice",
    "MAVIS": "relaxed",
    "MathVista": "relaxed",
    "MathV_A_OKVQA": "relaxed",
    "MathV_AI2D": "relaxed",
    "MathV_CLEVR_Math": "relaxed",
    "MathV_ChartQA": "relaxed",
    "MathV_DVQA": "relaxed",
    "MathV_DocVQA": "relaxed",
    "MathV_FigureQA": "relaxed",
    "MathV_GEOS": "relaxed",
    "MathV_GeoQA": "relaxed",
    "MathV_Geometry3K": "relaxed",
    "MathV_IconQA": "relaxed",
    "MathV_MapQA": "relaxed",
    "MathV_PMC_VQA": "relaxed",
    "MathV_PlotQA": "relaxed",
    "MathV_ScienceQA": "relaxed",
    "MathV_Super_CLEVR": "relaxed",
    "MathV_TQA": "relaxed",
    "MathV_TabMWP": "relaxed",
    "MathV_TextVQA": "relaxed",
    "MathV_UniGeo": "relaxed",
    "MathV_VQA_AS": "relaxed",
    "MathV_VQA_RAD": "relaxed",
    "MathV_VQA2_0": "relaxed",
    "MathV_VizWiz": "relaxed",
}


ARTICLES = {"a", "an", "the"}
PUNCT = set(string.punctuation)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_answer(text: Any) -> str:
    value = str(text).lower().strip()
    value = value.replace("\n", " ")
    value = "".join(" " if ch in PUNCT else ch for ch in value)
    words = [w for w in value.split() if w not in ARTICLES]
    return " ".join(words)


def normalize_ocr_answer(text: Any) -> str:
    value = str(text).lower().strip()
    value = value.replace("\n", " ")
    wrappers = [
        r"^the\s+(?:word|text)\s+[\"']?(.+?)[\"']?\s+is\s+(?:written|shown|visible).*",
        r"^the\s+(?:image|sign|text)\s+(?:says|reads)\s+[\"']?(.+?)[\"']?[.。]?$",
        r"^(?:it|this)\s+(?:says|reads)\s+[\"']?(.+?)[\"']?[.。]?$",
        r"^[\"'](.+?)[\"']$",
    ]
    for pattern in wrappers:
        match = re.search(pattern, value)
        if match:
            value = match.group(1).strip()
            break
    value = value.strip().strip("\"'`“”‘’")
    value = "".join(" " if ch in PUNCT else ch for ch in value)
    return " ".join(value.split())


def parse_gt_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    if not isinstance(value, str):
        return [str(value)]
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(v) for v in parsed if str(v).strip()]
        except Exception:
            pass
    return [text]


def extract_choice(text: Any) -> str:
    raw = str(text).strip()
    match = re.search(r"\b([A-E])\b", raw.upper())
    if match:
        return match.group(1)
    return raw[:1].upper()


def finvis_normalize(text: Any) -> str:
    return str(text).lower().replace(" ", "").replace(".", "").strip()


def split_mapqa_places(text: Any) -> list[str]:
    value = str(text).strip().strip(".")
    if not value:
        return []
    parts = re.split(r",\s*|\band\b|\bor\b", value, flags=re.IGNORECASE)
    cleaned = [normalize_answer(part) for part in parts if normalize_answer(part)]
    return cleaned


def mapqa_list_score(pred: str, gt: str) -> float:
    gt_items = split_mapqa_places(gt)
    if len(gt_items) <= 1:
        return float(normalize_answer(pred) == normalize_answer(gt))
    pred_items = split_mapqa_places(pred)
    if not pred_items:
        return 0.0
    gt_set = set(gt_items)
    pred_set = set(pred_items)
    return len(gt_set & pred_set) / max(len(gt_set), 1)


def mapqa_score(pred: str, gt: str) -> float:
    if "," in str(gt) or len(split_mapqa_places(gt)) > 1:
        return mapqa_list_score(pred, gt)
    return float(normalize_answer(pred) == normalize_answer(gt))


def extract_number(text: Any) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", str(text).replace(",", ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def relaxed_match(pred: str, gt: str) -> bool:
    pred_n = extract_number(pred)
    gt_n = extract_number(gt)
    if pred_n is not None and gt_n is not None:
        if gt_n == 0:
            return abs(pred_n) < 1e-6
        return abs(pred_n - gt_n) / abs(gt_n) <= 0.05
    return normalize_answer(pred) == normalize_answer(gt)


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls_score(pred: str, gt: str) -> float:
    pred_n = normalize_answer(pred)
    gt_n = normalize_answer(gt)
    if not pred_n and not gt_n:
        return 1.0
    if not pred_n or not gt_n:
        return 0.0
    dist = levenshtein(pred_n, gt_n)
    score = 1.0 - dist / max(len(pred_n), len(gt_n))
    return score if score >= 0.5 else 0.0


def vqa_soft_score(pred: str, answers: list[str]) -> float:
    pred_n = normalize_answer(pred)
    matches = sum(normalize_answer(a) == pred_n for a in answers)
    return min(1.0, matches / 3.0)


def annotation_map(annotation_file: Path) -> dict[str, dict[str, Any]]:
    items = load_json(annotation_file)
    out = {}
    for idx, item in enumerate(items):
        qid = str(item.get("question_id") or item.get("id") or idx)
        conversations = item.get("conversations") or []
        gt = ""
        if len(conversations) >= 2:
            gt = conversations[1].get("value", "")
        elif "answer" in item:
            gt = item["answer"]
        accepted = item.get("accepted_answers")
        out[qid] = {"answer": gt, "accepted_answers": accepted, "item": item}
    return out


def score_one(metric: str, pred: str, gt: Any) -> float:
    if metric == "choice":
        return float(extract_choice(pred) == extract_choice(gt))
    if metric == "finvis":
        return float(finvis_normalize(pred) == finvis_normalize(gt))
    if metric == "mapqa":
        return mapqa_score(pred, str(gt))
    if metric == "multi_vqa":
        return vqa_soft_score(pred, parse_gt_list(gt))
    if metric == "relaxed":
        return float(relaxed_match(pred, str(gt)))
    if metric == "anls":
        return anls_score(pred, str(gt))
    if metric == "ocr_exact":
        return float(normalize_ocr_answer(pred) == normalize_ocr_answer(gt))
    return float(normalize_answer(pred) == normalize_answer(gt))


def evaluate(annotation_file: Path, result_file: Path, metric: str) -> dict[str, Any]:
    anns = annotation_map(annotation_file)
    rows = load_jsonl(result_file)
    scores = []
    missing = 0
    for row in rows:
        qid = str(row.get("question_id") or row.get("id") or "")
        ann = anns.get(qid)
        if ann is None:
            missing += 1
            continue
        pred = str(row.get("text", ""))
        if ann.get("accepted_answers"):
            gts = parse_gt_list(ann["accepted_answers"])
            if metric == "multi_vqa":
                scores.append(vqa_soft_score(pred, gts))
            else:
                scores.append(max(score_one(metric, pred, gt) for gt in gts))
        else:
            scores.append(score_one(metric, pred, ann["answer"]))
    avg = 100.0 * sum(scores) / len(scores) if scores else 0.0
    return {
        "samples": len(scores),
        "missing_predictions": missing,
        "metric": metric,
        "score": avg,
    }

