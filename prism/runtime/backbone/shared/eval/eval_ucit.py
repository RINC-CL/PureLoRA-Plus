# Modified for PureLoRA+ (2026): portable configuration and host integration.
from .eval_default import ensure_dir, load_json, load_jsonl, write_text_result
import os
from typing import Any, Dict, List

def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insert = prev_row[j + 1] + 1
            delete = curr_row[j] + 1
            substitute = prev_row[j] + (c1 != c2)
            curr_row.append(min(insert, delete, substitute))
        prev_row = curr_row
    return prev_row[-1]


def anls_single(pred: str, ground_truths: List[str]) -> float:
    """ANLS for one prediction against a list of acceptable answers."""
    pred = pred.strip()
    best = 0.0
    for gt in ground_truths:
        gt = str(gt).strip()
        if pred == "" and gt == "":
            score = 1.0
        elif pred == "" or gt == "":
            score = 0.0
        else:
            dist = levenshtein_distance(pred.lower(), gt.lower())
            score = 1.0 - dist / max(len(pred), len(gt))
        best = max(best, score)
    return best


def evaluate_anls(
    annotation_file: str,
    result_file: str,
    output_dir: str = None,
) -> Dict[str, Any]:
    annotations = load_json(annotation_file)
    annotations = {str(item["question_id"]): item for item in annotations}
    results = load_jsonl(result_file)

    scores: List[float] = []
    pairs: List[Dict[str, Any]] = []

    for result in results:
        qid = str(result["question_id"])
        if qid not in annotations:
            continue

        pred = str(result.get("text", ""))
        gt = annotations[qid]["answer"]
        if isinstance(gt, str):
            gt = [gt]

        s = anls_single(pred, gt)
        scores.append(s)
        pairs.append({"pred": pred, "ground_truth": gt, "anls": s})

    avg_anls = (sum(scores) / len(scores) * 100.0) if scores else 0.0
    summary = f"Samples: {len(scores)}\nANLS: {avg_anls:.2f}%\n"
    print(summary)

    if output_dir:
        ensure_dir(output_dir)
        write_text_result(output_dir, summary)
        import json
        with open(os.path.join(output_dir, "ans_gt.json"), "w", encoding="utf-8") as f:
            json.dump(pairs, f, ensure_ascii=False, indent=4)

    return {"samples": len(scores), "anls": avg_anls}


