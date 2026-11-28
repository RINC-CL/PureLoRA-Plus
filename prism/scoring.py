"""Complete-population native generation scoring; no external judge."""
from __future__ import annotations

import json
import math
from pathlib import Path


def _identifier(row, index):
    return str(row.get("question_id", row.get("id", index)))


def score(annotation_file: str | Path, prediction_file: str | Path, metric: str, output: str | Path) -> dict:
    annotations = json.loads(Path(annotation_file).read_text())
    predictions = [json.loads(line) for line in Path(prediction_file).read_text().splitlines() if line.strip()]
    rows = annotations["images"] if metric == "caption" else annotations
    if not isinstance(rows, list) or not rows:
        raise ValueError("Scoring requires nonempty annotation rows")
    expected = [_identifier(row, i) for i,row in enumerate(rows)]
    actual = [_identifier(row, i) for i,row in enumerate(predictions)]
    if len(set(expected)) != len(expected) or len(set(actual)) != len(actual) or set(expected) != set(actual):
        raise ValueError("Predictions must cover every annotation exactly once, with matching question ids")
    if any(not isinstance(row.get("text"), str) for row in predictions):
        raise ValueError("Every prediction needs a text string")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if metric != "caption":
        # Several retained native scorers use truth-value checks for IDs;
        # normalize integer zero and all other IDs in local copies first.
        rows = [dict(row, question_id=qid) for row,qid in zip(rows, expected)]
        predictions = [dict(row, question_id=qid) for row,qid in zip(predictions, actual)]
        annotation_file = output / "scoring_annotations.json"
        prediction_file = output / "scoring_predictions.jsonl"
        Path(annotation_file).write_text(json.dumps(rows) + "\n")
        Path(prediction_file).write_text("".join(json.dumps(row) + "\n" for row in predictions))
    if metric == "exact":
        by_id = dict(zip(actual, predictions))
        correct = 0
        for qid,row in zip(expected, rows):
            answers = row.get("accepted_answers", row.get("answer"))
            if answers is None:
                raise ValueError("Exact-match annotations need answer or accepted_answers")
            answers = answers if isinstance(answers, list) else [answers]
            correct += any(by_id[qid]["text"].upper() == str(answer).upper() for answer in answers)
        value = 100.0 * correct / len(rows)
    else:
        from .bridge import activate_runtime
        activate_runtime()
        if metric.startswith("tfp:"):
            from .native_flex import evaluate
            native = evaluate(Path(annotation_file), Path(prediction_file), metric.split(":", 1)[1])
            if native["samples"] != len(rows) or native["missing_predictions"]:
                raise ValueError("Native metric did not score the complete annotation population")
            value = native["score"]
        elif metric == "anls":
            from backbone.shared.eval.eval_ucit import evaluate_anls
            value = evaluate_anls(str(annotation_file), str(prediction_file), str(output))["anls"]
        elif metric in {"imagenet", "textvqa"}:
            from backbone.shared.eval.eval_unified import evaluate_imagenet, evaluate_textvqa
            evaluator = evaluate_imagenet if metric == "imagenet" else evaluate_textvqa
            value = evaluator(str(annotation_file), str(prediction_file), str(output))["accuracy"]
        elif metric in {"ocrvqa", "gqa"}:
            from backbone.shared.eval.eval_unified import evaluate_ocrvqa, evaluate_gqa_coin
            evaluator = evaluate_ocrvqa if metric == "ocrvqa" else evaluate_gqa_coin
            value = evaluator(str(annotation_file), str(prediction_file), str(output))["accuracy"]
        elif metric == "scienceqa":
            from .native_flex import extract_choice
            by_id = dict(zip(actual, predictions))
            value = 100.0 * sum(extract_choice(by_id[qid]["text"]) == extract_choice(row["answer"])
                                for qid,row in zip(expected, rows)) / len(rows)
        elif metric == "caption":
            from pycocotools.coco import COCO
            from pycocoevalcap.eval import COCOEvalCap
            from backbone.shared.eval.eval_caption import _evaluate_without_spice, _coco_annotation_path
            result = [{"image_id": int(qid), "caption": row["text"]} for qid,row in zip(actual, predictions)]
            coco = COCO(_coco_annotation_path(str(annotation_file), str(output)))
            evaluation = COCOEvalCap(coco, coco.loadRes(result))
            _evaluate_without_spice(evaluation)
            names = ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr")
            value = sum(evaluation.eval[name] * 100.0 for name in names) / len(names)
        else:
            raise ValueError(f"Unsupported metric: {metric}")
    if not math.isfinite(float(value)) or value < 0:
        raise ValueError("Native metric returned a nonfinite or negative score")
    result = {"metric": metric, "score": float(value), "samples": len(rows)}
    (output / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
