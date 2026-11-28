# Modified for PureLoRA+ (2026): portable configuration and host integration.
import os
import argparse
import json
import re
from multiprocessing import Pool, cpu_count
from collections import Counter
from collections import defaultdict

from pycocotools.coco import COCO
from pycocoevalcap.eval import COCOEvalCap
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotation-file', type=str, default='./playground/Instructions_slim/VizWiz/val_new.json')
    parser.add_argument('--result-file', type=str, default='./results/CoIN_slim_new/VizWiz/Zero_shot/merge.jsonl')
    parser.add_argument('--output-dir', type=str)
    return parser.parse_args()

def create_coco_type(annotation_file, result_file, output_dir):
    results = [json.loads(line) for line in open(result_file)]

    pred_list = []
    total = len(results)
    right = 0
    coco_results = []
    image_id = 1
    for result in results:
        pred = result['text']

        coco_results.append({
            "image_id": int(image_id),
            "caption": pred
        })
        image_id += 1
    output_file = 'pred_coco_type.json'
    output_path = os.path.join(output_dir, output_file)
    with open(output_path, 'w') as f_out:
        json.dump(coco_results, f_out, indent=4)
    return output_path, total

def load_json(file_path):
    """Load a JSON file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def merge_captions(pred_file, val_file, output_file):

    pred_data = load_json(pred_file)
    val_data = load_json(val_file)


    val_dict = defaultdict(list)
    for item in val_data['annotations']:
        val_dict[item['image_id']].append(item['caption'])


    merged_data = []
    for pred_item in pred_data:
        image_id = pred_item['image_id']
        pred_caption = pred_item['caption']


        gt_captions = val_dict.get(image_id, [])


        merged_data.append({
            "pred": pred_caption,
            "ground_truth": gt_captions
        })


    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, indent=4, ensure_ascii=False)

def _coco_annotation_path(annotation_file: str, output_dir: str | None = None) -> str:
    """Return a race-free COCO GT file with the required ``category_id``.

    UCIT caption annotations omit ``category_id``.  Earlier code wrote one
    shared hidden file next to the source annotation, so concurrent method
    evaluations could collide on the shared filesystem with ``EBUSY``.  Each
    formal result already has an isolated output directory; keep the derived
    annotation there as well.
    """
    with open(annotation_file, encoding="utf-8") as f:
        data = json.load(f)
    anns = data.get("annotations") or []
    if not anns or all("category_id" in ann for ann in anns):
        return annotation_file
    for ann in anns:
        ann.setdefault("category_id", 1)
    target_dir = output_dir or os.path.dirname(annotation_file)
    os.makedirs(target_dir, exist_ok=True)
    fixed_path = os.path.join(target_dir, "coco_gt_with_category_id.json")
    tmp_path = f"{fixed_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp_path, fixed_path)
    return fixed_path


def _evaluate_without_spice(coco_eval):
    """Run caption metrics used by Result.text while avoiding Java SPICE."""
    img_ids = coco_eval.params["image_id"]
    gts = {}
    res = {}
    for img_id in img_ids:
        gts[img_id] = coco_eval.coco.imgToAnns[img_id]
        res[img_id] = coco_eval.cocoRes.imgToAnns[img_id]

    print("tokenization...")
    tokenizer = PTBTokenizer()
    gts = tokenizer.tokenize(gts)
    res = tokenizer.tokenize(res)

    print("setting up scorers...")
    scorers = [
        (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE_L"),
        (Cider(), "CIDEr"),
    ]

    for scorer, method in scorers:
        print("computing %s score..." % scorer.method())
        score, scores = scorer.compute_score(gts, res)
        if isinstance(method, list):
            for sc, scs, metric in zip(score, scores, method):
                coco_eval.setEval(sc, metric)
                coco_eval.setImgToEvalImgs(scs, gts.keys(), metric)
                print("%s: %0.3f" % (metric, sc))
        else:
            coco_eval.setEval(score, method)
            coco_eval.setImgToEvalImgs(scores, gts.keys(), method)
            print("%s: %0.3f" % (method, score))
    coco_eval.setEvalImgs()


def eval_single(output_file, annotation_file, total, args):
    coco = COCO(_coco_annotation_path(annotation_file, args.output_dir))  # Ground truth JSON file
    coco_res = coco.loadRes(output_file)  # Prediction JSON file

    coco_eval = COCOEvalCap(coco, coco_res)

    _evaluate_without_spice(coco_eval)

    metrics_to_print = ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr"]
    results = []
    for metric, score in coco_eval.eval.items():
        if metric in metrics_to_print:
            score_percentage = score * 100.
            print(f"{metric}: {score_percentage:.2f}")
            results.append(score_percentage)
        

    print('Samples: {}\nAverage: {:.2f}%\n'.format(total, sum(results) / len(results)))

    if args.output_dir is not None:
        output_file = os.path.join(args.output_dir, 'Result.text')
        with open(output_file, 'w') as f:
            f.write('Samples: {}\nBleu_1: {:.2f}\nBleu_2: {:.2f}\nBleu_3: {:.2f}\nBleu_4: {:.2f}\nMETEOR: {:.2f}\nROUGE_L: {:.2f}\nCIDEr: {:.2f}\nAverage: {:.2f}\n'.format(
                total, results[0], results[1], results[2], results[3], results[4], results[5], results[6], sum(results) / len(results)))
    

