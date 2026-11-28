"""Command line interface for portable feature buffers, routing and ECS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .cache import load_cache, load_npz, prepare_cache, save_npz
from .ecs import select_epochs
from .router import PROTOCOL, Router


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PureLoRA+ frozen-feature routing and validation-only checkpoint selection")
    commands = p.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Hash-split raw frozen features and store a sampled FP16 buffer")
    prepare.add_argument("--features", required=True, help="NPZ: image/text, *_present, task, Unicode unit_id/group_id")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--per-partition", type=int, default=512, help="Maximum rows/task/partition (default: 512)")
    fit = commands.add_parser("fit", help="Fit within-task OAS WPM geometry and projected-Newton RSC")
    fit.add_argument("--cache", required=True, nargs="+", help="One combined cache or multiple task NPZ caches")
    fit.add_argument("--output", required=True, help="Portable fitted NPZ state")
    fit.add_argument("--raw-cosine", action="store_true", help="Use unwhitened cosine for a controlled geometry ablation")
    route = commands.add_parser("route", help="Route frozen query feature rows without task labels")
    route.add_argument("--state", required=True)
    route.add_argument("--features", required=True, help="NPZ: image/text and *_present masks; labels are unused")
    route.add_argument("--output", required=True, help="NPZ containing scores and normalized probabilities")
    route.add_argument("--quantized", action="store_true", help="Input already contains once-quantized FP16 buffer features")
    ecs = commands.add_parser("select-epochs", help="Select per-task checkpoints using official validation scores")
    ecs.add_argument("--records", required=True, help="JSON list of validation-only candidate records")
    ecs.add_argument("--output", required=True)
    ecs.add_argument("--tie-policy", choices=("earliest", "prefer-epoch"), default="earliest")
    ecs.add_argument("--preferred-epoch", type=float, default=3.0)
    return p


def main(argv: list[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "prepare":
            cache = prepare_cache(load_npz(args.features), per_partition=args.per_partition)
            save_npz(args.output, cache)
            report = dict(rows=len(cache["task"]), tasks=len(np.unique(cache["task"])),
                          geometry_rows=int((cache["partition"] == 0).sum()),
                          calibration_rows=int((cache["partition"] == 1).sum()), output=args.output)
        elif args.command == "fit":
            router = Router.fit(load_cache(args.cache), white=not args.raw_cosine)
            router.save(args.output)
            report = dict(protocol=PROTOCOL, tasks=router.tasks, alpha=router.alpha,
                          diagnostics=router.diagnostics, output=args.output)
        elif args.command == "route":
            router = Router.load(args.state)
            scores = router.scores(load_npz(args.features), quantized=args.quantized)
            from .router import probabilities
            q = probabilities(scores, router.alpha)
            save_npz(args.output, {"scores": scores, "probabilities": q})
            report = dict(rows=len(q), tasks=router.tasks, output=args.output)
        else:
            with Path(args.records).open(encoding="utf-8") as stream:
                records = json.load(stream)
            selected = select_epochs(records, tie_policy=args.tie_policy, preferred_epoch=args.preferred_epoch)
            payload = dict(selected=selected, tie_policy=args.tie_policy, preferred_epoch=args.preferred_epoch,
                           selected_using="official_validation_score", score_ties="exact")
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            report = dict(tasks=len(selected), output=args.output)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
    return 0
