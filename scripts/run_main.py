#!/usr/bin/env python3
"""Run the PureLoRA, WPM+RSC, or full PureLoRA+ main experiment."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prism.configuration import read_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", choices=("baseline", "routing", "full"), required=True)
    parser.add_argument("--checkpoint", type=Path,
                        help="Existing expert pool; for full, supply the ECS-selected pool")
    parser.add_argument("--router", type=Path, help="Existing fitted router for routing/full")
    parser.add_argument("--device", default="cuda", help="Frozen-feature extraction device")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = read_config(args.config)
    output = Path(config["output_root"]) / args.variant
    config["output_root"] = str(output / "host")
    run_config = output / "run_config.json"
    commands: list[list[str]] = []

    def command(module: str, *values: object) -> None:
        commands.append([sys.executable, "-B", "-m", module, *map(str, values)])

    if args.variant == "baseline" and args.router:
        parser.error("baseline uses NCM routing; choose routing/full for --router")
    command("prism", "check", "--config", run_config, "--assets")
    if args.checkpoint:
        checkpoint = args.checkpoint.expanduser().resolve()
    else:
        epochs = (3 if config["benchmark"] == "flex" else 3.5) if args.variant == "full" else 1
        command("prism", "train", "--config", run_config, "--epochs", epochs)
        checkpoints = Path(config["output_root"]) / "checkpoints" / f"epochs_{epochs:g}"
        checkpoint = checkpoints / f"task_{len(config['tasks']) - 1:02d}"
        if args.variant == "full":
            selected = output / "ecs"
            command("prism", "ecs", "--config", run_config,
                    "--candidates", checkpoints / "candidates.json", "--output", selected)
            checkpoint = selected / "pool"
    router = None
    if args.variant != "baseline":
        router = args.router.expanduser().resolve() if args.router else output / "router.npz"
        if not args.router:
            command("prism", "extract-features", "--config", run_config,
                    "--device", args.device, "--output", output / "features.npz")
            command("purelora_plus", "prepare", "--features", output / "features.npz",
                    "--output", output / "cache.npz")
            command("purelora_plus", "fit", "--cache", output / "cache.npz", "--output", router)
    scores = []
    for task in config["tasks"]:
        folder = output / "evaluation" / f"task_{task['id']:02d}"
        prediction = folder / "answers.jsonl"
        extra = ["--router", router] if router else []
        command("prism", "generate", "--config", run_config, "--checkpoint", checkpoint,
                "--task", task["id"], "--split", "test", "--output", prediction, *extra)
        command("prism", "score", "--config", run_config, "--task", task["id"],
                "--split", "test", "--predictions", prediction, "--output", folder / "score")
        scores.append((task, folder / "score" / "score.json"))
    if args.dry_run:
        print(json.dumps({"variant": args.variant, "tasks": len(config["tasks"]),
                          "output": str(output), "commands": commands}, indent=2))
        return
    if output.exists():
        raise FileExistsError(f"Choose a fresh output_root: {output}")
    output.mkdir(parents=True)
    run_config.write_text(json.dumps(config, indent=2) + "\n")
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    release = str(Path(__file__).resolve().parents[1])
    environment["PYTHONPATH"] = release + (os.pathsep + environment["PYTHONPATH"]
                                             if environment.get("PYTHONPATH") else "")
    for values in commands:
        subprocess.run(values, env=environment, check=True)
    rows = []
    for task, path in scores:
        score = json.loads(path.read_text())
        rows.append({"task": task["id"], "name": task["name"], **score})
    report = {"variant": args.variant, "benchmark": config["benchmark"],
              "checkpoint": str(checkpoint), "router": str(router) if router else None,
              "macro_score": sum(row["score"] for row in rows) / len(rows), "tasks": rows}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
