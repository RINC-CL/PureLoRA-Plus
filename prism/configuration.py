"""Strict, dependency-free JSON configuration for the released host."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

METRICS = {"exact", "anls", "imagenet", "textvqa", "caption", "ocrvqa", "gqa", "scienceqa"} | {
    "tfp:" + name for name in ("exact", "choice", "multi_vqa", "relaxed", "anls", "finvis", "ocr_exact", "mapqa")}


def read_config(path: str | Path) -> dict:
    path = Path(path).expanduser().resolve()
    config = json.loads(path.read_text())
    required = {"benchmark", "base_model", "vision_tower", "routing_tower", "output_root", "tasks"}
    allowed = required | {"data_root", "model_root", "text_tower", "mm_projector", "rank_per_expert",
                          "lora_alpha_per_expert", "seed", "training", "generation"}
    if not isinstance(config, dict) or required - config.keys() or config.keys() - allowed:
        raise ValueError(f"Config requires {sorted(required)}; allowed keys: {sorted(allowed)}")
    if config["benchmark"] not in {"flex", "ucit", "trigap"}:
        raise ValueError("benchmark must be flex, ucit or trigap")

    def resolve(value: str, root: Path) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Paths must be nonempty strings")
        target = Path(os.path.expandvars(value)).expanduser()
        return str((root / target).resolve() if not target.is_absolute() else target.resolve())

    parent = path.parent
    data_root = Path(resolve(config.get("data_root", "."), parent))
    model_root = Path(resolve(config.get("model_root", "."), parent))
    for key in ("base_model", "vision_tower", "routing_tower", "text_tower", "mm_projector"):
        if key in config:
            config[key] = resolve(config[key], model_root)
    config.setdefault("text_tower", config["routing_tower"])
    config["output_root"] = resolve(config["output_root"], parent)
    config["data_root"], config["model_root"] = str(data_root), str(model_root)
    tasks = config["tasks"]
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must be a nonempty list in expert-slot order")
    for index, task in enumerate(tasks):
        needed = {"id", "name", "train_file", "image_root", "metric"}
        supported = needed | {"validation_questions", "validation_annotations", "test_questions", "test_annotations"}
        if not isinstance(task, dict) or needed - task.keys() or task.keys() - supported:
            raise ValueError(f"Task {index}: requires {sorted(needed)}; allowed keys: {sorted(supported)}")
        if type(task["id"]) is not int or task["id"] != index:
            raise ValueError("Task ids must be consecutive integers starting at zero")
        if not isinstance(task["name"], str) or not task["name"].strip() or task["metric"] not in METRICS:
            raise ValueError(f"Invalid task name or metric at slot {index}")
        for key in ("train_file", "image_root", "validation_questions", "validation_annotations",
                    "test_questions", "test_annotations"):
            if key in task:
                task[key] = resolve(task[key], data_root)
        if "validation_questions" in task and task["validation_questions"] in {task.get("test_questions"), task["train_file"]}:
            raise ValueError("Training, validation and test question files must be distinct")
    if len({task["name"] for task in tasks}) != len(tasks):
        raise ValueError("Task names must be unique")
    for key, default in (("rank_per_expert", 8), ("lora_alpha_per_expert", 16), ("seed", 42)):
        config.setdefault(key, default)
        if type(config[key]) is not int or config[key] < (0 if key == "seed" else 1):
            raise ValueError(f"{key} must be a valid nonnegative/positive integer")
    training = {"epochs": 3.0, "batch_size": 1, "gradient_accumulation_steps": 16,
                "learning_rate": 2e-4, "model_max_length": 2048, "precision": "bf16",
                "dataloader_workers": 0, "lora_dropout": 0.0,
                "min_learning_rate": 2e-5, "warmup_epochs": 0.03}
    overrides = config.get("training", {})
    if not isinstance(overrides, dict) or overrides.keys() - training.keys():
        raise ValueError(f"training supports only {sorted(training)}")
    training.update(overrides)
    if training["precision"] not in {"bf16", "fp16"}:
        raise ValueError("Training supports bf16 or fp16 on CUDA")
    for key in ("epochs", "batch_size", "gradient_accumulation_steps", "learning_rate", "model_max_length"):
        if isinstance(training[key], bool) or not math.isfinite(float(training[key])) or float(training[key]) <= 0:
            raise ValueError(f"Invalid training {key}")
    for key in ("batch_size", "gradient_accumulation_steps", "model_max_length", "dataloader_workers"):
        if type(training[key]) is not int or training[key] < (0 if key == "dataloader_workers" else 1):
            raise ValueError(f"Invalid integer training {key}")
    if not 0 <= training["lora_dropout"] < 1:
        raise ValueError("lora_dropout must lie in [0, 1)")
    if not 0 <= training["min_learning_rate"] <= training["learning_rate"] or not 0 <= training["warmup_epochs"] < training["epochs"]:
        raise ValueError("Invalid minimum learning rate or warmup duration")
    config["training"] = training
    generation = {"max_new_tokens": 128, "precision": "fp32"}
    overrides = config.get("generation", {})
    if not isinstance(overrides, dict) or overrides.keys() - generation.keys():
        raise ValueError(f"generation supports only {sorted(generation)}")
    generation.update(overrides)
    if generation["precision"] not in {"fp32", "bf16", "fp16"}:
        raise ValueError("Generation supports fp32, bf16 or fp16")
    if type(generation["max_new_tokens"]) is not int or generation["max_new_tokens"] < 1:
        raise ValueError("max_new_tokens must be positive")
    config["generation"] = generation
    return config
