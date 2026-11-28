"""Assemble selected paired slots without averaging LoRA factors."""
from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

FACTOR = re.compile(r"\.lora_([AB])(?:\.default)?\.lora([AB])\.(\d+)\.mlp\.weight$")


def load_adapter(checkpoint: Path):
    import torch
    safe = checkpoint / "adapter_model.safetensors"
    if safe.exists():
        from safetensors.torch import load_file
        return load_file(str(safe), device="cpu")
    return torch.load(checkpoint / "adapter_model.bin", map_location="cpu", weights_only=True)


def assemble(selected: list[dict], output: Path, task_count: int) -> dict:
    import torch

    if output.exists():
        raise FileExistsError(output)
    if {row["task"] for row in selected} != set(range(task_count)) or len(selected) != task_count:
        raise ValueError("Selection must cover every task exactly once")
    paths = {row["task"]: Path(row["checkpoint"]).resolve() for row in selected}
    sources = {path: load_adapter(path) for path in set(paths.values())}
    reference_path = paths[task_count - 1]
    reference = sources[reference_path]
    configs = {path: json.loads((path / "adapter_config.json").read_text()) for path in sources}
    for cfg in configs.values():
        if cfg.get("peft_type") != "PURELORA" or cfg.get("expert_num") != task_count:
            raise ValueError("ECS assembly requires matching public PureLoRA expert pools")
        for key in ("r", "lora_alpha", "target_modules", "bias"):
            if cfg.get(key) != configs[reference_path].get(key):
                raise ValueError(f"Candidate adapter {key} differs")
    assembled, factors = {}, {}
    for path, state in sources.items():
        if state.keys() != reference.keys():
            raise ValueError("Candidate adapter layouts differ")
        for key,value in state.items():
            if value.shape != reference[key].shape or value.dtype != reference[key].dtype or not bool(torch.isfinite(value).all()):
                raise ValueError(f"Candidate shape/dtype/finite-value mismatch: {key}")
    for key,value in reference.items():
        match = FACTOR.search(key)
        if match:
            factor, repeated_factor, task = match.groups()
            task = int(task)
            if factor != repeated_factor or task not in paths:
                raise ValueError(f"Invalid physical paired factor: {key}")
            factors.setdefault(key[:match.start()], {}).setdefault(task, set()).add(factor)
            assembled[key] = sources[paths[task]][key].clone()
        else:
            if "lora_" in key:
                raise ValueError(f"Unrecognized expert tensor: {key}")
            if any(not torch.equal(state[key], value) for state in sources.values()):
                raise ValueError("Nonexpert weights changed between candidates")
            assembled[key] = value.clone()
    if not factors or any(set(slots) != set(range(task_count)) or any(pair != {"A", "B"} for pair in slots.values())
                          for slots in factors.values()):
        raise ValueError("Every adapted layer needs a matched A/B pair for every task")
    states = {path: torch.load(path / "purelora_state.pt", map_location="cpu", weights_only=True) for path in sources}
    state = copy.deepcopy(states[reference_path])
    for key,value in list(state.items()):
        if isinstance(value, list) and len(value) == task_count:
            state[key] = [copy.deepcopy(states[paths[task]][key][task]) for task in range(task_count)]
    state["cur_task"] = task_count - 1
    output.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "tokenizer.model", "added_tokens.json", "non_lora_trainables.bin"):
        source = reference_path / name
        if source.exists():
            shutil.copyfile(source, output / name)
    cfg = configs[reference_path]
    cfg["cur_task"] = task_count - 1
    cfg["inference_mode"] = True
    (output / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    torch.save(assembled, output / "adapter_model.bin")
    torch.save(state, output / "purelora_state.pt")
    metadata = {"selection": selected, "inference_only": True, "paired_modules": len(factors),
                "operation": "copy selected task A_i and matching B_i; preserve sum_i q_i B_i A_i"}
    (output / "ecs_selection.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
