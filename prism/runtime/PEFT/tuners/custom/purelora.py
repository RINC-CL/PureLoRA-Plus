# -*- encoding: utf-8 -*-
"""PureLoRA: progressive LoRA slots with external prototype routing."""
from __future__ import annotations

import re
import os
import warnings
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from ...utils import (
    TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING,
    PeftType,
    _freeze_adapter,
    _get_submodules,
    transpose,
    ModulesToSaveWrapper,
)
from ..standard.lora import LoraConfig, LoraLayer, LoraModel, mark_only_lora_as_trainable


def _concat_expert_weights(experts, cache, device, dtype, dim):
    parameters = [expert.mlp.weight for expert in experts]
    cacheable = not (torch.is_grad_enabled() and any(p.requires_grad for p in parameters))
    key = (str(device), str(dtype))
    if cacheable:
        # copy_/optimizer steps change versions; replacing a Parameter or its
        # storage must also invalidate a previously concatenated tensor.
        signature = tuple((id(p), p._version, p.data_ptr()) for p in parameters)
        cached = cache.get(key)
        if cached is not None and cached[0] == signature:
            return cached[1]
    else:
        # A trainable concatenation owns an autograd graph. Reusing it on a
        # subsequent backward either detaches the factors or reuses a freed graph.
        cache.clear()
    weight = torch.cat([p.to(device=device, dtype=dtype) for p in parameters], dim=dim).contiguous()
    if cacheable:
        cache[key] = (signature, weight)
    return weight


@dataclass
class PureLoRAConfig(LoraConfig):
    """One independent low-rank slot per task."""

    expert_num: int = field(default=8, metadata={"help": "Task slots / experts."})
    cur_task: int = field(default=0, metadata={"help": "Current task id (0-based)."})
    task_embedding_dim: int = field(default=64, metadata={"help": "Legacy compatibility field."})

    def __post_init__(self):
        self.peft_type = "PURELORA"


class PureLoRAModel(LoraModel):
    """Replace target linears with ``PureLoRALinear``."""

    def __init__(self, model, config, adapter_name):
        nn.Module.__init__(self)
        self.model = model
        self.forward = self.model.forward
        self.peft_config = config
        self.add_adapter(adapter_name, self.peft_config[adapter_name])

    @staticmethod
    def _prepare_purelora_config(peft_config, model_config):
        if peft_config.target_modules is None:
            if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING:
                raise ValueError("Please specify target_modules in peft_config")
            peft_config.target_modules = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING[
                model_config["model_type"]
            ]
        if peft_config.inference_mode:
            peft_config.merge_weights = True
        return peft_config

    def add_adapter(self, adapter_name, config=None):
        if config is not None:
            model_config = self.model.config.to_dict() if hasattr(self.model.config, "to_dict") else self.model.config
            config = self._prepare_purelora_config(config, model_config)
            self.peft_config[adapter_name] = config
        self._find_and_replace(adapter_name)
        if len(self.peft_config) > 1 and self.peft_config[adapter_name].bias != "none":
            raise ValueError("PureLoRAModel supports only 1 adapter with bias.")
        mark_only_lora_as_trainable(self.model, self.peft_config[adapter_name].bias)
        if self.peft_config[adapter_name].inference_mode:
            _freeze_adapter(self.model, adapter_name)

    def _find_and_replace(self, adapter_name):
        lora_config = self.peft_config[adapter_name]
        self._check_quantization_dependency()
        found = False
        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            if not self._check_target_module_exists(lora_config, key):
                continue
            found = True
            parent, target, target_name, layer = _get_submodules(self.model, key)
            if isinstance(target, LoraLayer):
                target.update_layer(
                    adapter_name,
                    lora_config.r,
                    lora_config.lora_alpha,
                    lora_config.lora_dropout,
                    lora_config.init_lora_weights,
                )
                continue
            new_module = self._create_new_module(lora_config, adapter_name, target, self.model.training, layer)
            self._replace_module(parent, target_name, new_module, target)
        if not found:
            raise ValueError(f"Target modules {lora_config.target_modules} not found in base model.")

    def _create_new_module(self, lora_config, adapter_name, target, training, layer):
        bias = hasattr(target, "bias") and target.bias is not None
        kwargs = {
            "r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "lora_dropout": lora_config.lora_dropout,
            "fan_in_fan_out": lora_config.fan_in_fan_out,
            "init_lora_weights": lora_config.init_lora_weights,
            "expert_num": lora_config.expert_num,
            "cur_task": lora_config.cur_task,
            "layer_id": layer,
        }
        if isinstance(target, torch.nn.Linear):
            in_features, out_features = target.in_features, target.out_features
            if kwargs["fan_in_fan_out"]:
                warnings.warn("fan_in_fan_out set to True for Linear; setting to False.")
                kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = False
        elif isinstance(target, Conv1D):
            in_features, out_features = target.weight.ds_shape if hasattr(target.weight, "ds_shape") else target.weight.shape
            kwargs["is_target_conv_1d_layer"] = True
            if not kwargs["fan_in_fan_out"]:
                warnings.warn("fan_in_fan_out set to False for Conv1D; setting to True.")
                kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = True
        else:
            raise ValueError(f"Target module {target} not supported by PureLoRA.")
        return PureLoRALinear(
            adapter_name,
            in_features,
            out_features,
            bias=bias,
            train_signal=training,
            **kwargs,
        )

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

    def _unload_and_optionally_merge(self, merge=True):
        if getattr(self.model, "is_loaded_in_8bit", False) or getattr(self.model, "is_loaded_in_4bit", False):
            raise ValueError("Cannot merge LoRA layers when the model is loaded in 8-bit or 4-bit mode")
        key_list = [key for key, _ in self.model.named_modules() if "lora" not in key]
        for key in key_list:
            try:
                parent, target, target_name, _ = _get_submodules(self.model, key)
            except IndexError:
                continue
            if isinstance(target, LoraLayer):
                bias = target.bias is not None
                if getattr(target, "is_target_conv_1d_layer", False):
                    new_module = Conv1D(target.out_features, target.in_features)
                else:
                    new_module = nn.Linear(target.in_features, target.out_features, bias=bias)
                if merge:
                    target.merge()
                self._replace_module(parent, target_name, new_module, target)
            if isinstance(target, ModulesToSaveWrapper):
                setattr(parent, target_name, target.modules_to_save[target.active_adapter])
        return self.model


class PureLoRALayer(LoraLayer):
    def __init__(self, in_features: int, out_features: int, expert_num: int, cur_task: int, training: bool, layer_id: int):
        super().__init__(in_features, out_features)
        self.expert_num = int(expert_num)
        self.cur_task = int(cur_task)
        self.training = training
        self.layer_id = layer_id
        self.router = torch.zeros(self.expert_num, dtype=torch.float32)
        if 0 <= self.cur_task < self.expert_num:
            self.router[self.cur_task] = 1.0

    def update_layer(self, adapter_name, r, lora_alpha, lora_dropout, init_lora_weights):
        r = int(r)
        if self.expert_num <= 0:
            raise ValueError(
                f"PureLoRA requires expert_num > 0, got {self.expert_num}"
            )
        if r > 0 and r % self.expert_num != 0:
            raise ValueError(
                f"PureLoRA total rank r={r} is not divisible by "
                f"expert_num={self.expert_num}. Adjust lora_r to a multiple "
                f"of the task count."
            )

        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        self.lora_dropout.update(nn.ModuleDict({adapter_name: dropout}))
        if r > 0:
            self.lora_A.update(
                nn.ModuleDict({adapter_name: PureLoRALinearA(self.in_features, r, self.expert_num, self.cur_task)})
            )
            self.lora_B.update(
                nn.ModuleDict({adapter_name: PureLoRALinearB(r, self.out_features, self.expert_num, self.cur_task)})
            )
            self.scaling[adapter_name] = lora_alpha / r
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)
        self.to(self.weight.device)

    def reset_lora_parameters(self, adapter_name):
        if adapter_name in self.lora_A.keys():
            for i in range(self.expert_num):
                nn.init.normal_(self.lora_A[adapter_name].loraA[i].mlp.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.lora_B[adapter_name].loraB[i].mlp.weight)


class PureLoRALinear(nn.Linear, PureLoRALayer):
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        train_signal: bool = False,
        layer_id: int = 0,
        **kwargs,
    ):
        init_lora_weights = kwargs.pop("init_lora_weights", True)
        expert_num = kwargs.pop("expert_num", 8)
        cur_task = kwargs.pop("cur_task", 0)
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        PureLoRALayer.__init__(self, in_features, out_features, expert_num, cur_task, train_signal, layer_id)
        self.weight.requires_grad = False
        self.fan_in_fan_out = fan_in_fan_out
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T
        nn.Linear.reset_parameters(self)
        self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights)
        self.active_adapter = adapter_name

    def merge(self):
        if self.active_adapter not in self.lora_A.keys():
            return
        if self.merged:
            warnings.warn("Already merged. Nothing to do.")
            return
        if self.r[self.active_adapter] > 0:
            self.merged = True

    def unmerge(self):
        if self.active_adapter not in self.lora_A.keys():
            return
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        if self.r[self.active_adapter] > 0:
            self.merged = False

    def _routing_weights(self, device: torch.device) -> torch.Tensor:
        if self.training:
            out = torch.zeros(self.expert_num, device=device, dtype=torch.float32)
            out[max(0, min(int(self.cur_task), self.expert_num - 1))] = 1.0
            return out
        router = getattr(self, "router", None)
        cached = getattr(self, "_prepared_purelora_gate", None)
        if (cached is not None and router is cached[0] and router._version == cached[1]
                and device == cached[2]
                and getattr(self, "purelora_coefficient_mode", "simplex") == cached[3]):
            return cached[4]
        if router is None:
            out = torch.zeros(self.expert_num, device=device, dtype=torch.float32)
            out[max(0, min(int(self.cur_task), self.expert_num - 1))] = 1.0
            return out
        weights = router.to(device=device, dtype=torch.float32).reshape(-1)
        if weights.numel() != self.expert_num:
            fixed = torch.zeros(self.expert_num, device=device, dtype=torch.float32)
            n = min(self.expert_num, weights.numel())
            fixed[:n] = weights[:n]
            weights = fixed
        if not torch.isfinite(weights).all():
            weights = torch.zeros(self.expert_num, device=device, dtype=torch.float32)
            weights[max(0, min(int(self.cur_task), self.expert_num - 1))] = 1.0
            return weights
        coefficient_mode = str(
            getattr(self, "purelora_coefficient_mode", "simplex")
        ).strip().lower()
        if coefficient_mode == "raw":
            return weights
        if coefficient_mode != "simplex":
            raise ValueError(
                f"Unknown PureLoRA coefficient mode {coefficient_mode!r}; "
                "expected 'simplex' or 'raw'."
            )
        if float(weights.sum().detach().cpu()) <= 0.0:
            weights = torch.zeros(self.expert_num, device=device, dtype=torch.float32)
            weights[max(0, min(int(self.cur_task), self.expert_num - 1))] = 1.0
            return weights
        return weights / weights.sum().clamp_min(1e-8)
    def _record_routing_metadata(self, weights: torch.Tensor, batch_size: int) -> None:
        if os.environ.get("PRISM_ENABLE_ROUTING_DIAG", "0").lower() not in {"1", "true", "yes", "on"}:
            return
        try:
            bs = max(int(batch_size), 1)
            w = weights.detach().float().cpu().reshape(-1)
            if w.numel() <= 0:
                return

            pred = int(torch.argmax(w).item())
            topk = int(min(5, w.numel()))
            vals, idxs = torch.topk(w, k=topk)

            topk_ids = [int(i) for i in idxs.tolist()]
            topk_weights = [float(v) for v in vals.tolist()]
            mask_signal = [float(v) for v in w.tolist()]

            oracle = bool(getattr(self, "oracle_expert_routing", False))
            top1 = bool(getattr(self, "top1_expert_routing", False))
            routing_source = "oracle" if oracle else ("top1" if top1 else "normal")

            self._last_purelora_routing = {
                "eval_task_id": None,
                "predicted_expert_id": pred,
                "predicted_expert_ids": [pred for _ in range(bs)],
                "topk_expert_ids": [list(topk_ids) for _ in range(bs)],
                "topk_weights": [list(topk_weights) for _ in range(bs)],
                "mask_signal": mask_signal,
                "similarity": mask_signal,
                "routing_source": routing_source,
                "top1_expert_routing": top1,
                "oracle_expert_routing": oracle,
            }
        except Exception:
            return
    def forward(self, x: torch.Tensor, **kwargs):
        previous_dtype = x.dtype
        if self.active_adapter not in self.lora_A.keys():
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

        if self.disable_adapters:
            if self.r[self.active_adapter] > 0 and self.merged:
                self.unmerge()
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        elif self.r[self.active_adapter] > 0 and not self.merged:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            x_d = self.lora_dropout[self.active_adapter](x)
            weights = self._routing_weights(x_d.device)
            self._record_routing_metadata(
                weights,
                int(x_d.shape[0]) if getattr(x_d, "ndim", 0) > 0 else 1,
            )
            lora_out = self.lora_A[self.active_adapter].weighted_forward(
                x_d,
                self.lora_B[self.active_adapter],
                weights,
            )
            result = result + lora_out * self.scaling[self.active_adapter]
        else:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        return result.to(previous_dtype)


class PureLoRALinearA(nn.Module):
    def __init__(self, in_features, r, expert_num, cur_task):
        super().__init__()
        self.expert_num = int(expert_num)
        self.cur_task = int(cur_task)
        self.total_r = int(r)
        if self.expert_num <= 0:
            raise ValueError(
                f"PureLoRALinearA requires expert_num > 0, got {self.expert_num}"
            )
        if self.total_r % self.expert_num != 0:
            raise ValueError(
                f"PureLoRALinearA: total rank r={self.total_r} is not divisible "
                f"by expert_num={self.expert_num}"
            )

        # Prism convention: r is the total rank budget shared by all experts.
        self.r = self.total_r // self.expert_num
        self.loraA = nn.ModuleList(
            [
                PureLoRAExpert(in_features, self.r)
                for _ in range(self.expert_num)
            ]
        )
        self._concat_weight_cache = {}

    def _clear_concat_weight_cache(self) -> None:
        self._concat_weight_cache = {}

    def train(self, mode: bool = True):
        self._clear_concat_weight_cache()
        return super().train(mode)

    def _apply(self, fn):
        self._clear_concat_weight_cache()
        return super()._apply(fn)

    def _concat_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Each A_i has shape [expert_rank, in_features].
        return _concat_expert_weights(self.loraA, self._concat_weight_cache, device, dtype, dim=0)

    def forward(self, x: torch.Tensor, task_id: Optional[int] = None) -> torch.Tensor:
        tid = self.cur_task if task_id is None else int(task_id)
        return self.loraA[tid](x)

    def weighted_forward(self, x: torch.Tensor, lora_b: "PureLoRALinearB", weights: torch.Tensor) -> torch.Tensor:
        # Training keeps the old semantic: only current expert participates.
        # This avoids unnecessary concat memory/compute and preserves current-task-only training.
        if self.training:
            tid = max(0, min(int(self.cur_task), self.expert_num - 1))
            return lora_b.loraB[tid](self.loraA[tid](x)) * weights[tid].to(dtype=x.dtype)

        orig_dtype = x.dtype

        # LoRA expert weights are often fp32 while hidden states may be bf16.
        # Compute in LoRA weight dtype, then cast output back to input dtype.
        weight_dtype = self.loraA[0].mlp.weight.dtype
        x_compute = x.to(weight_dtype) if x.dtype != weight_dtype else x

        a_cat = self._concat_weight(x_compute.device, weight_dtype)
        b_cat = lora_b._concat_weight(x_compute.device, weight_dtype)

        # z = x @ A_cat.T, shape [..., total_rank]
        z = F.linear(x_compute, a_cat)

        # Apply expert mixture weights to every rank dimension belonging to that expert.
        w = weights.to(device=z.device, dtype=z.dtype).reshape(-1)
        if w.numel() != self.expert_num:
            fixed = torch.zeros(self.expert_num, device=z.device, dtype=z.dtype)
            n = min(self.expert_num, w.numel())
            fixed[:n] = w[:n]
            w = fixed
        rank_weights = torch.repeat_interleave(w, self.r)
        z = z * rank_weights

        # out = z @ B_cat.T, shape [..., out_features]
        out = F.linear(z, b_cat)
        return out.to(orig_dtype)



class PureLoRALinearB(nn.Module):
    def __init__(self, r, out_features, expert_num, cur_task):
        super().__init__()
        self.expert_num = int(expert_num)
        self.cur_task = int(cur_task)
        self.total_r = int(r)
        self.out_features = out_features
        if self.expert_num <= 0:
            raise ValueError(
                f"PureLoRALinearB requires expert_num > 0, got {self.expert_num}"
            )
        if self.total_r % self.expert_num != 0:
            raise ValueError(
                f"PureLoRALinearB: total rank r={self.total_r} is not divisible "
                f"by expert_num={self.expert_num}"
            )

        # Prism convention: r is the total rank budget shared by all experts.
        self.r = self.total_r // self.expert_num
        self.loraB = nn.ModuleList(
            [
                PureLoRAExpert(self.r, out_features)
                for _ in range(self.expert_num)
            ]
        )
        self._concat_weight_cache = {}

    def _clear_concat_weight_cache(self) -> None:
        self._concat_weight_cache = {}

    def train(self, mode: bool = True):
        self._clear_concat_weight_cache()
        return super().train(mode)

    def _apply(self, fn):
        self._clear_concat_weight_cache()
        return super()._apply(fn)

    def _concat_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Each B_i has shape [out_features, r].
        return _concat_expert_weights(self.loraB, self._concat_weight_cache, device, dtype, dim=1)

    def forward(self, x: torch.Tensor, task_id: Optional[int] = None) -> torch.Tensor:
        tid = self.cur_task if task_id is None else int(task_id)
        return self.loraB[tid](x)



class PureLoRAExpert(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.mlp = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x):
        orig_dtype = x.dtype
        weight_dtype = self.mlp.weight.dtype
        if x.dtype != weight_dtype:
            x = x.to(weight_dtype)
        return self.mlp(x).to(orig_dtype)


def sync_purelora_cur_task(model: nn.Module, cur_task: int) -> None:
    for m in model.modules():
        if isinstance(m, PureLoRALinear):
            m.cur_task = int(cur_task)
            for child in m.lora_A.values():
                if isinstance(child, PureLoRALinearA):
                    child.cur_task = int(cur_task)
            for child in m.lora_B.values():
                if isinstance(child, PureLoRALinearB):
                    child.cur_task = int(cur_task)


def apply_purelora_expert_trainable_mask(model: nn.Module, cur_task: int, adapter_name: str = "default") -> None:
    pat = re.compile(rf"lora_[AB]\.{re.escape(adapter_name)}\.lora[AB]\.(\d+)\.(?:mlp\.)?weight$")

    matched = 0
    trainable = 0
    frozen = 0

    for name, p in model.named_parameters():
        m = pat.search(name)
        if not m:
            continue

        matched += 1
        tid = int(m.group(1))
        flag = tid == int(cur_task)
        p.requires_grad = flag

        if flag:
            trainable += p.numel()
        else:
            frozen += p.numel()

    print(
        f"[PureLoRA mask summary] cur_task={cur_task}, "
        f"matched_tensors={matched}, "
        f"trainable_params={trainable:,}, "
        f"frozen_lora_params={frozen:,}"
    )


def set_purelora_routing_weights(
    model: nn.Module,
    weights: torch.Tensor,
    *,
    normalize: bool = True,
    detach: bool = True,
    coefficient_mode: str = "simplex",
    cache_for_forward: bool = False,
) -> None:
    """Write one shared expert gate to every PureLoRA layer.

    The defaults preserve the historical inference behavior exactly.  The
    explicit ``detach=False`` path is used by the TFPv3 utility collector to
    differentiate answer loss with respect to the shared 34-dimensional gate.
    ``coefficient_mode='raw'`` is reserved for anchored/scale diagnostics and
    intentionally skips the per-layer simplex normalization.
    """

    mode = str(coefficient_mode).strip().lower()
    if mode not in {"simplex", "raw"}:
        raise ValueError(
            f"Unknown PureLoRA coefficient mode {coefficient_mode!r}; "
            "expected 'simplex' or 'raw'."
        )
    if mode == "raw" and normalize:
        raise ValueError(
            "PureLoRA raw coefficient mode requires normalize=False."
        )

    if detach:
        weights = weights.detach()
    weights = weights.to(dtype=torch.float32).reshape(-1)
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("PureLoRA routing weights must be finite.")
    if normalize:
        total = weights.sum()
        if float(total.detach().cpu()) <= 0.0:
            raise ValueError("Simplex PureLoRA routing weights must have positive mass.")
        weights = weights / total.clamp_min(1e-8)

    matched = 0
    prepared_by_device = {}
    for m in model.modules():
        if not isinstance(m, PureLoRALinear):
            continue
        matched += 1
        target_len = int(getattr(m, "expert_num", weights.numel()))
        vec = weights
        if vec.numel() != target_len:
            raise ValueError(
                f"PureLoRA gate has {vec.numel()} entries; layer expects {target_len}."
            )
        m.purelora_coefficient_mode = mode
        device = next(m.parameters()).device
        if cache_for_forward:
            if device not in prepared_by_device:
                # Ordinary tensors retain version counters even when the
                # caller runs generation in inference_mode. Version checks
                # invalidate the cache if a caller edits the gate in-place.
                with torch.inference_mode(False):
                    router = vec.to(device=device, dtype=torch.float32).clone()
                    prepared = router if mode == "raw" else router / router.sum().clamp_min(1e-8)
                prepared_by_device[device] = (router, router._version, device, mode, prepared)
            m._prepared_purelora_gate = prepared_by_device[device]
            m.router = m._prepared_purelora_gate[0]
        else:
            m.router = vec.to(device=device, dtype=torch.float32)
            m._prepared_purelora_gate = None
    if matched <= 0:
        raise ValueError("No PureLoRALinear modules found while setting routing weights.")
