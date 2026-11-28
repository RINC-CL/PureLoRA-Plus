# Modified for PureLoRA+ (2026): portable configuration and host integration.
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone.shared.peft_llm_targets import collect_peft_target_linear_suffixes
from config.backbone.registry import get_routing_feature_dim
from method.base.context import CLContext
from method.base.integration import CLIntegration
from method.base.peft_extension import register_peft_extension
from method.base.routing_utils import extract_routing_image_features
from method.factory import CLMethodFactory

_STAGE1_MODULE_ROUTERS = {"pras", "ddas", "proof", "tppt", "ptl"}


_PEFT_EXT_REGISTERED = False


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {
            "1",
            "true",
            "yes",
            "y",
            "on",
        }
    return bool(value)


def _load_fixed_expert_weights(raw: Any, task_num: int) -> Optional[List[float]]:
    """Load a deterministic inference-only mixture for FLEX-MathInterference.

    The value may be a JSON list, a comma-separated list, or a JSON file.  It
    is intentionally opt-in and only consulted by the PureLoRA integration;
    ordinary routing remains unchanged when the variable is absent.
    """

    if raw is None or str(raw).strip() == "":
        return None
    if isinstance(raw, (list, tuple)):
        parsed = raw
    else:
        value = str(raw).strip()
        if os.path.isfile(os.path.expanduser(value)):
            with open(os.path.expanduser(value), "r", encoding="utf-8") as handle:
                value = handle.read().strip()
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            parsed = [part.strip() for part in value.split(",") if part.strip()]
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("TFPMI_FIXED_EXPERT_WEIGHTS must be a list or JSON file")
    weights = [float(item) for item in parsed]
    if len(weights) != int(task_num):
        raise ValueError(
            f"TFPMI_FIXED_EXPERT_WEIGHTS has {len(weights)} entries; expected {int(task_num)}"
        )
    if any(not math.isfinite(item) or item < 0.0 for item in weights):
        raise ValueError("TFPMI_FIXED_EXPERT_WEIGHTS must be finite and non-negative")
    total = sum(weights)
    if total <= 0.0:
        raise ValueError("TFPMI_FIXED_EXPERT_WEIGHTS must have positive mass")
    return [item / total for item in weights]


def _load_fixed_layerwise_weights(raw: Any, task_num: int) -> Optional[Dict[str, List[float]]]:
    """Load ``prefix -> expert weights`` gates for layer-wise ablations."""

    if raw is None or str(raw).strip() == "":
        return None
    if isinstance(raw, dict):
        parsed = raw
    else:
        value = str(raw).strip()
        if os.path.isfile(os.path.expanduser(value)):
            with open(os.path.expanduser(value), "r", encoding="utf-8") as handle:
                value = handle.read().strip()
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            raise ValueError("TFPMI_FIXED_LAYERWISE_WEIGHTS must be a JSON object or JSON file")
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("TFPMI_FIXED_LAYERWISE_WEIGHTS must be a non-empty object")
    return {
        str(prefix): _load_fixed_expert_weights(weights, task_num) or []
        for prefix, weights in parsed.items()
    }


def ensure_peft_extension_registered() -> None:
    """Register PureLoRA with Prism's bundled PEFT implementation."""

    global _PEFT_EXT_REGISTERED
    if _PEFT_EXT_REGISTERED:
        return

    from PEFT.tuners.custom.purelora import (
        PureLoRAConfig,
        PureLoRAModel,
    )

    register_peft_extension(
        peft_type="PURELORA",
        config_cls=PureLoRAConfig,
        tuner_model_cls=PureLoRAModel,
    )
    _PEFT_EXT_REGISTERED = True


def _unwrap_peft_root(model: nn.Module) -> nn.Module:
    return getattr(model, "_base_model", model)


@CLMethodFactory.register("purelora")
class PureloraIntegration(CLIntegration):
    """Task-specific progressive LoRA with dual-modality prototype routing."""

    STATE_FILE = "purelora_state.pt"

    def __init__(self, config: Any):
        super().__init__(config)

        self.task_num = int(
            getattr(
                config,
                "task_num",
                getattr(config, "expert_num", 8),
            )
        )
        self.cur_task = int(getattr(config, "cur_task", 0))
        self.feature_dim = int(
            get_routing_feature_dim(
                getattr(config, "backbone", None)
            )
        )

        if self.task_num <= 0:
            raise ValueError(
                f"PureLoRA requires task_num > 0, got {self.task_num}"
            )
        if not 0 <= self.cur_task < self.task_num:
            raise ValueError(
                f"PureLoRA cur_task={self.cur_task} is outside "
                f"[0, {self.task_num - 1}]"
            )

        self.mixture_logit_scale = float(
            getattr(config, "mixture_logit_scale", 28.0)
        )
        self.purelora_power_alpha = float(
            os.environ.get(
                "PURELORA_POWER_ALPHA",
                getattr(config, "purelora_power_alpha", 1.0),
            )
        )
        if (
            not math.isfinite(self.purelora_power_alpha)
            or self.purelora_power_alpha <= 0.0
        ):
            raise ValueError(
                "PureLoRA power alpha must be finite and positive, got "
                f"{self.purelora_power_alpha!r}"
        )
        self._last_power_prior: Optional[torch.Tensor] = None
        self._power_applied_in_router = False
        self.top1_expert_routing = _as_bool(
            getattr(config, "top1_expert_routing", False)
        )
        self.oracle_expert_routing = _as_bool(
            getattr(config, "oracle_expert_routing", False)
        )
        self.fixed_expert_weights = _load_fixed_expert_weights(
            os.environ.get(
                "TFPMI_FIXED_EXPERT_WEIGHTS",
                getattr(config, "tfpmi_fixed_expert_weights", None),
            ),
            self.task_num,
        )
        self.fixed_layerwise_weights = _load_fixed_layerwise_weights(
            os.environ.get(
                "TFPMI_FIXED_LAYERWISE_WEIGHTS",
                getattr(config, "tfpmi_fixed_layerwise_weights", None),
            ),
            self.task_num,
        )
        if self.fixed_expert_weights is not None and self.fixed_layerwise_weights is not None:
            raise ValueError("set only one of TFPMI_FIXED_EXPERT_WEIGHTS and TFPMI_FIXED_LAYERWISE_WEIGHTS")
        if self.fixed_expert_weights is not None:
            print(
                "[PureLoRA] TFPMI fixed expert mixture enabled: "
                f"{self.fixed_expert_weights}",
                flush=True,
            )

        self.purelora_image_weight = float(
            getattr(config, "purelora_image_weight", 0.5)
        )
        self.purelora_text_weight = float(
            getattr(config, "purelora_text_weight", 0.5)
        )
        # Infer probe override (accel workers inherit process env).
        img_env = os.environ.get("PURELORA_IMAGE_WEIGHT")
        txt_env = os.environ.get("PURELORA_TEXT_WEIGHT")
        if img_env is not None:
            self.purelora_image_weight = float(img_env)
        if txt_env is not None:
            self.purelora_text_weight = float(txt_env)

        if self.purelora_image_weight < 0:
            raise ValueError("purelora_image_weight must be nonnegative")
        if self.purelora_text_weight < 0:
            raise ValueError("purelora_text_weight must be nonnegative")
        if (
            self.purelora_image_weight
            + self.purelora_text_weight
            <= 0
        ):
            raise ValueError(
                "At least one PureLoRA modality weight must be positive"
            )
        print(
            "[PureLoRA] routing fusion image:text = "
            f"{self.purelora_image_weight:g}:{self.purelora_text_weight:g}",
            flush=True,
        )

        self.purelora_router = str(
            getattr(config, "purelora_router", "prototype")
        ).strip().lower()
        if self.purelora_router in {"", "base", "cosine", "ncm"}:
            self.purelora_router = "prototype"
        if self.purelora_router != "prototype":
            raise ValueError("This release supports PureLoRA NCM and the public Router hook only")
        self.purelora_router_temperature = float(
            getattr(
                config,
                "purelora_router_temperature",
                max(1.0 / max(self.mixture_logit_scale, 1e-8), 1e-8),
            )
        )
        self.purelora_router_image_weight = float(
            getattr(
                config,
                "purelora_router_image_weight",
                self.purelora_image_weight,
            )
        )
        self.purelora_router_text_weight = float(
            getattr(
                config,
                "purelora_router_text_weight",
                self.purelora_text_weight,
            )
        )
        if self.purelora_router_image_weight < 0:
            raise ValueError(
                "purelora_router_image_weight must be nonnegative"
            )
        if self.purelora_router_text_weight < 0:
            raise ValueError(
                "purelora_router_text_weight must be nonnegative"
            )
        if (
            self.purelora_router_image_weight
            + self.purelora_router_text_weight
            <= 0
        ):
            raise ValueError(
                "At least one PureLoRA router modality weight must be positive"
            )
        self.purelora_router_fusion = str(
            getattr(config, "purelora_router_fusion", "logit")
        ).strip().lower()
        if self.purelora_router_fusion not in {"logit", "prob"}:
            self.purelora_router_fusion = "logit"
        self.purelora_router_normalize_mixture = _as_bool(
            getattr(config, "purelora_router_normalize_mixture", True)
        )

        self.purelora_hc_prototypes = _as_bool(
            getattr(config, "purelora_hc_prototypes", False)
        )
        self.purelora_hc_num_prototypes = max(
            1,
            int(getattr(config, "purelora_hc_num_prototypes", 100)),
        )
        self.purelora_hc_max_samples = max(
            self.purelora_hc_num_prototypes,
            int(getattr(config, "purelora_hc_max_samples", 10000)),
        )
        self.purelora_hc_agglomerative_limit = max(
            self.purelora_hc_num_prototypes,
            int(
                getattr(
                    config,
                    "purelora_hc_agglomerative_limit",
                    4000,
                )
            ),
        )
        self.purelora_hc_microclusters = max(
            self.purelora_hc_num_prototypes,
            int(
                getattr(
                    config,
                    "purelora_hc_microclusters",
                    self.purelora_hc_num_prototypes * 10,
                )
            ),
        )

        self._purelora_hc_image_features: Dict[
            int, List[torch.Tensor]
        ] = {}
        self._purelora_hc_text_features: Dict[
            int, List[torch.Tensor]
        ] = {}
        self._purelora_hc_image_anchors: Dict[
            int, torch.Tensor
        ] = {}
        self._purelora_hc_text_anchors: Dict[
            int, torch.Tensor
        ] = {}
        self._purelora_hc_seen_samples: Dict[int, int] = {}
        self._purelora_hc_finalized_tasks: set[int] = set()

        self.image_anchors: Optional[nn.ParameterList] = None
        self.text_anchors: Optional[nn.ParameterList] = None
        self.image_boundary: Optional[nn.ParameterList] = None
        self.text_boundary: Optional[nn.ParameterList] = None
        # Prototype anchors are initialized with a one-count random prior and
        # then updated by local training batches.  Keep that prior so the
        # local running means can be reduced to a true global mean at save
        # time without counting the prior once per distributed rank.
        self._prototype_prior_image_anchors: Optional[List[torch.Tensor]] = None
        self._prototype_prior_text_anchors: Optional[List[torch.Tensor]] = None
        self._prototype_sync_base_image_anchors: Optional[List[torch.Tensor]] = None
        self._prototype_sync_base_text_anchors: Optional[List[torch.Tensor]] = None
        self._prototype_sync_base_image_boundaries: Optional[List[torch.Tensor]] = None
        self._prototype_sync_base_text_boundaries: Optional[List[torch.Tensor]] = None
        self._prototype_synced_tasks: set[int] = set()
        self._prototype_dirty_tasks: set[int] = set()
        self._prototypes_checkpoint_synced = False
        self._image_router = self._build_feature_router(
            modality="image",
        )
        self._text_router = self._build_feature_router(
            modality="text",
        )
        self._stage1_router = self._build_stage1_module_router()
        self._last_classifier_routing: Optional[Dict[str, Any]] = None

        self._model_ref: Optional[nn.Module] = None
        self._active_train_task: Optional[int] = None
        self._warned_missing_features = False

        self._routing_match_correct = 0
        self._routing_match_total = 0
        self._routing_mask_sum: List[float] = [
            0.0 for _ in range(self.task_num)
        ]
        self._routing_eval_task_id: Optional[int] = None
        self._last_routing_metadata: Optional[Dict[str, Any]] = None
        self._adaptive_state_path = str(
            os.environ.get("PURELORA_ADAPTIVE_STATE", "") or ""
        ).strip()
        self._adaptive_router = None
        self._adaptive_payload = None
        self._adaptive_checkpoint_dir = None
        self._adaptive_batch_metadata = None

    @property
    def adaptive_routing_enabled(self) -> bool:
        return bool(self._adaptive_state_path)

    def _validate_adaptive_conflicts(self) -> None:
        conflicts = []
        if self._purelora_method_label() != "purelora":
            conflicts.append("non-PureLoRA method")
        if self.purelora_power_alpha != 1.0:
            conflicts.append("PURELORA_POWER_ALPHA")
        if self.top1_expert_routing:
            conflicts.append("top1_expert_routing")
        if self.oracle_expert_routing:
            conflicts.append("oracle_expert_routing")
        if self.fixed_expert_weights is not None:
            conflicts.append("TFPMI_FIXED_EXPERT_WEIGHTS")
        if self.fixed_layerwise_weights is not None:
            conflicts.append("TFPMI_FIXED_LAYERWISE_WEIGHTS")
        if self.purelora_router != "prototype" or self.purelora_hc_prototypes:
            conflicts.append("stage-1/prototype override")
        for name in ("UC_PURELORA_STATE", "PURELORA_AUTO_ALPHA_STATE"):
            if str(os.environ.get(name, "")).strip():
                conflicts.append(name)
        if getattr(self.config, "uc_purelora_state_path", None):
            conflicts.append("uc_purelora_state_path")
        if conflicts:
            raise ValueError("Adaptive routing conflicts with " + ", ".join(conflicts))

    def configure_adaptive_router(self, model: nn.Module, state_path: Any) -> None:
        """Bind a sidecar to the actually loaded expert checkpoint, or disable it."""
        from pathlib import Path

        if state_path is None or not str(state_path).strip():
            self._adaptive_state_path = ""
            self._adaptive_router = None
            self._adaptive_payload = None
            self._adaptive_batch_metadata = None
            self._last_routing_metadata = None
            self._last_power_prior = None
            return
        self._validate_adaptive_conflicts()
        if self._adaptive_checkpoint_dir is None:
            raise RuntimeError("Load the PureLoRA checkpoint before configuring adaptive routing")

        from PEFT.tuners.custom.purelora import PureLoRALinear
        from method.custom.purelora.adaptive_features import FEATURE_VERSION
        from method.custom.purelora.adaptive_router import load_router_state

        device = next(model.parameters()).device
        path = Path(state_path).expanduser().resolve()
        router, payload = load_router_state(path, device=device)
        physical_count = int(payload["physical_expert_count"])
        modules = [m for m in _unwrap_peft_root(model).modules() if isinstance(m, PureLoRALinear)]
        if not modules or physical_count != self.task_num:
            raise ValueError("Adaptive state physical expert count does not match the loaded model")
        for module in modules:
            if int(module.expert_num) != physical_count:
                raise ValueError("Adaptive state physical expert count differs across LoRA layers")
            for adapter, bank in module.lora_A.items():
                if len(bank.loraA) != physical_count or len(module.lora_B[adapter].loraB) != physical_count:
                    raise ValueError("Adaptive state physical expert count differs from LoRA storage")
        metadata = payload["metadata"]
        if metadata.get("feature_version") != FEATURE_VERSION:
            raise ValueError("Adaptive routing feature_version mismatch")
        if "checkpoint_stage" in metadata:
            stage = int(metadata["checkpoint_stage"])
            if any(int(expert) > stage for expert in payload["expert_ids"]):
                raise ValueError("Adaptive state includes an expert beyond checkpoint_stage")

        import hashlib

        expected_hash = str(metadata.get("checkpoint_sha256", "")).strip().lower()
        if len(expected_hash) != 64:
            raise ValueError("Adaptive state requires a checkpoint_sha256")
        checkpoint_dir = Path(self._adaptive_checkpoint_dir)
        candidates = [checkpoint_dir / name for name in ("adapter_model.safetensors", "adapter_model.bin")]
        adapter_path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if adapter_path is None:
            raise FileNotFoundError(f"Cannot validate adaptive source checkpoint in {checkpoint_dir}")
        digest = hashlib.sha256()
        with adapter_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            raise ValueError("Adaptive state/checkpoint hash mismatch")
        router.eval()
        self._adaptive_router = router
        self._adaptive_payload = payload
        self._adaptive_batch_metadata = None
        self._adaptive_state_path = str(path)
        self._last_power_prior = None
        self._last_classifier_routing = None

    def _route_adaptive(self, model, input_ids, images, context: CLContext) -> None:
        if context.forward_inputs.get("adaptive_routed", False):
            return
        if context.routing_text is None and not context.routing_text_provided:
            raise ValueError("Adaptive inference requires explicit routing_text from the current question")
        self._validate_adaptive_conflicts()
        if self._adaptive_router is None:
            self.configure_adaptive_router(model, self._adaptive_state_path)

        from method.custom.purelora.adaptive_features import extract_adaptive_features
        from method.custom.purelora.adaptive_router import scatter_expert_weights

        image_feat, text_feat = extract_adaptive_features(
            self, model, images, context.routing_text
        )
        feature = image_feat if image_feat is not None else text_feat
        if feature.shape[0] != 1 or (isinstance(input_ids, torch.Tensor) and input_ids.shape[0] != 1):
            raise ValueError("Adaptive shared LoRA gates require one sample per generate call")
        payload = self._adaptive_payload
        with torch.no_grad():
            result = self._adaptive_router(
                image_feat, text_feat,
                payload["image_prototypes"], payload["text_prototypes"],
            )
            weights = scatter_expert_weights(
                result["weights"], payload["expert_ids"], payload["physical_expert_count"]
            ).reshape(-1)
        self._last_power_prior = None
        self._last_classifier_routing = None
        self._adaptive_batch_metadata = None
        self._power_applied_in_router = False
        self._set_expert_mix(model, weights, cache_for_forward=True)
        self._record_eval_routing(
            weights, self._resolve_eval_task_id(model, context), 1, "adaptive"
        )
        rho = result["rho"].detach().float().cpu().reshape(-1).tolist()
        self._last_routing_metadata.update({
            "mode": "eval_adaptive_routing",
            "rho": rho[0] if len(rho) == 1 else rho,
            "adaptive_state_path": self._adaptive_state_path,
            "adaptive_expert_ids": [int(expert) for expert in payload["expert_ids"]],
            "feature_version": payload["metadata"]["feature_version"],
        })
        context.forward_inputs["adaptive_routed"] = True

    # ------------------------------------------------------------------
    # Model and PEFT setup
    # ------------------------------------------------------------------

    def _validate_rank_budget(self) -> Tuple[int, int]:
        """Validate Prism's total-rank convention."""

        total_rank = int(getattr(self.config, "lora_r", 64))
        total_alpha = int(
            getattr(self.config, "lora_alpha", total_rank * 2)
        )

        if total_rank <= 0:
            raise ValueError(
                f"PureLoRA requires lora_r > 0, got {total_rank}"
            )
        if total_rank % self.task_num != 0:
            raise ValueError(
                f"PureLoRA total rank lora_r={total_rank} is not "
                f"divisible by task_num={self.task_num}. Prism assigns "
                f"an equal rank budget to every task expert."
            )
        if total_alpha <= 0:
            raise ValueError(
                f"PureLoRA requires lora_alpha > 0, got {total_alpha}"
            )

        return total_rank, total_alpha

    def _feature_router_enabled(self) -> bool:
        return False

    def _stage1_module_enabled(self) -> bool:
        return False

    def _purelora_method_label(self) -> str:
        if self.purelora_router in {
            "ranpac",
            "hcsoinn",
            "pras",
            "ddas",
            "proof",
            "tppt",
            "ptl",
        }:
            return f"purelora_{self.purelora_router}"
        return "purelora_hc" if self.purelora_hc_prototypes else "purelora"

    def _build_stage1_module_router(self, **kwargs):
        return None

    def _concat_modal_features(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if image_feat is None and text_feat is None:
            return None
        if image_feat is None:
            assert text_feat is not None
            zeros = torch.zeros_like(text_feat)
            return torch.cat([zeros, text_feat], dim=-1)
        if text_feat is None:
            zeros = torch.zeros_like(image_feat)
            return torch.cat([image_feat, zeros], dim=-1)
        # Align devices (e.g. ScienceQA historically reloaded text tower onto CPU).
        if image_feat.device != text_feat.device:
            text_feat = text_feat.to(device=image_feat.device, dtype=image_feat.dtype)
        n = min(int(image_feat.shape[0]), int(text_feat.shape[0]))
        return torch.cat([image_feat[:n], text_feat[:n]], dim=-1)

    def _compute_stage1_module_mixture(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        router = self._stage1_router
        if router is None:
            return self._one_hot_expert_mix(self.cur_task, device)

        if self.purelora_router == "pras":
            mix = router.mixture(image_feat, text_feat)
        elif self.purelora_router == "ddas":
            if _as_bool(getattr(self.config, "ddas_use_text", False)):
                concat = self._concat_modal_features(image_feat, text_feat)
                mix = self._router_logits_to_weights(
                    router.logits(concat), device
                )
            else:
                mix = self._router_logits_to_weights(
                    router.logits(image_feat), device
                )
        elif self.purelora_router == "proof":
            mix = self._router_logits_to_weights(
                router.logits(image_feat, text_feat), device
            )
        elif self.purelora_router == "tppt":
            mix = router.mixture(image_feat)
        elif self.purelora_router == "ptl":
            concat = self._concat_modal_features(image_feat, text_feat)
            mix = self._router_logits_to_weights(router.logits(concat), device)
        else:
            mix = self._one_hot_expert_mix(self.cur_task, device)

        mix = mix.to(device=device, dtype=torch.float32).reshape(-1)
        if mix.numel() < self.task_num:
            pad = torch.zeros(self.task_num - mix.numel(), device=device)
            mix = torch.cat([mix, pad], dim=0)
        mix = mix[: self.task_num]
        if float(mix.sum()) <= 0.0:
            mix = self._one_hot_expert_mix(self.cur_task, device)
        elif self.purelora_router_normalize_mixture:
            mix = mix / mix.sum().clamp_min(1e-8)
        if self.top1_expert_routing:
            top1 = torch.zeros_like(mix)
            top1[int(torch.argmax(mix).item())] = 1.0
            mix = top1
        self._last_classifier_routing = {
            "purelora_router": self.purelora_router,
            "mixture": [float(v) for v in mix.detach().cpu().tolist()],
        }
        return mix

    def _build_feature_router(self, **kwargs):
        return None

    def _find_target_modules(
        self,
        model: nn.Module,
    ) -> List[str]:
        return collect_peft_target_linear_suffixes(
            model,
            self.config,
        )

    def initialize_model(self, model: nn.Module) -> None:
        self._model_ref = model
        self._validate_rank_budget()

        for parameter in model.parameters():
            parameter.requires_grad_(False)

        self._ensure_prototypes_on_model(model)
        self._setup_purelora_peft(model)

        self._activate_task(
            model,
            self.cur_task,
            reapply_trainable_mask=True,
        )

    def _setup_purelora_peft(self, model: nn.Module) -> None:
        ensure_peft_extension_registered()

        from PEFT import get_peft_model
        from PEFT.tuners.custom.purelora import PureLoRAConfig

        total_rank, total_alpha = self._validate_rank_budget()
        target_modules = self._find_target_modules(model)

        peft_config = PureLoRAConfig(
            target_modules=target_modules,
            r=total_rank,
            lora_alpha=total_alpha,
            lora_dropout=float(
                getattr(self.config, "lora_dropout", 0.05)
            ),
            expert_num=self.task_num,
            cur_task=self.cur_task,
            bias="none",
            task_type="CAUSAL_LM",
            exclude_module_path_segments=(
                self.peft_exclude_module_path_segments
            ),
        )

        base_model = getattr(model, "_base_model", None)

        if base_model is not None:
            peft_model = get_peft_model(
                base_model,
                peft_config,
            )
            object.__setattr__(
                model,
                "_base_model",
                peft_model,
            )
            if hasattr(model, "_modules"):
                model._modules["_base_model"] = peft_model
        else:
            peft_model = get_peft_model(
                model,
                peft_config,
            )

        if hasattr(peft_model, "print_trainable_parameters"):
            peft_model.print_trainable_parameters()

    # ------------------------------------------------------------------
    # Prototype state
    # ------------------------------------------------------------------

    def _ensure_prototypes_on_model(
        self,
        model: nn.Module,
    ) -> None:
        device = next(model.parameters()).device

        if self.image_anchors is None:
            self.image_anchors = nn.ParameterList(
                [
                    nn.Parameter(
                        0.1
                        * torch.randn(
                            1,
                            self.feature_dim,
                            dtype=torch.float32,
                        ),
                        requires_grad=False,
                    )
                    for _ in range(self.task_num)
                ]
            ).to(device)

        if self.text_anchors is None:
            self.text_anchors = nn.ParameterList(
                [
                    nn.Parameter(
                        0.1
                        * torch.randn(
                            1,
                            self.feature_dim,
                            dtype=torch.float32,
                        ),
                        requires_grad=False,
                    )
                    for _ in range(self.task_num)
                ]
            ).to(device)

        if self.image_boundary is None:
            self.image_boundary = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.ones(1, dtype=torch.float32),
                        requires_grad=False,
                    )
                    for _ in range(self.task_num)
                ]
            ).to(device)

        if self.text_boundary is None:
            self.text_boundary = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.ones(1, dtype=torch.float32),
                        requires_grad=False,
                    )
                    for _ in range(self.task_num)
                ]
            ).to(device)

        if self._prototype_prior_image_anchors is None:
            self._prototype_prior_image_anchors = [
                value.detach().float().cpu().clone()
                for value in self.image_anchors
            ]
        if self._prototype_prior_text_anchors is None:
            self._prototype_prior_text_anchors = [
                value.detach().float().cpu().clone()
                for value in self.text_anchors
            ]

        if self._prototype_sync_base_image_anchors is None:
            self._prototype_sync_base_image_anchors = [
                value.detach().float().cpu().clone()
                for value in self.image_anchors
            ]
        if self._prototype_sync_base_text_anchors is None:
            self._prototype_sync_base_text_anchors = [
                value.detach().float().cpu().clone()
                for value in self.text_anchors
            ]
        if self._prototype_sync_base_image_boundaries is None:
            self._prototype_sync_base_image_boundaries = [
                value.detach().float().cpu().clone()
                for value in self.image_boundary
            ]
        if self._prototype_sync_base_text_boundaries is None:
            self._prototype_sync_base_text_boundaries = [
                value.detach().float().cpu().clone()
                for value in self.text_boundary
            ]
        if not self._prototype_synced_tasks:
            self._prototype_synced_tasks = set(range(self.task_num))

        self._move_prototypes_to_device(device)
        self.sync_anchors_to_model(model)

    def _move_prototypes_to_device(
        self,
        device: torch.device,
    ) -> None:
        for name in (
            "image_anchors",
            "text_anchors",
            "image_boundary",
            "text_boundary",
        ):
            value = getattr(self, name, None)
            if value is not None:
                value.to(device)

    def sync_anchors_to_model(
        self,
        model: nn.Module,
    ) -> None:
        model.image_anchors = self.image_anchors
        model.text_anchors = self.text_anchors
        model.image_boundary = self.image_boundary
        model.text_boundary = self.text_boundary
        model.task_num = self.task_num

    @staticmethod
    def _boundary_count(
        boundaries: Optional[nn.ParameterList],
        task_id: int,
    ) -> float:
        if boundaries is None:
            return 0.0

        return float(
            boundaries[task_id]
            .detach()
            .float()
            .reshape(-1)[0]
            .cpu()
            .item()
        )

    def _task_has_image_prototype(
        self,
        task_id: int,
    ) -> bool:
        # Boundaries start at one as in the original Prism routing code.
        return self._boundary_count(
            self.image_boundary,
            task_id,
        ) > 1.0

    def _task_has_text_prototype(
        self,
        task_id: int,
    ) -> bool:
        return self._boundary_count(
            self.text_boundary,
            task_id,
        ) > 1.0

    def _update_running_prototypes(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
        task_id: int,
    ) -> None:
        if self.image_anchors is None or self.text_anchors is None:
            raise RuntimeError(
                "PureLoRA prototypes were not initialized"
            )
        if self.image_boundary is None or self.text_boundary is None:
            raise RuntimeError(
                "PureLoRA prototype boundaries were not initialized"
            )

        task_id = int(task_id)
        self._prototype_dirty_tasks.add(task_id)
        self._prototypes_checkpoint_synced = False

        with torch.no_grad():
            if image_feat is not None:
                image_feat = image_feat.detach().float()
                if image_feat.dim() == 1:
                    image_feat = image_feat.unsqueeze(0)

                if image_feat.shape[-1] != self.feature_dim:
                    raise RuntimeError(
                        "PureLoRA image routing feature dimension "
                        f"{image_feat.shape[-1]} does not match "
                        f"configured feature_dim={self.feature_dim}"
                    )

                image_feat = image_feat.to(
                    device=self.image_anchors[task_id].device,
                    dtype=self.image_anchors[task_id].dtype,
                )

                batch_size = int(image_feat.shape[0])
                old_count = self.image_boundary[task_id].data.clone()
                new_count = old_count + batch_size

                updated = (
                    self.image_anchors[task_id].data * old_count
                    + image_feat.sum(dim=0, keepdim=True)
                ) / new_count

                self.image_anchors[task_id].data.copy_(updated)
                self.image_boundary[task_id].data.copy_(new_count)

            if text_feat is not None:
                text_feat = text_feat.detach().float()
                if text_feat.dim() == 1:
                    text_feat = text_feat.unsqueeze(0)

                if text_feat.shape[-1] != self.feature_dim:
                    raise RuntimeError(
                        "PureLoRA text routing feature dimension "
                        f"{text_feat.shape[-1]} does not match "
                        f"configured feature_dim={self.feature_dim}"
                    )

                text_feat = text_feat.to(
                    device=self.text_anchors[task_id].device,
                    dtype=self.text_anchors[task_id].dtype,
                )

                batch_size = int(text_feat.shape[0])
                old_count = self.text_boundary[task_id].data.clone()
                new_count = old_count + batch_size

                updated = (
                    self.text_anchors[task_id].data * old_count
                    + text_feat.sum(dim=0, keepdim=True)
                ) / new_count

                self.text_anchors[task_id].data.copy_(updated)
                self.text_boundary[task_id].data.copy_(new_count)

        if self._feature_router_enabled():
            if self._image_router is not None and image_feat is not None:
                self._image_router.update(
                    image_feat,
                    task_id,
                )
            if self._text_router is not None and text_feat is not None:
                self._text_router.update(
                    text_feat,
                    task_id,
                )

        self._append_purelora_hc_features(
            image_feat,
            text_feat,
            task_id,
        )

    def synchronize_prototypes_for_checkpoint(self) -> None:
        """Reduce local prototype statistics across distributed ranks.

        During DDP training, prototype updates are ordinary in-place tensor
        updates rather than gradients, so each rank otherwise keeps only its
        local running mean.  This method is called by the common checkpoint
        path on every rank before rank 0 writes ``purelora_state.pt``.

        The historical running-mean representation starts each task with a
        one-count random prior.  We remove that local prior, all-reduce the
        observed feature sums and counts, then add back one averaged prior.
        The operation is idempotent until another training batch updates a
        prototype.
        """

        if self._prototypes_checkpoint_synced:
            return
        dist = torch.distributed
        if not dist.is_available() or not dist.is_initialized():
            self._prototype_dirty_tasks.clear()
            self._prototypes_checkpoint_synced = True
            return
        if self.purelora_hc_prototypes:
            # HC state has its own feature-bank finalization path; ordinary
            # PureLoRA prototypes are the scope of this synchronization fix.
            self._prototypes_checkpoint_synced = True
            return
        if (
            self.image_anchors is None
            or self.text_anchors is None
            or self.image_boundary is None
            or self.text_boundary is None
            or self._prototype_prior_image_anchors is None
            or self._prototype_prior_text_anchors is None
            or self._prototype_sync_base_image_anchors is None
            or self._prototype_sync_base_text_anchors is None
            or self._prototype_sync_base_image_boundaries is None
            or self._prototype_sync_base_text_boundaries is None
        ):
            self._prototypes_checkpoint_synced = True
            return

        world_size = float(dist.get_world_size())
        device = self.image_anchors[0].device

        dirty_mask = torch.zeros(
            self.task_num,
            device=device,
            dtype=torch.float32,
        )
        for task_id in self._prototype_dirty_tasks:
            if 0 <= int(task_id) < self.task_num:
                dirty_mask[int(task_id)] = 1.0
        dist.all_reduce(dirty_mask, op=dist.ReduceOp.MAX)

        if not bool(torch.any(dirty_mask > 0.0).item()):
            self._prototypes_checkpoint_synced = True
            return

        for anchors, boundaries, base_anchors, base_boundaries in (
            (
                self.image_anchors,
                self.image_boundary,
                self._prototype_sync_base_image_anchors,
                self._prototype_sync_base_image_boundaries,
            ),
            (
                self.text_anchors,
                self.text_boundary,
                self._prototype_sync_base_text_anchors,
                self._prototype_sync_base_text_boundaries,
            ),
        ):
            current = torch.stack(
                [value.detach().to(device=device, dtype=torch.float32).reshape(-1) for value in anchors],
                dim=0,
            )
            counts = torch.stack(
                [value.detach().to(device=device, dtype=torch.float32).reshape(-1)[0] for value in boundaries],
                dim=0,
            )
            base = torch.stack(
                [value.to(device=device, dtype=torch.float32).reshape(-1) for value in base_anchors],
                dim=0,
            )
            base_count = torch.stack(
                [value.to(device=device, dtype=torch.float32).reshape(-1)[0] for value in base_boundaries],
                dim=0,
            )

            # Only reduce observations accumulated after the previous global
            # save.  This prevents already-global task statistics from being
            # counted once per rank on every later task checkpoint.
            local_count = (counts - base_count).clamp_min(0.0) * dirty_mask
            local_sum = (
                current * counts.unsqueeze(1)
                - base * base_count.unsqueeze(1)
            ) * dirty_mask.unsqueeze(1)
            base_mean = base.clone()
            dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_count, op=dist.ReduceOp.SUM)
            dist.all_reduce(base_mean, op=dist.ReduceOp.SUM)
            base_mean /= world_size

            global_count = local_count + base_count
            global_mean = (
                local_sum + base_mean * base_count.unsqueeze(1)
            ) / global_count.unsqueeze(1).clamp_min(1.0)
            for task_id, value in enumerate(anchors):
                if dirty_mask[task_id] <= 0.0:
                    continue
                value.data.copy_(
                    global_mean[task_id].reshape_as(value).to(dtype=value.dtype)
                )
                boundaries[task_id].data.fill_(
                    float(global_count[task_id].item())
                )
                base_anchors[task_id] = (
                    global_mean[task_id]
                    .reshape_as(value)
                    .detach()
                    .float()
                    .cpu()
                    .clone()
                )
                base_boundaries[task_id] = torch.full(
                    tuple(boundaries[task_id].shape),
                    float(global_count[task_id].item()),
                    dtype=torch.float32,
                )
                self._prototype_synced_tasks.add(task_id)

        self._prototype_dirty_tasks.clear()
        self._prototypes_checkpoint_synced = True

    # ------------------------------------------------------------------
    # Hierarchical-clustering prototype lifecycle
    # ------------------------------------------------------------------

    def _append_purelora_hc_feature_chunk(
        self,
        storage: Dict[int, List[torch.Tensor]],
        task_id: int,
        feature: Optional[torch.Tensor],
    ) -> None:
        if not self.purelora_hc_prototypes or feature is None:
            return

        task_id = int(task_id)

        if task_id in self._purelora_hc_finalized_tasks:
            return

        seen = int(
            self._purelora_hc_seen_samples.get(task_id, 0)
        )
        remaining = (
            int(self.purelora_hc_max_samples) - seen
        )

        if remaining <= 0:
            return

        chunk = feature.detach().to(
            device="cpu",
            dtype=torch.float32,
        )

        if chunk.dim() == 1:
            chunk = chunk.unsqueeze(0)

        if int(chunk.shape[-1]) != self.feature_dim:
            raise RuntimeError(
                "PureLoRA-HC feature dimension mismatch: "
                f"received {int(chunk.shape[-1])}, "
                f"expected {self.feature_dim}"
            )

        chunk = chunk[:remaining]

        if chunk.numel() > 0:
            storage.setdefault(task_id, []).append(
                chunk.contiguous()
            )

    def _append_purelora_hc_features(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
        task_id: int,
    ) -> None:
        if not self.purelora_hc_prototypes:
            return

        task_id = int(task_id)

        self._append_purelora_hc_feature_chunk(
            self._purelora_hc_image_features,
            task_id,
            image_feat,
        )
        self._append_purelora_hc_feature_chunk(
            self._purelora_hc_text_features,
            task_id,
            text_feat,
        )

        counts: List[int] = []

        if task_id in self._purelora_hc_image_features:
            counts.append(
                sum(
                    int(value.shape[0])
                    for value in self._purelora_hc_image_features[
                        task_id
                    ]
                )
            )

        if task_id in self._purelora_hc_text_features:
            counts.append(
                sum(
                    int(value.shape[0])
                    for value in self._purelora_hc_text_features[
                        task_id
                    ]
                )
            )

        if counts:
            self._purelora_hc_seen_samples[task_id] = min(
                max(counts),
                int(self.purelora_hc_max_samples),
            )

    @staticmethod
    def _purelora_hc_agglomerative_labels(
        values: np.ndarray,
        cluster_num: int,
    ) -> np.ndarray:
        from sklearn.cluster import AgglomerativeClustering

        try:
            clusterer = AgglomerativeClustering(
                n_clusters=int(cluster_num),
                metric="cosine",
                linkage="average",
            )
        except TypeError:
            clusterer = AgglomerativeClustering(
                n_clusters=int(cluster_num),
                affinity="cosine",
                linkage="average",
            )

        return np.asarray(
            clusterer.fit_predict(values),
            dtype=np.int64,
        )

    @staticmethod
    def _purelora_hc_centroids_from_labels(
        features: torch.Tensor,
        labels: np.ndarray,
        cluster_num: int,
    ) -> torch.Tensor:
        labels_tensor = torch.from_numpy(
            np.asarray(labels, dtype=np.int64)
        )

        outputs: List[torch.Tensor] = []

        for cluster_id in range(int(cluster_num)):
            mask = labels_tensor == cluster_id

            if bool(mask.any()):
                outputs.append(
                    features[mask].mean(dim=0)
                )

        if not outputs:
            return features[:1].contiguous()

        return torch.stack(
            outputs,
            dim=0,
        ).to(dtype=torch.float32).contiguous()

    def _cluster_purelora_feature_tensor(
        self,
        features: torch.Tensor,
        target_num: int,
    ) -> torch.Tensor:
        features = features.detach().to(
            device="cpu",
            dtype=torch.float32,
        )

        if features.dim() == 1:
            features = features.unsqueeze(0)

        if features.numel() == 0:
            raise ValueError(
                "Cannot cluster an empty PureLoRA-HC tensor"
            )

        sample_num = int(features.shape[0])
        cluster_num = max(
            1,
            min(int(target_num), sample_num),
        )

        if sample_num <= cluster_num:
            return features.contiguous()

        normalized = F.normalize(
            features,
            dim=1,
        ).numpy()

        try:
            if (
                sample_num
                <= int(self.purelora_hc_agglomerative_limit)
            ):
                labels = (
                    self._purelora_hc_agglomerative_labels(
                        normalized,
                        cluster_num,
                    )
                )
                return (
                    self._purelora_hc_centroids_from_labels(
                        features,
                        labels,
                        cluster_num,
                    )
                )

            from sklearn.cluster import MiniBatchKMeans

            microcluster_num = min(
                sample_num,
                max(
                    cluster_num,
                    int(self.purelora_hc_microclusters),
                ),
            )

            kmeans = MiniBatchKMeans(
                n_clusters=microcluster_num,
                batch_size=min(2048, sample_num),
                n_init=3,
                random_state=20260710,
                reassignment_ratio=0.0,
            )

            micro_labels = np.asarray(
                kmeans.fit_predict(normalized),
                dtype=np.int64,
            )

            counts = np.bincount(
                micro_labels,
                minlength=microcluster_num,
            ).astype(np.float64)

            keep = counts > 0
            micro_centers = np.asarray(
                kmeans.cluster_centers_[keep],
                dtype=np.float32,
            )
            micro_counts = counts[keep].astype(
                np.float32
            )

            if micro_centers.shape[0] <= cluster_num:
                labels = np.arange(
                    micro_centers.shape[0],
                    dtype=np.int64,
                )
            else:
                norms = np.linalg.norm(
                    micro_centers,
                    axis=1,
                    keepdims=True,
                )
                labels = (
                    self._purelora_hc_agglomerative_labels(
                        micro_centers
                        / np.maximum(norms, 1e-8),
                        cluster_num,
                    )
                )

            centers_tensor = torch.from_numpy(
                micro_centers
            )
            counts_tensor = torch.from_numpy(
                micro_counts
            ).unsqueeze(1)

            outputs: List[torch.Tensor] = []

            for cluster_id in range(
                int(labels.max()) + 1
            ):
                mask = labels == cluster_id

                if not np.any(mask):
                    continue

                values = centers_tensor[mask]
                weights = counts_tensor[mask]

                outputs.append(
                    (values * weights).sum(dim=0)
                    / weights.sum().clamp_min(1e-6)
                )

            if outputs:
                return torch.stack(
                    outputs,
                    dim=0,
                ).to(dtype=torch.float32).contiguous()

        except Exception as error:
            print(
                "[PureLoRA-HC] clustering fallback: "
                f"{type(error).__name__}: {error}",
                flush=True,
            )

        step = max(
            1,
            math.floor(sample_num / cluster_num),
        )
        indices = torch.arange(
            0,
            sample_num,
            step,
            dtype=torch.long,
        )[:cluster_num]

        return features.index_select(
            0,
            indices,
        ).contiguous()

    @staticmethod
    def _update_purelora_anchor_mean(
        anchors: nn.ParameterList,
        task_id: int,
        prototypes: torch.Tensor,
    ) -> None:
        if prototypes.numel() == 0:
            return

        mean = prototypes.mean(
            dim=0,
            keepdim=True,
        )

        anchors[task_id].data.copy_(
            mean.to(
                device=anchors[task_id].device,
                dtype=anchors[task_id].dtype,
            )
        )

    def finalize_task_prototypes(
        self,
        model: Optional[nn.Module],
        task_id: int,
    ) -> None:
        if self._feature_router_enabled():
            if self._image_router is not None:
                self._image_router.finalize_task(int(task_id))
            if self._text_router is not None:
                self._text_router.finalize_task(int(task_id))

        if not self.purelora_hc_prototypes:
            return

        task_id = int(task_id)

        if task_id in self._purelora_hc_finalized_tasks:
            return

        if self.image_anchors is None or self.text_anchors is None:
            return

        changed = False

        if (
            task_id in self._purelora_hc_image_features
            and self._purelora_hc_image_features[task_id]
        ):
            features = torch.cat(
                self._purelora_hc_image_features.pop(
                    task_id
                ),
                dim=0,
            )
            prototypes = (
                self._cluster_purelora_feature_tensor(
                    features,
                    self.purelora_hc_num_prototypes,
                )
            )

            self._purelora_hc_image_anchors[task_id] = (
                prototypes.detach().cpu().contiguous()
            )
            self._update_purelora_anchor_mean(
                self.image_anchors,
                task_id,
                prototypes,
            )

            if self.image_boundary is not None:
                self.image_boundary[task_id].data.copy_(
                    torch.tensor(
                        [features.shape[0]],
                        device=(
                            self.image_boundary[task_id].device
                        ),
                        dtype=(
                            self.image_boundary[task_id].dtype
                        ),
                    )
                )

            changed = True

        if (
            task_id in self._purelora_hc_text_features
            and self._purelora_hc_text_features[task_id]
        ):
            features = torch.cat(
                self._purelora_hc_text_features.pop(
                    task_id
                ),
                dim=0,
            )
            prototypes = (
                self._cluster_purelora_feature_tensor(
                    features,
                    self.purelora_hc_num_prototypes,
                )
            )

            self._purelora_hc_text_anchors[task_id] = (
                prototypes.detach().cpu().contiguous()
            )
            self._update_purelora_anchor_mean(
                self.text_anchors,
                task_id,
                prototypes,
            )

            if self.text_boundary is not None:
                self.text_boundary[task_id].data.copy_(
                    torch.tensor(
                        [features.shape[0]],
                        device=(
                            self.text_boundary[task_id].device
                        ),
                        dtype=(
                            self.text_boundary[task_id].dtype
                        ),
                    )
                )

            changed = True

        if changed:
            self._purelora_hc_finalized_tasks.add(task_id)

            if model is not None:
                self.sync_anchors_to_model(model)

            image_num = int(
                self._purelora_hc_image_anchors.get(
                    task_id,
                    self.image_anchors[task_id],
                ).shape[0]
            )
            text_num = int(
                self._purelora_hc_text_anchors.get(
                    task_id,
                    self.text_anchors[task_id],
                ).shape[0]
            )

            print(
                f"[PureLoRA-HC] task {task_id}: "
                f"finalized image prototypes={image_num}, "
                f"text prototypes={text_num}",
                flush=True,
            )

    def _purelora_image_anchor_for_task(
        self,
        task_id: int,
    ) -> torch.Tensor:
        if (
            self.purelora_hc_prototypes
            and task_id
            in self._purelora_hc_image_anchors
        ):
            return self._purelora_hc_image_anchors[
                task_id
            ]

        return self.image_anchors[task_id]

    def _purelora_text_anchor_for_task(
        self,
        task_id: int,
    ) -> torch.Tensor:
        if (
            self.purelora_hc_prototypes
            and task_id
            in self._purelora_hc_text_anchors
        ):
            return self._purelora_hc_text_anchors[
                task_id
            ]

        return self.text_anchors[task_id]

    # ------------------------------------------------------------------
    # Routing feature extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _unwrap_tower(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return value[0] if value else None
        return value

    def _clip_tokenizer_and_text_tower(
        self,
        model: nn.Module,
    ) -> Tuple[Optional[Any], Optional[Any]]:
        roots: List[Any] = [model]

        base = getattr(model, "_base_model", None)
        if base is not None:
            roots.append(base)

            inner_base = getattr(base, "base_model", None)
            if inner_base is not None:
                roots.append(inner_base)

            inner_model = getattr(base, "model", None)
            if inner_model is not None:
                roots.append(inner_model)

                nested = getattr(inner_model, "model", None)
                if nested is not None:
                    roots.append(nested)

        clip_tokenizer = None
        text_tower = None

        for root in roots:
            if root is None:
                continue

            if clip_tokenizer is None:
                clip_tokenizer = getattr(
                    root,
                    "clip_tokenizer",
                    None,
                )

            if text_tower is None:
                text_tower = self._unwrap_tower(
                    getattr(root, "text_tower", None)
                )

            if text_tower is None:
                getter = getattr(root, "get_text_tower", None)
                if callable(getter):
                    text_tower = self._unwrap_tower(getter())

        return clip_tokenizer, text_tower

    @staticmethod
    def _main_tokenizer(model: nn.Module) -> Optional[Any]:
        roots = [
            model,
            getattr(model, "_base_model", None),
        ]

        base = getattr(model, "_base_model", None)
        if base is not None:
            roots.extend(
                [
                    getattr(base, "base_model", None),
                    getattr(base, "model", None),
                ]
            )

        for root in roots:
            tokenizer = getattr(root, "tokenizer", None)
            if tokenizer is not None:
                return tokenizer

        return None

    def _extract_routing_features(
        self,
        model: nn.Module,
        images: Any,
        input_ids: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        device = next(model.parameters()).device

        image_feat: Optional[torch.Tensor] = None
        text_feat: Optional[torch.Tensor] = None

        if images is not None:
            try:
                image_feat = extract_routing_image_features(
                    model,
                    images,
                )
            except RuntimeError:
                image_feat = None

        clip_tokenizer, text_tower = (
            self._clip_tokenizer_and_text_tower(model)
        )

        if (
            input_ids is not None
            and clip_tokenizer is not None
            and text_tower is not None
        ):
            main_tokenizer = self._main_tokenizer(model)
            decode_tokenizer = (
                main_tokenizer or clip_tokenizer
            )

            pad_token_id = getattr(
                decode_tokenizer,
                "pad_token_id",
                None,
            )
            if pad_token_id is None:
                pad_token_id = 0

            input_np = input_ids.detach().cpu().numpy()
            input_pad = np.where(
                input_np != -200,
                input_np,
                pad_token_id,
            )

            decoded = decode_tokenizer.batch_decode(
                input_pad,
                skip_special_tokens=True,
            )
            decoded_hidden = [
                "\n".join(text.split("\n")[1:])
                for text in decoded
            ]
            decoded_clip = [
                text.split(" ASSISTANT")[0]
                for text in decoded_hidden
            ]

            clip_inputs = clip_tokenizer(
                decoded_clip,
                padding="longest",
                max_length=77,
                truncation=True,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                text_feat = text_tower(clip_inputs)
                if isinstance(text_feat, tuple):
                    text_feat = text_feat[0]

        if image_feat is not None and image_feat.dim() == 1:
            image_feat = image_feat.unsqueeze(0)

        if text_feat is not None and text_feat.dim() == 1:
            text_feat = text_feat.unsqueeze(0)

        return image_feat, text_feat

    # ------------------------------------------------------------------
    # Expert routing
    # ------------------------------------------------------------------

    def _sync_peft_config(
        self,
        model: nn.Module,
        task_id: int,
    ) -> None:
        roots = [model]

        base_model = getattr(model, "_base_model", None)
        if base_model is not None:
            roots.append(base_model)

        for root in roots:
            peft_config = getattr(root, "peft_config", None)

            if isinstance(peft_config, dict):
                configs = peft_config.values()
            elif peft_config is None:
                configs = ()
            else:
                configs = (peft_config,)

            for adapter_config in configs:
                if hasattr(adapter_config, "cur_task"):
                    adapter_config.cur_task = int(task_id)
                if hasattr(adapter_config, "expert_num"):
                    adapter_config.expert_num = int(self.task_num)

    def _set_expert_mix(
        self,
        model: nn.Module,
        weights: torch.Tensor,
        *,
        detach: bool = True,
        cache_for_forward: bool = False,
    ) -> None:
        from PEFT.tuners.custom.purelora import (
            set_purelora_routing_weights,
        )

        set_purelora_routing_weights(
            _unwrap_peft_root(model),
            weights,
            detach=detach,
            cache_for_forward=cache_for_forward,
        )

    def _set_fixed_layerwise_mix(self, model: nn.Module, device: torch.device) -> None:
        """Write a prefix-matched fixed gate to each PureLoRA layer."""

        if not self.fixed_layerwise_weights:
            return
        from PEFT.tuners.custom.purelora import PureLoRALinear

        gates = self.fixed_layerwise_weights
        default = gates.get("default") or self._one_hot_expert_mix(self.cur_task, device).tolist()
        root = _unwrap_peft_root(model)
        for name, module in root.named_modules():
            if not isinstance(module, PureLoRALinear):
                continue
            matches = [
                (prefix, values)
                for prefix, values in gates.items()
                if prefix != "default" and (name == prefix or name.startswith(prefix + "."))
            ]
            values = max(matches, key=lambda item: len(item[0]))[1] if matches else default
            vector = torch.tensor(values, device=device, dtype=torch.float32).reshape(-1)
            target_len = int(getattr(module, "expert_num", vector.numel()))
            if vector.numel() != target_len:
                raise ValueError(
                    f"layerwise gate for {name!r} has {vector.numel()} entries; expected {target_len}"
                )
            module.router = (vector / vector.sum().clamp_min(1e-8)).to(
                device=next(module.parameters()).device,
                dtype=torch.float32,
            )

    def _one_hot_expert_mix(
        self,
        task_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        task_id = max(
            0,
            min(int(task_id), self.task_num - 1),
        )

        weights = torch.zeros(
            self.task_num,
            device=device,
            dtype=torch.float32,
        )
        weights[task_id] = 1.0
        return weights

    def _activate_task(
        self,
        model: nn.Module,
        task_id: int,
        *,
        reapply_trainable_mask: bool,
    ) -> None:
        task_id = int(task_id)

        if not 0 <= task_id < self.task_num:
            raise ValueError(
                f"PureLoRA task_id={task_id} is outside "
                f"[0, {self.task_num - 1}]"
            )

        from PEFT.tuners.custom.purelora import (
            apply_purelora_expert_trainable_mask,
            sync_purelora_cur_task,
        )

        self.cur_task = task_id
        setattr(self.config, "cur_task", task_id)

        root = _unwrap_peft_root(model)

        self._sync_peft_config(model, task_id)
        sync_purelora_cur_task(root, task_id)

        if reapply_trainable_mask:
            apply_purelora_expert_trainable_mask(
                root,
                cur_task=task_id,
                adapter_name="default",
            )

        device = next(model.parameters()).device
        self._set_expert_mix(
            model,
            self._one_hot_expert_mix(
                task_id,
                device,
            ),
        )
        self._active_train_task = task_id

    def _compute_prototype_mixture(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        if self.image_anchors is None or self.text_anchors is None:
            return self._one_hot_expert_mix(
                self.cur_task,
                device,
            )

        scores = torch.full(
            (self.task_num,),
            -torch.inf,
            device=device,
            dtype=torch.float32,
        )

        for task_id in range(self.task_num):
            weighted_score = torch.zeros(
                (),
                device=device,
                dtype=torch.float32,
            )
            active_weight = 0.0

            if (
                image_feat is not None
                and self._task_has_image_prototype(task_id)
            ):
                image_values = image_feat.to(
                    device=device,
                    dtype=torch.float32,
                )
                image_anchor = (
                    self._purelora_image_anchor_for_task(
                        task_id
                    )
                    .detach()
                    .to(
                        device=device,
                        dtype=torch.float32,
                    )
                )

                image_similarity = F.cosine_similarity(
                    image_values.unsqueeze(1),
                    image_anchor.unsqueeze(0),
                    dim=-1,
                ).max()

                weighted_score = (
                    weighted_score
                    + self.purelora_image_weight
                    * image_similarity
                )
                active_weight += self.purelora_image_weight

            if (
                text_feat is not None
                and self._task_has_text_prototype(task_id)
            ):
                text_values = text_feat.to(
                    device=device,
                    dtype=torch.float32,
                )
                text_anchor = (
                    self._purelora_text_anchor_for_task(
                        task_id
                    )
                    .detach()
                    .to(
                        device=device,
                        dtype=torch.float32,
                    )
                )

                text_similarity = F.cosine_similarity(
                    text_values.unsqueeze(1),
                    text_anchor.unsqueeze(0),
                    dim=-1,
                ).max()

                weighted_score = (
                    weighted_score
                    + self.purelora_text_weight
                    * text_similarity
                )
                active_weight += self.purelora_text_weight

            if active_weight > 0:
                scores[task_id] = (
                    weighted_score / active_weight
                )

        valid = torch.isfinite(scores)

        if not bool(valid.any()):
            return self._one_hot_expert_mix(
                self.cur_task,
                device,
            )

        if int(valid.sum().item()) == 1:
            result = torch.zeros_like(scores)
            only_task = int(
                torch.nonzero(
                    valid,
                    as_tuple=False,
                )[0].item()
            )
            result[only_task] = 1.0
            return result

        scaled_scores = scores.clone()
        scaled_scores[~valid] = -torch.inf

        native_weights = F.softmax(
            scaled_scores * self.mixture_logit_scale,
            dim=0,
        )
        weights = native_weights
        if (
            not self.top1_expert_routing
            and self.purelora_power_alpha != 1.0
        ):
            self._last_power_prior = native_weights.detach().float().cpu()
            weights = F.softmax(
                scaled_scores
                * self.mixture_logit_scale
                * self.purelora_power_alpha,
                dim=0,
            )
            self._power_applied_in_router = True

        if self.top1_expert_routing:
            top1 = torch.zeros_like(weights)
            top1[int(torch.argmax(weights).item())] = 1.0
            weights = top1

        return weights

    def _router_logits_to_scores(
        self,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        scores = logits.detach().float().reshape(-1)
        if scores.numel() < self.task_num:
            scores = F.pad(
                scores,
                (0, self.task_num - scores.numel()),
                value=-1e9,
            )
        return scores[: self.task_num].to(dtype=torch.float32)

    def _router_logits_to_weights(
        self,
        logits: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        scores = self._router_logits_to_scores(logits)
        valid = torch.isfinite(scores) & (scores > -1e8)
        out = torch.zeros(
            self.task_num,
            dtype=torch.float32,
            device=device,
        )
        if not bool(valid.any()):
            return out
        if int(valid.sum().item()) == 1:
            out[int(torch.nonzero(valid, as_tuple=False)[0].item())] = 1.0
            return out
        masked = scores.to(device=device)
        masked = masked.clone()
        masked[~valid.to(device=device)] = -torch.inf
        temp = max(
            float(self.purelora_router_temperature),
            1e-8,
        )
        return F.softmax(
            masked / temp,
            dim=0,
        ).to(device=device, dtype=torch.float32)

    def _compute_classifier_mixture(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        image_weights = torch.zeros(
            self.task_num,
            dtype=torch.float32,
            device=device,
        )
        text_weights = torch.zeros(
            self.task_num,
            dtype=torch.float32,
            device=device,
        )
        image_logits: Optional[torch.Tensor] = None
        text_logits: Optional[torch.Tensor] = None

        if self._image_router is not None and image_feat is not None:
            image_logits = self._image_router.logits(image_feat)
            image_weights = self._router_logits_to_weights(
                image_logits,
                device,
            )
        if self._text_router is not None and text_feat is not None:
            text_logits = self._text_router.logits(text_feat)
            text_weights = self._router_logits_to_weights(
                text_logits,
                device,
            )

        if (
            self.purelora_router_fusion == "logit"
            and (image_logits is not None or text_logits is not None)
        ):
            scores = torch.zeros(
                self.task_num,
                dtype=torch.float32,
                device=device,
            )
            active = torch.zeros(
                self.task_num,
                dtype=torch.float32,
                device=device,
            )

            if (
                image_logits is not None
                and self.purelora_router_image_weight > 0
            ):
                image_scores = self._router_logits_to_scores(
                    image_logits,
                ).to(device=device)
                valid = torch.isfinite(image_scores) & (
                    image_scores > -1e8
                )
                scores[valid] += (
                    float(self.purelora_router_image_weight)
                    * image_scores[valid]
                )
                active[valid] += float(
                    self.purelora_router_image_weight
                )

            if (
                text_logits is not None
                and self.purelora_router_text_weight > 0
            ):
                text_scores = self._router_logits_to_scores(
                    text_logits,
                ).to(device=device)
                valid = torch.isfinite(text_scores) & (
                    text_scores > -1e8
                )
                scores[valid] += (
                    float(self.purelora_router_text_weight)
                    * text_scores[valid]
                )
                active[valid] += float(
                    self.purelora_router_text_weight
                )

            fused_logits = torch.full(
                (self.task_num,),
                -1e9,
                dtype=torch.float32,
                device=device,
            )
            valid = active > 0
            fused_logits[valid] = scores[valid] / active[valid].clamp_min(
                1e-8
            )
            mix = self._router_logits_to_weights(
                fused_logits.detach().cpu(),
                device,
            )
        else:
            mix = (
                float(self.purelora_router_image_weight)
                * image_weights
                + float(self.purelora_router_text_weight)
                * text_weights
            )

        if float(mix.sum().item()) <= 0.0:
            if float(text_weights.sum().item()) > 0.0:
                mix = text_weights
            elif float(image_weights.sum().item()) > 0.0:
                mix = image_weights
            else:
                mix = self._one_hot_expert_mix(
                    self.cur_task,
                    device,
                )

        if (
            self.purelora_router_normalize_mixture
            and float(mix.sum().item()) > 0.0
        ):
            mix = mix / mix.sum().clamp_min(1e-8)

        if self.top1_expert_routing:
            top1 = torch.zeros_like(mix)
            top1[int(torch.argmax(mix).item())] = 1.0
            mix = top1

        self._last_classifier_routing = {
            "purelora_router": self.purelora_router,
            "purelora_router_image_weight": float(
                self.purelora_router_image_weight
            ),
            "purelora_router_text_weight": float(
                self.purelora_router_text_weight
            ),
            "purelora_router_temperature": float(
                self.purelora_router_temperature
            ),
            "purelora_router_fusion": self.purelora_router_fusion,
            "purelora_router_normalize_mixture": bool(
                self.purelora_router_normalize_mixture
            ),
            "image_mask_signal": [
                float(value)
                for value in image_weights[: self.task_num]
                .detach()
                .cpu()
                .tolist()
            ],
            "text_mask_signal": [
                float(value)
                for value in text_weights[: self.task_num]
                .detach()
                .cpu()
                .tolist()
            ],
        }
        return mix

    @staticmethod
    def _resolve_eval_task_id(
        model: nn.Module,
        context: CLContext,
    ) -> Optional[int]:
        task_id = getattr(context, "task_id", None)

        if task_id is None:
            task_id = getattr(
                model,
                "current_task_id",
                None,
            )

        if task_id is None:
            return None

        return int(task_id)

    # ------------------------------------------------------------------
    # Routing statistics
    # ------------------------------------------------------------------

    def reset_routing_match_stats(
        self,
        *,
        eval_task_id: Optional[int] = None,
    ) -> None:
        self._routing_match_correct = 0
        self._routing_match_total = 0
        self._routing_mask_sum = [
            0.0 for _ in range(self.task_num)
        ]
        self._routing_eval_task_id = eval_task_id
        self._last_routing_metadata = None
        self._last_classifier_routing = None
        self._last_power_prior = None

    def _record_eval_routing(
        self,
        weights: torch.Tensor,
        eval_task_id: Optional[int],
        batch_size: int,
        routing_source: str,
    ) -> None:
        values = weights.detach().float().cpu().reshape(-1)

        if values.numel() < self.task_num:
            values = F.pad(
                values,
                (0, self.task_num - values.numel()),
            )
        values = values[: self.task_num]

        predicted = int(torch.argmax(values).item())
        count = max(int(batch_size), 1)

        self._routing_match_total += count

        if (
            eval_task_id is not None
            and predicted == int(eval_task_id)
        ):
            self._routing_match_correct += count

        for task_id, value in enumerate(values.tolist()):
            self._routing_mask_sum[task_id] += (
                float(value) * count
            )

        self._last_routing_metadata = {
            "method": self._purelora_method_label(),
            "mode": (
                f"eval_{self.purelora_router}_routing"
                if (
                    self._feature_router_enabled()
                    or self._stage1_module_enabled()
                )
                else
                "eval_hc_prototype_routing"
                if self.purelora_hc_prototypes
                else "eval_prototype_routing"
            ),
            "routing_source": routing_source,
            "eval_task_id": eval_task_id,
            "predicted_task_id": predicted,
            "predicted_expert_id": predicted,
            "mask_signal": [
                float(value)
                for value in values.tolist()
            ],
            "top1_expert_routing": bool(
                self.top1_expert_routing
            ),
            "oracle_expert_routing": bool(
                self.oracle_expert_routing
            ),
            "purelora_power_alpha": float(
                self.purelora_power_alpha
            ),
        }
        if self._last_power_prior is not None:
            self._last_routing_metadata["power_prior"] = [
                float(value)
                for value in self._last_power_prior.reshape(-1)[
                    : self.task_num
                ].tolist()
            ]
        if (
            (
                self._feature_router_enabled()
                or self._stage1_module_enabled()
            )
            and routing_source != "oracle"
            and self._last_classifier_routing
        ):
            self._last_routing_metadata.update(
                self._last_classifier_routing
            )

    def get_routing_match_stats(self) -> Dict[str, Any]:
        total = int(self._routing_match_total)
        correct = int(self._routing_match_correct)

        average_mask_signal = (
            [
                value / total
                for value in self._routing_mask_sum
            ]
            if total
            else [
                0.0 for _ in range(self.task_num)
            ]
        )
        predicted_task_id = (
            int(max(range(len(average_mask_signal)), key=average_mask_signal.__getitem__))
            if average_mask_signal
            else None
        )
        top1_lora_weight = (
            float(average_mask_signal[predicted_task_id])
            if predicted_task_id is not None
            else None
        )
        gt_lora_weight = (
            float(average_mask_signal[int(self._routing_eval_task_id)])
            if self._routing_eval_task_id is not None
            and 0 <= int(self._routing_eval_task_id) < len(average_mask_signal)
            else None
        )

        return {
            "method": self._purelora_method_label(),
            "eval_task_id": self._routing_eval_task_id,
            "match_definition": (
                "oracle expert routing"
                if self.oracle_expert_routing
                else "argmax(mask_signal) == eval_task_id"
            ),
            "correct": correct,
            "total": total,
            "accuracy": (
                correct / total
                if total
                else None
            ),
            "predicted_task_id": predicted_task_id,
            "top1_lora_weight": top1_lora_weight,
            "gt_lora_weight": gt_lora_weight,
            "purelora_power_alpha": float(
                self.purelora_power_alpha
            ),
            "mask_signal": average_mask_signal,
            "average_mask_signal": average_mask_signal,
        }

    def get_batch_routing_metadata(
        self,
        batch_size: int,
    ) -> List[Dict[str, Any]]:
        if self.adaptive_routing_enabled and self._adaptive_batch_metadata is not None:
            if len(self._adaptive_batch_metadata) != int(batch_size):
                raise ValueError("Adaptive routing metadata does not match the inference batch")
            return [dict(item) for item in self._adaptive_batch_metadata]
        metadata = dict(
            self._last_routing_metadata or {}
        )
        return [
            dict(metadata)
            for _ in range(max(int(batch_size), 1))
        ]

    # ------------------------------------------------------------------
    # CL lifecycle
    # ------------------------------------------------------------------

    def prepare_for_new_task(
        self,
        model: nn.Module,
        task_id: int,
    ) -> Dict[str, int]:
        self._activate_task(
            model,
            task_id,
            reapply_trainable_mask=True,
        )

        return {
            "task_id": int(task_id),
            "task_num": int(self.task_num),
        }

    def on_input_prep(
        self,
        model: nn.Module,
        args: tuple,
        kwargs: dict,
        context: CLContext,
    ) -> None:
        input_ids = kwargs.get("input_ids", None)
        if input_ids is None and args:
            input_ids = args[0]

        images = kwargs.get("images", None)

        if not model.training and self.adaptive_routing_enabled:
            self._route_adaptive(model, input_ids, images, context)
            return

        if model.training:
            context_task = getattr(
                context,
                "task_id",
                None,
            )
            task_id = (
                self.cur_task
                if context_task is None
                else int(context_task)
            )

            self._activate_task(
                model,
                task_id,
                reapply_trainable_mask=(
                    self._active_train_task != task_id
                ),
            )

            image_feat, text_feat = (
                self._extract_routing_features(
                    model,
                    images,
                    input_ids,
                )
            )

            if image_feat is not None or text_feat is not None:
                self._update_running_prototypes(
                    image_feat,
                    text_feat,
                    task_id,
                )
                self.sync_anchors_to_model(model)
            elif not self._warned_missing_features:
                print(
                    "[PureLoRA] warning: no image/text routing "
                    "features were available; prototype update skipped.",
                    flush=True,
                )
                self._warned_missing_features = True

            return

        device = next(model.parameters()).device
        self._last_power_prior = None
        self._power_applied_in_router = False
        eval_task_id = self._resolve_eval_task_id(
            model,
            context,
        )

        if self.fixed_expert_weights is not None:
            weights = torch.tensor(
                self.fixed_expert_weights,
                device=device,
                dtype=torch.float32,
            )
            routing_source = "tfp_math_interference_fixed"
        elif self.fixed_layerwise_weights is not None:
            # The default gate is used for routing logs; each selected module
            # receives its own vector below.
            default = self.fixed_layerwise_weights.get("default")
            weights = torch.tensor(
                default or self._one_hot_expert_mix(self.cur_task, device).tolist(),
                device=device,
                dtype=torch.float32,
            )
            routing_source = "tfp_math_interference_layerwise_fixed"
        elif (
            self.oracle_expert_routing
            and eval_task_id is not None
            and 0 <= eval_task_id < self.task_num
        ):
            weights = self._one_hot_expert_mix(
                eval_task_id,
                device,
            )
            routing_source = "oracle"
        else:
            image_feat, text_feat = (
                self._extract_routing_features(
                    model,
                    images,
                    input_ids,
                )
            )

            if self._stage1_module_enabled():
                weights = self._compute_stage1_module_mixture(
                    image_feat,
                    text_feat,
                    device,
                )
                routing_source = (
                    self.purelora_router
                    if image_feat is not None
                    or text_feat is not None
                    else "fallback"
                )
            elif self._feature_router_enabled():
                weights = self._compute_classifier_mixture(
                    image_feat,
                    text_feat,
                    device,
                )
                routing_source = (
                    self.purelora_router
                    if image_feat is not None
                    or text_feat is not None
                    else "fallback"
                )
            else:
                weights = self._compute_prototype_mixture(
                    image_feat,
                    text_feat,
                    device,
                )
                routing_source = (
                    "prototype"
                    if image_feat is not None
                    or text_feat is not None
                    else "fallback"
                )

        if (
            self.fixed_expert_weights is None
            and self.fixed_layerwise_weights is None
            and routing_source != "oracle"
            and not self.top1_expert_routing
            and self.purelora_power_alpha != 1.0
            and not self._power_applied_in_router
        ):
            from method.custom.purelora.auto_alpha import power_calibrated_weights

            self._last_power_prior = weights.detach().float().cpu()
            weights = power_calibrated_weights(
                weights,
                self.purelora_power_alpha,
            ).to(device=device, dtype=torch.float32)

        if self.fixed_layerwise_weights is None:
            self._set_expert_mix(model, weights)
        else:
            self._set_fixed_layerwise_mix(model, device)

        batch_size = 1
        if isinstance(input_ids, torch.Tensor):
            batch_size = int(input_ids.shape[0])
        elif isinstance(images, torch.Tensor):
            batch_size = int(images.shape[0])

        self._record_eval_routing(
            weights,
            eval_task_id,
            batch_size,
            routing_source,
        )

    def pre_generate_hook(
        self,
        model: nn.Module,
        input_ids: Any,
        images: Any,
        context: CLContext,
    ) -> bool:
        """Route PureLoRA experts before ``generate`` bypasses ``CLModel.forward``."""
        if getattr(model, "training", False):
            return False

        self.on_input_prep(
            model,
            (input_ids,),
            {
                "input_ids": input_ids,
                "images": images,
            },
            context,
        )
        return True

    def on_forward_start(
        self,
        model: nn.Module,
        context: CLContext,
    ) -> None:
        return

    def on_forward_end(
        self,
        model: nn.Module,
        outputs: Any,
        context: CLContext,
    ) -> Any:
        return outputs

    def on_task_end(
        self,
        model: nn.Module,
        context: CLContext,
        task_id: int,
    ) -> None:
        self.finalize_task_prototypes(
            model,
            task_id,
        )
        self.sync_anchors_to_model(model)

    # ------------------------------------------------------------------
    # Checkpoint state
    # ------------------------------------------------------------------

    def _prototype_state(self) -> Dict[str, Any]:
        state = {
            "method": self._purelora_method_label(),
            "task_num": int(self.task_num),
            "feature_dim": int(self.feature_dim),
            "cur_task": int(self.cur_task),
            "mixture_logit_scale": float(
                self.mixture_logit_scale
            ),
            "purelora_image_weight": float(
                self.purelora_image_weight
            ),
            "purelora_text_weight": float(
                self.purelora_text_weight
            ),
            "purelora_router": self.purelora_router,
            "purelora_router_temperature": float(
                self.purelora_router_temperature
            ),
            "purelora_router_image_weight": float(
                self.purelora_router_image_weight
            ),
            "purelora_router_text_weight": float(
                self.purelora_router_text_weight
            ),
            "purelora_router_fusion": self.purelora_router_fusion,
            "purelora_router_normalize_mixture": bool(
                self.purelora_router_normalize_mixture
            ),
            "top1_expert_routing": bool(
                self.top1_expert_routing
            ),
            "oracle_expert_routing": bool(
                self.oracle_expert_routing
            ),
            "image_anchors": [
                value.detach().cpu().clone()
                for value in (
                    self.image_anchors or []
                )
            ],
            "text_anchors": [
                value.detach().cpu().clone()
                for value in (
                    self.text_anchors or []
                )
            ],
            "image_boundary": [
                value.detach().cpu().clone()
                for value in (
                    self.image_boundary or []
                )
            ],
            "text_boundary": [
                value.detach().cpu().clone()
                for value in (
                    self.text_boundary or []
                )
            ],
            # The first running-mean update starts from a one-count random
            # prior.  Persist it so a future distributed save can subtract
            # exactly one prior per task before reducing local statistics.
            "prototype_prior_image_anchors": [
                value.detach().cpu().clone()
                for value in (
                    self._prototype_prior_image_anchors or []
                )
            ],
            "prototype_prior_text_anchors": [
                value.detach().cpu().clone()
                for value in (
                    self._prototype_prior_text_anchors or []
                )
            ],
        }

        state["purelora_hc_prototypes"] = bool(
            self.purelora_hc_prototypes
        )

        if self.purelora_hc_prototypes:
            state["purelora_hc_image_anchors"] = [
                self._purelora_hc_image_anchors.get(
                    task_id,
                    torch.empty(
                        0,
                        self.feature_dim,
                        dtype=torch.float32,
                    ),
                )
                .detach()
                .cpu()
                .clone()
                for task_id in range(self.task_num)
            ]
            state["purelora_hc_text_anchors"] = [
                self._purelora_hc_text_anchors.get(
                    task_id,
                    torch.empty(
                        0,
                        self.feature_dim,
                        dtype=torch.float32,
                    ),
                )
                .detach()
                .cpu()
                .clone()
                for task_id in range(self.task_num)
            ]

        if self._feature_router_enabled():
            state["purelora_router_state"] = {
                "image": (
                    self._image_router.state_dict()
                    if self._image_router is not None
                    else None
                ),
                "text": (
                    self._text_router.state_dict()
                    if self._text_router is not None
                    else None
                ),
            }
        elif self._stage1_module_enabled() and self._stage1_router is not None:
            state["purelora_router"] = self.purelora_router
            state["purelora_router_state"] = {
                "module": self._stage1_router.state_dict(),
            }

        return state


    def save_extra_state(
        self,
        output_dir: str,
        model=None,
    ) -> bool:
        os.makedirs(
            output_dir,
            exist_ok=True,
        )

        root = (
            model
            if model is not None
            else self._model_ref
        )

        if root is not None:
            self.sync_anchors_to_model(root)

        torch.save(
            self._prototype_state(),
            os.path.join(
                output_dir,
                self.STATE_FILE,
            ),
        )
        return True

    @staticmethod
    def _copy_parameter_list(
        values: Any,
        target: Optional[nn.ParameterList],
        name: str,
    ) -> None:
        if target is None:
            raise RuntimeError(
                f"PureLoRA target state {name} is uninitialized"
            )
        if not isinstance(values, (list, tuple)):
            raise RuntimeError(
                f"PureLoRA checkpoint field {name} is missing "
                "or is not a list"
            )
        if len(values) != len(target):
            raise RuntimeError(
                f"PureLoRA checkpoint field {name} has "
                f"{len(values)} entries, expected {len(target)}"
            )

        for index, value in enumerate(values):
            if not isinstance(value, torch.Tensor):
                raise RuntimeError(
                    f"PureLoRA checkpoint field {name}[{index}] "
                    "is not a tensor"
                )
            if tuple(value.shape) != tuple(target[index].shape):
                raise RuntimeError(
                    f"PureLoRA checkpoint field {name}[{index}] "
                    f"shape {tuple(value.shape)} does not match "
                    f"{tuple(target[index].shape)}"
                )

            target[index].data.copy_(
                value.to(
                    device=target[index].device,
                    dtype=target[index].dtype,
                )
            )

    def load_extra_state(
        self,
        load_dir: str,
        model=None,
    ) -> bool:
        self._adaptive_checkpoint_dir = os.path.realpath(os.path.expanduser(load_dir))
        self._adaptive_router = None
        self._adaptive_payload = None
        self._adaptive_batch_metadata = None
        path = os.path.join(
            load_dir,
            self.STATE_FILE,
        )

        if not os.path.isfile(path):
            return False

        state = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if not isinstance(state, dict):
            raise RuntimeError(
                f"Invalid PureLoRA state file: {path}"
            )

        saved_task_num = int(
            state.get("task_num", -1)
        )
        saved_feature_dim = int(
            state.get("feature_dim", -1)
        )

        if saved_task_num != self.task_num:
            raise RuntimeError(
                "PureLoRA checkpoint task_num mismatch: "
                f"checkpoint={saved_task_num}, "
                f"current={self.task_num}"
            )

        if saved_feature_dim != self.feature_dim:
            raise RuntimeError(
                "PureLoRA checkpoint feature_dim mismatch: "
                f"checkpoint={saved_feature_dim}, "
                f"current={self.feature_dim}"
            )

        root = (
            model
            if model is not None
            else self._model_ref
        )

        if root is None:
            raise RuntimeError(
                "PureLoRA load_extra_state requires a model"
            )

        self._model_ref = root
        self._ensure_prototypes_on_model(root)

        self._copy_parameter_list(
            state.get("image_anchors"),
            self.image_anchors,
            "image_anchors",
        )
        self._copy_parameter_list(
            state.get("text_anchors"),
            self.text_anchors,
            "text_anchors",
        )
        self._copy_parameter_list(
            state.get("image_boundary"),
            self.image_boundary,
            "image_boundary",
        )
        self._copy_parameter_list(
            state.get("text_boundary"),
            self.text_boundary,
            "text_boundary",
        )

        saved_image_priors = state.get("prototype_prior_image_anchors")
        saved_text_priors = state.get("prototype_prior_text_anchors")
        if (
            isinstance(saved_image_priors, (list, tuple))
            and len(saved_image_priors) == self.task_num
            and isinstance(saved_text_priors, (list, tuple))
            and len(saved_text_priors) == self.task_num
            and all(isinstance(value, torch.Tensor) for value in saved_image_priors)
            and all(isinstance(value, torch.Tensor) for value in saved_text_priors)
        ):
            self._prototype_prior_image_anchors = [
                value.detach().float().cpu().clone()
                for value in saved_image_priors
            ]
            self._prototype_prior_text_anchors = [
                value.detach().float().cpu().clone()
                for value in saved_text_priors
            ]
        else:
            # Backward compatibility for checkpoints written before global
            # prototype synchronization was introduced.  Such checkpoints
            # cannot recover the original random prior, so use the loaded
            # anchor as a neutral one-count fallback.
            self._prototype_prior_image_anchors = [
                value.detach().float().cpu().clone()
                for value in self.image_anchors
            ]
            self._prototype_prior_text_anchors = [
                value.detach().float().cpu().clone()
                for value in self.text_anchors
            ]
        # A loaded checkpoint is the baseline for the next sequential task.
        # Future saves reduce only observations added after this state, which
        # avoids re-counting all previously saved tasks across DDP ranks.
        self._prototype_sync_base_image_anchors = [
            value.detach().float().cpu().clone()
            for value in self.image_anchors
        ]
        self._prototype_sync_base_text_anchors = [
            value.detach().float().cpu().clone()
            for value in self.text_anchors
        ]
        self._prototype_sync_base_image_boundaries = [
            value.detach().float().cpu().clone()
            for value in self.image_boundary
        ]
        self._prototype_sync_base_text_boundaries = [
            value.detach().float().cpu().clone()
            for value in self.text_boundary
        ]
        self._prototype_synced_tasks = set(range(self.task_num))
        self._prototype_dirty_tasks.clear()
        self._prototypes_checkpoint_synced = False

        self._purelora_hc_image_anchors = {}
        self._purelora_hc_text_anchors = {}
        self._purelora_hc_finalized_tasks = set()

        if self.purelora_hc_prototypes:
            for field_name, target in (
                (
                    "purelora_hc_image_anchors",
                    self._purelora_hc_image_anchors,
                ),
                (
                    "purelora_hc_text_anchors",
                    self._purelora_hc_text_anchors,
                ),
            ):
                values = state.get(field_name, [])

                if not isinstance(values, (list, tuple)):
                    raise RuntimeError(
                        f"PureLoRA checkpoint field "
                        f"{field_name} must be a sequence"
                    )

                for task_id, value in enumerate(
                    values[: self.task_num]
                ):
                    if not isinstance(value, torch.Tensor):
                        raise RuntimeError(
                            f"PureLoRA checkpoint field "
                            f"{field_name}[{task_id}] "
                            "is not a tensor"
                        )

                    if value.numel() == 0:
                        continue

                    if (
                        value.dim() != 2
                        or int(value.shape[-1])
                        != self.feature_dim
                    ):
                        raise RuntimeError(
                            f"PureLoRA checkpoint field "
                            f"{field_name}[{task_id}] "
                            f"has invalid shape "
                            f"{tuple(value.shape)}"
                        )

                    target[task_id] = value.detach().to(
                        device="cpu",
                        dtype=torch.float32,
                    ).contiguous()

            self._purelora_hc_finalized_tasks = (
                set(self._purelora_hc_image_anchors)
                | set(self._purelora_hc_text_anchors)
            )

        router_state = state.get("purelora_router_state")
        if self._feature_router_enabled():
            if isinstance(router_state, dict):
                image_state = router_state.get("image")
                text_state = router_state.get("text")
                if (
                    self._image_router is not None
                    and isinstance(image_state, dict)
                ):
                    self._image_router.load_state_dict(image_state)
                if (
                    self._text_router is not None
                    and isinstance(text_state, dict)
                ):
                    self._text_router.load_state_dict(text_state)
            else:
                print(
                    f"[{self._purelora_method_label()}] warning: checkpoint is missing "
                    "purelora_router_state; routing will fall back to "
                    "the current task if classifier logits are empty.",
                    flush=True,
                )
        elif self._stage1_module_enabled():
            if isinstance(router_state, dict) and self._stage1_router is not None:
                module_state = router_state.get("module", router_state)
                if isinstance(module_state, dict):
                    self._stage1_router.load_state_dict(module_state)
            else:
                print(
                    f"[{self._purelora_method_label()}] warning: checkpoint is missing "
                    "purelora_router_state for stage-1 module router.",
                    flush=True,
                )

        self.sync_anchors_to_model(root)
        return True

    def get_inference_config(self) -> Dict[str, Any]:
        total_rank, total_alpha = (
            self._validate_rank_budget()
        )

        return {
            "task_num": int(self.task_num),
            "feature_dim": int(self.feature_dim),
            "lora_r": total_rank,
            "lora_alpha": total_alpha,
            "rank_per_expert": (
                total_rank // self.task_num
            ),
            "lora_dropout": float(
                getattr(
                    self.config,
                    "lora_dropout",
                    0.05,
                )
            ),
            "mixture_logit_scale": float(
                self.mixture_logit_scale
            ),
            "purelora_image_weight": float(
                self.purelora_image_weight
            ),
            "purelora_text_weight": float(
                self.purelora_text_weight
            ),
            "top1_expert_routing": bool(
                self.top1_expert_routing
            ),
            "oracle_expert_routing": bool(
                self.oracle_expert_routing
            ),
            "purelora_hc_prototypes": bool(
                self.purelora_hc_prototypes
            ),
            "purelora_hc_num_prototypes": int(
                self.purelora_hc_num_prototypes
            ),
            "purelora_hc_max_samples": int(
                self.purelora_hc_max_samples
            ),
            "purelora_hc_agglomerative_limit": int(
                self.purelora_hc_agglomerative_limit
            ),
            "purelora_hc_microclusters": int(
                self.purelora_hc_microclusters
            ),
            "peft_target_modules": getattr(
                self.config,
                "peft_target_modules",
                "attn_and_ffn",
            ),
        }
