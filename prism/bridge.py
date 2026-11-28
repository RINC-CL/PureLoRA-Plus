"""Bind the portable router to PRISM's unchanged paired LoRA operator."""
from __future__ import annotations

import sys
from pathlib import Path
from types import MethodType


def activate_runtime() -> Path:
    runtime = Path(__file__).resolve().parent / "runtime"
    for name in ("core", "config", "method", "PEFT", "backbone"):
        loaded = sys.modules.get(name)
        if loaded is not None and getattr(loaded, "__file__", None):
            if not Path(loaded.__file__).resolve().is_relative_to(runtime):
                raise RuntimeError(f"An unrelated {name} package is loaded; run this host in a fresh process")
    sys.path.insert(0, str(runtime))
    return runtime


def bind_router(model, router, task_names: list[str]) -> None:
    """Install inference-only feature routing; never pass a query task id."""
    import torch

    expected = list(task_names)
    if router.tasks != len(expected):
        raise ValueError("Router task count must match configured expert slots; fit labels use that same order")
    integration = getattr(model, "_integration", None)
    if integration is None or int(integration.task_num) != len(expected):
        raise ValueError("Expected a PureLoRA expert pool with matching slot count")
    model.requires_grad_(False)
    model.eval()

    def route_current_question(self, host, args, kwargs, context):
        if host.training:
            raise RuntimeError("A fitted routing state is inference-only")
        features = getattr(self, "_public_query_features", None)
        if features is None:
            raise RuntimeError("The shared frozen CLIP encoder must prepare the current question before generation")
        weights = router.route(features)[0]
        device = next(host.parameters()).device
        self._set_expert_mix(host, torch.as_tensor(weights.copy(), device=device, dtype=torch.float32))
        # No ground-truth task, source expert or answer is supplied to the router.

    integration.on_input_prep = MethodType(route_current_question, integration)
