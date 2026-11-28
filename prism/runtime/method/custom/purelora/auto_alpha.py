"""One-dimensional downstream-risk calibration for a frozen soft router."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch


def _finite_tensor(value: Any, *, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.numel() <= 0:
        raise ValueError(f"{name} must not be empty")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _positive_scalar(value: float, *, name: str) -> float:
    scalar = float(value)
    if not bool(torch.isfinite(torch.tensor(scalar))) or scalar <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return scalar


def power_calibrated_weights(
    posterior: torch.Tensor,
    alpha: float,
    *,
    eps: float = 1e-30,
) -> torch.Tensor:
    """Return ``Normalize(p ** alpha)`` using stable log-space arithmetic."""

    alpha = _positive_scalar(alpha, name="alpha")
    eps = _positive_scalar(eps, name="eps")
    p = _finite_tensor(posterior, name="posterior")
    if bool((p < 0).any()):
        raise ValueError("posterior must be non-negative")
    mass = p.sum(dim=-1, keepdim=True)
    if bool((mass <= 0).any()):
        raise ValueError("posterior must have positive mass")
    p = p / mass
    if alpha == 1.0:
        return p
    log_p = torch.log(p.clamp_min(eps))
    return torch.softmax(alpha * log_p, dim=-1)


def power_calibrated_log_weights(
    log_posterior: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Calibrate router log-probabilities without probability underflow."""

    alpha = _positive_scalar(alpha, name="alpha")
    log_p = _finite_tensor(log_posterior, name="log_posterior")
    if alpha == 1.0:
        return torch.exp(log_p)
    return torch.softmax(alpha * log_p, dim=-1)


def log_alpha_loss_derivative_from_log_p(
    log_posterior: torch.Tensor,
    gate_gradient: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Exact ``d loss / d log(alpha)`` from stable router log-probabilities."""

    alpha = _positive_scalar(alpha, name="alpha")
    log_p = _finite_tensor(log_posterior, name="log_posterior")
    gradient = _finite_tensor(gate_gradient, name="gate_gradient")
    if log_p.shape != gradient.shape:
        raise ValueError(
            "log_posterior and gate_gradient must have the same shape, got "
            f"{tuple(log_p.shape)} and {tuple(gradient.shape)}"
        )
    q = power_calibrated_log_weights(log_p, alpha)
    centered_log_p = log_p - (q * log_p).sum(dim=-1, keepdim=True)
    derivative_alpha = (gradient * q * centered_log_p).sum(dim=-1)
    return float(alpha) * derivative_alpha


def log_alpha_loss_derivative(
    posterior: torch.Tensor,
    gate_gradient: torch.Tensor,
    alpha: float,
    *,
    eps: float = 1e-30,
) -> torch.Tensor:
    """Compute the exact chain rule ``d loss / d log(alpha)``.

    ``gate_gradient`` is ``d loss / d w`` at
    ``w = Normalize(posterior ** alpha)``. Leading batch dimensions are
    preserved; the expert dimension is reduced.
    """

    alpha = _positive_scalar(alpha, name="alpha")
    p = _finite_tensor(posterior, name="posterior")
    gradient = _finite_tensor(gate_gradient, name="gate_gradient")
    if p.shape != gradient.shape:
        raise ValueError(
            "posterior and gate_gradient must have the same shape, got "
            f"{tuple(p.shape)} and {tuple(gradient.shape)}"
        )
    normalized = p / p.sum(dim=-1, keepdim=True)
    log_p = torch.log(normalized.clamp_min(float(eps)))
    return log_alpha_loss_derivative_from_log_p(log_p, gradient, alpha)


def gate_distribution_metrics(weights: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return sharpness diagnostics for one gate or a batch of gates."""

    q = _finite_tensor(weights, name="weights")
    if bool((q < 0).any()):
        raise ValueError("weights must be non-negative")
    mass = q.sum(dim=-1, keepdim=True)
    if bool((mass <= 0).any()):
        raise ValueError("weights must have positive mass")
    q = q / mass
    entropy = -(q * torch.log(q.clamp_min(1e-30))).sum(dim=-1)
    top1 = q.max(dim=-1).values
    return {
        "top1_weight": top1,
        "soft_tail_mass": 1.0 - top1,
        "routing_entropy": entropy,
        "effective_experts": torch.exp(entropy),
    }


@dataclass(frozen=True)
class AutoAlphaState:
    """Portable scalar calibration state for a frozen router/expert pool."""

    alpha: float
    native_beta: float = 28.0
    benchmark: str = "tfpv3"
    router: str = "purelora_ncm"
    checkpoint_sha256: str = ""
    manifest_sha256: str = ""
    objective: str = "task_balanced_answer_token_mean_nll"
    selection: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "alpha", _positive_scalar(self.alpha, name="alpha"))
        object.__setattr__(
            self,
            "native_beta",
            _positive_scalar(self.native_beta, name="native_beta"),
        )
        object.__setattr__(self, "selection", dict(self.selection))

    @property
    def effective_beta(self) -> float:
        return float(self.alpha) * float(self.native_beta)

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "alpha": float(self.alpha),
            "native_beta": float(self.native_beta),
            "effective_beta": float(self.effective_beta),
            "benchmark": str(self.benchmark),
            "router": str(self.router),
            "checkpoint_sha256": str(self.checkpoint_sha256),
            "manifest_sha256": str(self.manifest_sha256),
            "objective": str(self.objective),
            "selection": dict(self.selection),
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        torch.save(self.to_payload(), temporary)
        temporary.replace(destination)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "AutoAlphaState":
        if int(payload.get("schema_version", -1)) != 1:
            raise ValueError(
                f"Unsupported Auto-Alpha schema {payload.get('schema_version')!r}"
            )
        return cls(
            alpha=float(payload["alpha"]),
            native_beta=float(payload.get("native_beta", 28.0)),
            benchmark=str(payload.get("benchmark", "tfpv3")),
            router=str(payload.get("router", "purelora_ncm")),
            checkpoint_sha256=str(payload.get("checkpoint_sha256", "")),
            manifest_sha256=str(payload.get("manifest_sha256", "")),
            objective=str(
                payload.get("objective", "task_balanced_answer_token_mean_nll")
            ),
            selection=payload.get("selection", {}),
            schema_version=1,
        )

    @classmethod
    def load(cls, path: str | Path) -> "AutoAlphaState":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise ValueError("Auto-Alpha state must contain a mapping")
        return cls.from_payload(payload)
