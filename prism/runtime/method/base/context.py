# method/base/context.py
"""Per-forward-step CL context (aux losses, task id) without mutating the backbone module."""
import torch
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

@dataclass
class CLContext:
    is_training: bool = True
    task_id: Optional[int] = None
    step_count: int = 0
    routing_text: Optional[Any] = None
    routing_text_provided: bool = False

    auxiliary_losses: Dict[str, torch.Tensor] = field(default_factory=dict)
    # Exact inputs handed to the backbone for this forward.  Methods that
    # compare an adapted pass with a frozen/base pass (for example ASR) can
    # reuse the already prepared multimodal embeddings without re-running the
    # vision tower.
    forward_inputs: Dict[str, Any] = field(default_factory=dict)

    def clear(self):
        """Clear step-scoped caches (e.g. auxiliary losses)."""
        self.auxiliary_losses.clear()
        self.forward_inputs.clear()
        self.routing_text = None
        self.routing_text_provided = False

    def add_auxiliary_loss(self, name: str, loss: torch.Tensor):
        self.auxiliary_losses[name] = loss

    def get_total_auxiliary_loss(self) -> torch.Tensor:
        if not self.auxiliary_losses:
            return torch.tensor(0.0)
        return sum(self.auxiliary_losses.values())
