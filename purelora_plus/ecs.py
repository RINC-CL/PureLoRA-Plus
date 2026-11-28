"""Expert checkpoint selection from per-task official validation records only."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import math


def select_epochs(records: Iterable[Mapping], *, tie_policy: str = "earliest",
                  preferred_epoch: float = 3.0) -> list[dict]:
    """Select the highest official validation score independently for each task.

    Each record must contain ``task`` (nonempty string or nonnegative integer),
    ``epoch`` (positive number), ``validation_score`` (finite number), and
    ``split="validation"``. ``checkpoint`` is optional opaque metadata. Other
    fields, including test scores, are rejected so selection inputs stay auditable.

    Exact score ties use ``earliest`` (UCIT/TriGap) or ``prefer-epoch`` (FLEX:
    prefer epoch 3 when tied, then earliest). Scores are maximized. The caller
    must supply the benchmark's official validation metric; this utility neither
    computes that metric nor trains or evaluates a model. No tolerance is applied.
    """
    if tie_policy not in ("earliest", "prefer-epoch"):
        raise ValueError("tie_policy must be earliest or prefer-epoch")
    if isinstance(preferred_epoch, bool) or not isinstance(preferred_epoch, (int, float)) or not math.isfinite(preferred_epoch) or preferred_epoch <= 0:
        raise ValueError("preferred_epoch must be finite and positive")
    by_task = {}
    seen = set()
    task_type = None
    allowed = {"task", "epoch", "validation_score", "split", "checkpoint"}
    for item in records:
        if not isinstance(item, Mapping) or not {"task", "epoch", "validation_score", "split"}.issubset(item):
            raise ValueError("Each ECS record needs task, epoch, validation_score and split")
        if set(item) - allowed:
            raise ValueError("Unexpected ECS fields; supply validation-only records without test scores")
        task, epoch, score = item["task"], item["epoch"], item["validation_score"]
        if isinstance(task, bool) or not isinstance(task, (str, int)) or (isinstance(task, str) and not task) or (isinstance(task, int) and task < 0):
            raise ValueError("ECS task must be a nonempty string or nonnegative integer")
        if task_type is None:
            task_type = type(task)
        if type(task) is not task_type:
            raise ValueError("Use one consistent task identifier type")
        if item["split"] != "validation":
            raise ValueError("ECS selection accepts official validation records only")
        if (isinstance(epoch, bool) or not isinstance(epoch, (int, float)) or not math.isfinite(epoch) or epoch <= 0
                or isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)):
            raise ValueError("ECS epoch must be positive and score must be finite")
        if (task, epoch) in seen:
            raise ValueError("Duplicate task/epoch validation candidate")
        seen.add((task, epoch))
        by_task.setdefault(task, []).append(dict(item))
    if not by_task:
        raise ValueError("No validation candidates supplied")

    def rank(record):
        preference = 0 if tie_policy == "prefer-epoch" and record["epoch"] == preferred_epoch else 1
        return (-record["validation_score"], preference, record["epoch"])

    return [min(by_task[task], key=rank) for task in sorted(by_task)]
