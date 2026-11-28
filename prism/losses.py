"""The supervised objective averages answer tokens within each QA first."""


def answer_mean_loss(logits, labels):
    import torch.nn.functional as F

    shifted_labels = labels[..., 1:].contiguous()
    shifted_logits = logits[..., :-1, :].contiguous().float()
    if shifted_logits.shape[:-1] != shifted_labels.shape:
        raise ValueError("Expanded labels and generated token logits must align")
    valid = shifted_labels.ne(-100)
    counts = valid.sum(dim=-1)
    if not bool((counts > 0).all()):
        raise ValueError("Every training QA must retain at least one supervised answer token")
    token_loss = F.cross_entropy(shifted_logits.reshape(-1, shifted_logits.shape[-1]),
                                 shifted_labels.reshape(-1), ignore_index=-100,
                                 reduction="none").reshape_as(shifted_labels)
    return ((token_loss * valid).sum(dim=-1) / counts).mean()
