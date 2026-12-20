"""CPU-only selection and verification helpers for draft replays."""

import torch


def local_pair(logits, offset, valid):
    """Return the best FP32 score and first global int32 ID in each valid shard row."""
    if not 0 < valid <= logits.size(1) or offset < 0 or offset + valid > 2**31:
        raise ValueError("Invalid vocabulary shard")
    # Preserve infinities and the caller's logits. Only NaNs lose their score.
    scores = logits[:, :valid].nan_to_num(nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)
    score, index = scores.max(1)
    return score.float(), (index + offset).int()


def accepted_prefix(proposed, expected, *, width=7):
    """Compare exactly the submitted window, excluding the target's bonus token."""
    if type(width) is not int or width < 1 or len(proposed) != width or len(expected) != width:
        raise ValueError(f"Expected a full {width}-token window")
    return next((i for i, (a, b) in enumerate(zip(proposed, expected, strict=True)) if a != b), width)
