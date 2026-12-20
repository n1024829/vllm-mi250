import torch

from tests.helpers.dspark_candidates import backbone
from tests.helpers.dspark_pair import require


def propose(engine, cache, taps, offsets, anchors):
    """Compute a single primary chain per anchor. No padding across draft widths."""
    m = engine.draft
    width = m.config.draft_block_size - 1
    hidden, contexts = backbone(engine, cache, taps, offsets, anchors)
    batch = len(anchors)
    base = m.compute_base_logits(hidden).view(batch, width, -1)
    state = hidden.new_zeros(batch, m.config.markov_rank)
    prev = anchors
    ids, probs = [], []
    for j, context in enumerate(contexts):
        state, bias = m.markov_step(state, prev, context)
        logits = m.markov_logits(base[:, j], bias).float()
        prev = logits.argmax(-1)
        ids.append(prev)
        probs.append(logits.softmax(-1).amax(-1))
    confidence = torch.stack(probs, 1)
    require(
        len(ids) == width and confidence.isfinite().all() and hidden.isfinite().all(),
        "Invalid proposal chain",
    )
    return torch.stack(ids, 1).tolist(), confidence.tolist()
