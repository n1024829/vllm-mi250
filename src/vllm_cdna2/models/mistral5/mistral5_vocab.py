"""Bounded FP32 scoring, global token selection, and pinned Tekken text encoding."""

import base64
import json

import torch
import torch.nn.functional as F

from vllm_cdna2.io import sha
from vllm_cdna2.models.inkling2.draft_cpu import local_pair
from vllm_cdna2.models.mistral5.mistral5_store import TEKKEN


def tokenizer(path):
    import tiktoken

    if sha(path) != TEKKEN:
        raise ValueError("Unexpected Tekken revision")
    t = json.loads(path.read_bytes())
    c = t["config"]
    count = c["default_num_special_tokens"]
    ranks = {base64.b64decode(v["token_bytes"], validate=True): v["rank"] + count for v in t["vocab"]}
    specials = {v["token_str"]: v["rank"] for v in t["special_tokens"]}
    if (
        len(specials) != count
        or set(specials.values()) != set(range(count))
        or set(ranks.values()) != set(range(count, c["default_vocab_size"]))
    ):
        raise ValueError("Incomplete Tekken vocabulary")
    # Keep raw ranks while merging bytes. The public vocabulary reserves
    # the first 1,000 IDs for controls. Adding a constant preserves BPE order.
    return tiktoken.Encoding(
        name="mistral5-tekken",
        pat_str=c["pattern"],
        mergeable_ranks=ranks,
        special_tokens=specials,
        explicit_n_vocab=c["default_vocab_size"],
    )


def tiles(hidden, weight, *, tile=4096, tp=1):
    """One FP32 tile at a time. Yield rank, absolute row offset and scores."""
    if (
        hidden.ndim != 2
        or weight.ndim != 2
        or hidden.size(1) != weight.size(1)
        or not len(hidden)
        or not len(weight)
        or type(tile) is not int
        or tile <= 0
        or tp not in (1, 2, 4, 8)
        or len(weight) % tp
    ):
        raise ValueError("Invalid vocabulary layout")
    width = len(weight) // tp
    x = hidden.float()
    for rank in range(tp):
        end = (rank + 1) * width
        for start in range(rank * width, end, tile):
            scores = F.linear(x, weight[start : min(start + tile, end)].float())
            if not torch.isfinite(scores).all():
                raise ValueError("Non-finite vocabulary score")
            yield rank, start, scores


def greedy(hidden, weight, *, tile=4096, tp=1):
    """Fuse tiled projection and Mini's first-ID maximum without a full logits buffer."""
    if len(hidden) != 1:
        raise ValueError("Expected a single draft state")
    best, token = -float("inf"), None
    for _, start, scores in tiles(hidden, weight, tile=tile, tp=tp):
        value, index = local_pair(scores, start, scores.size(1))
        if value.item() > best:
            best, token = value.item(), index.item()
    return token


def select(scores, ids, k):
    """Top-k with deterministic low-ID tie breaking, including ties at the cutoff."""
    if not 1 <= k <= scores.numel() or ids.shape != scores.shape or scores.ndim != 1:
        raise ValueError("Invalid top-k request")
    threshold = torch.topk(scores, k).values[-1]
    above = (scores > threshold).nonzero().flatten()
    ties = (scores == threshold).nonzero().flatten()
    ties = ties[ids[ties].argsort()[: k - len(above)]]
    take = torch.cat((above, ties))
    take = take[ids[take].argsort()]
    take = take[scores[take].argsort(descending=True, stable=True)]
    return scores[take], ids[take]


def distributed_topk(scores, k, tp):
    if tp not in (1, 2, 4, 8) or scores.ndim != 1 or len(scores) % tp or not torch.isfinite(scores).all():
        raise ValueError("Invalid shard scores")
    width = len(scores) // tp
    local = []
    for rank, shard in enumerate(scores.split(width)):
        ids = torch.arange(rank * width, (rank + 1) * width)
        local.append(select(shard, ids, min(k, width)))
    return select(torch.cat([a for a, _ in local]), torch.cat([b for _, b in local]), k)


def logits(hidden, weight, *, tile=4096, tp=1):
    return torch.cat([scores for _, _, scores in tiles(hidden, weight, tile=tile, tp=tp)], 1)
