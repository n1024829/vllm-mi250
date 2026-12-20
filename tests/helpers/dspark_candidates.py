from types import SimpleNamespace

import torch

from tests.helpers.dspark_pair import require
from vllm_cdna2.models.inkling2_mini.mini_frames import CALL, END, EOS, MODEL, TEXT, THINK


def phases(ids):
    """Label the next target token. Headers, tool names and stop markers stay separate."""
    field = "control"
    result = []
    for token in ids:
        if token in (THINK, TEXT, CALL, MODEL, END, EOS):
            field = {THINK: "reasoning", TEXT: "answer", CALL: "tool"}.get(token, "control")
            result.append("control")
        else:
            result.append(field)
    return result


def backbone(engine, caches, taps, offsets, anchors):
    m, b = engine.draft, len(anchors)
    block = m.config.draft_block_size
    pages = (int(offsets[-1]) + block + 15) // 16
    positions = offsets[:, None] + torch.arange(block)[None]
    slots = positions + torch.arange(b)[:, None] * (16 * pages)
    md = SimpleNamespace(
        slot_mapping=slots.flatten(),
        block_table=torch.arange(b * pages).view(b, pages),
        seq_lens=offsets + block,
    )
    for layer, cache in zip(m.model.layers, caches, strict=True):
        a = layer.self_attn
        a.cu_seqlens_q = torch.arange(b + 1, dtype=torch.int32) * block
        dst = cache.new_zeros(b, pages, *cache.shape[1:])
        for i, n in enumerate(offsets.tolist()):
            full, partial = divmod(n, 16)
            dst[i, :full].copy_(cache[:full])
            if partial:
                dst[i, full, :, :partial].copy_(cache[full, :, :partial])
        a.attn.kv_cache = dst.flatten(0, 1)
        engine.md[a.attn.layer_name] = md
    tokens = torch.zeros(b, block, dtype=torch.long)
    tokens[:, 0] = anchors
    engine.mixes = []
    output = m(tokens.flatten(), positions.flatten()).view(b, block, -1)[:, 1:]
    hidden = output.reshape(b * (block - 1), -1)
    f = m.compute_f_rnn(taps[offsets - 1].flatten(1))
    return hidden, m.model.markov_head.context(hidden, f)


def paths(m, anchors, hidden, contexts):
    """Fork the first proposal and recompute all later Markov states on each arm."""
    batch = len(anchors)
    state = hidden.new_zeros(batch, m.config.markov_rank)
    base = m.compute_base_logits(hidden).view(batch, 7, -1)
    result, probabilities = [], []
    prev = anchors
    for j, ctx in enumerate(contexts):
        if j == 0:
            state, bias = m.markov_step(state, prev, ctx)
            logits = m.markov_logits(base[:, j], bias).float()
            first = logits.argmax(-1)
            original = logits.clone()
            chosen_p = logits.softmax(-1)
            logits.scatter_(1, first[:, None], -torch.inf)
            second = logits.argmax(-1)
            prev = torch.cat((first, second))
            probabilities.append(chosen_p.gather(1, first[:, None]).flatten())
            second_p = chosen_p.gather(1, second[:, None]).flatten()
            state = state.repeat(2, 1)
        else:
            state, bias = m.markov_step(state, prev, ctx.repeat(2, 1))
            logits = m.markov_logits(base[:, j].repeat(2, 1), bias).float()
            require(logits.isfinite().all(), "Nonfinite recurrent logits")
            prev = logits.argmax(-1)
            probabilities.append(logits[:batch].softmax(-1).amax(-1))
        result.append(prev)
    probs = torch.stack(probabilities, dim=1)
    require(
        torch.isfinite(probs).all() and original.isfinite().all() and torch.isfinite(logits).all(),
        "Invalid draft probabilities",
    )
    main, alternate = torch.stack(result, dim=1).chunk(2)
    return main.tolist(), alternate.tolist(), probs.tolist(), second_p.tolist(), original


def single_fork(model, trace):
    """Restart a single alternate branch from the unbatched staged engine's first state."""
    scores = trace["first_logits"].float().clone()
    scores[scores.argmax()] = -torch.inf
    token = scores.argmax().reshape(1)
    branch = [int(token)]
    state = trace["state.0"][None, :]
    hidden = trace["hidden"]
    contexts = model.model.markov_head.context(hidden, trace["f_rnn"][None, :])
    base = model.compute_base_logits(hidden)
    for j in range(1, 7):
        state, bias = model.markov_step(state, token, contexts[j])
        token = model.markov_argmax(base[j : j + 1], bias)
        branch.append(int(token))
    return branch
