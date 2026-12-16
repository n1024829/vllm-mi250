"""Score both Mini drafts on every known prefix without exporting raw token IDs."""
import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from cdna2 import dspark, dspark_cpu, dspark_emulate
from cdna2.io import read, save, sha
from cdna2.mini_frames import CALL, END, EOS, MODEL, TEXT, THINK
from cdna2.models import MINI, ROOT, checkpoint_check, models
from cdna2.runtime import verified_site
from scripts.dspark_pair import frame, require
from scripts.intuit_cpu import prefix_length, rank
from scripts.mi210.native import inputs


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


def projected_context(engine, taps):
    # Context K/V projections are tokenwise. Store each once, then copy only the
    # prefix preceding the current anchor into that anchor's own attention pages.
    m = engine.draft
    cfg = m.config
    pages = (len(taps)+15)//16
    engine.mixes = []
    pos = torch.arange(len(taps))
    caches = []
    for layer in m.model.layers:
        cache = taps.new_zeros(pages, cfg.num_key_value_heads, 16, 2*cfg.head_dim)
        layer.self_attn.attn.kv_cache = cache
        caches.append(cache)
    m.precompute_and_store_context_kv(taps.flatten(1), pos, [pos]*len(caches))
    return caches


def backbone(engine, caches, taps, offsets, anchors):
    m, b = engine.draft, len(anchors)
    block = m.config.draft_block_size
    pages = (int(offsets[-1])+block+15)//16
    positions = offsets[:, None] + torch.arange(block)[None]
    slots = positions + torch.arange(b)[:, None] * (16*pages)
    md = SimpleNamespace(slot_mapping=slots.flatten(), block_table=torch.arange(b*pages).view(b, pages),
                         seq_lens=offsets+block)
    for layer, cache in zip(m.model.layers, caches, strict=True):
        a = layer.self_attn
        a.cu_seqlens_q = torch.arange(b+1, dtype=torch.int32)*block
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
    hidden = output.reshape(b*(block-1), -1)
    f = m.compute_f_rnn(taps[offsets-1].flatten(1))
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
    require(torch.isfinite(probs).all() and original.isfinite().all() and torch.isfinite(logits).all(),
            "Invalid draft probabilities")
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
        token = model.markov_argmax(base[j:j+1], bias)
        branch.append(int(token))
    return branch


def score(engine, ids, taps, n, batch):
    cache = projected_context(engine, taps)
    labels = phases(ids)
    points, checks = [], []
    for start in range(0, len(ids)-1, batch):
        started = time.monotonic()
        stop = min(len(ids)-1, start+batch)
        offsets = torch.arange(start, stop) + n
        anchors = torch.tensor(ids[start:stop])
        h, ctx = backbone(engine, cache, taps, offsets, anchors)
        main, alternate, probs, runner, logits = paths(engine.draft, anchors, h, ctx)
        for i in range(stop-start):
            t = start+i
            truth = ids[t+1:t+8]
            first = rank(logits[i], truth[0])
            a, b = prefix_length(main[i], truth), prefix_length(alternate[i], truth)
            require((a > 0) == (first == 1) and (b > 0) == (first == 2), "Wrong top-two fork")
            points.append(dict(first_rank=first, main=a, alternate=b, phase=labels[t+1],
                               confidence=probs[i], second_probability=runner[i]))
            if t in {0, (len(ids)-1)//2, len(ids)-2}:
                ref, trace = engine(taps[:n+t], ids[t], first_logits=True)
                alt = single_fork(engine.draft, trace)
                checks.append(dict(offset=t, same_ids=ref == main[i], same_alternate=alt == alternate[i],
                                   same_first=ref[0] == main[i][0] and alt[0] == alternate[i][0],
                                   same_matches=prefix_length(ref, truth) == a and prefix_length(alt, truth) == b))
        print("Scored", stop, "of", len(ids)-1, "batch seconds", round(time.monotonic()-started, 2), flush=True)
    return points, checks


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    native = inputs(args.native, ROOT / "configs/dspark-workloads.json")
    dev = {k:v for k,v in native.items() if not v["held_out"]}
    metadata = args.target / "trajectories.json"
    target = read(metadata)
    require(0 < len(target["cases"]) and target["cases"].keys() <= dev.keys()
            and target["config"]["inputs_sha256"] == sha(args.native), "Invalid trajectory set")
    require(not checkpoint_check(args.checkpoint, hash_weights=True), "Changed Mini checkpoint")
    shard, = [f["name"] for f in models()[MINI]["files"] if f["name"].startswith("model-")]
    with safe_open(str(args.checkpoint / shard), framework="pt", device="cpu") as weights:
        head = weights.get_tensor("model.llm.unembed.weight")
        embedding = weights.get_tensor("model.llm.embed.weight")
        scale = weights.get_tensor("model.llm.embed_norm.weight")

    def embed(indices):
        return dspark_emulate.rms(embedding[indices], scale, 1e-6)

    embed.weight = embedding
    embed.embed_norm = lambda x: dspark_emulate.rms(x, scale, 1e-6)
    config = dict(target=target["config"], site=verified_site(args.site), batch=args.batch, threads=args.threads,
                  torch=torch.__version__, inputs_sha256=sha(args.native))
    for variant in ("original", "intuit"):
        start = time.monotonic()
        path = getattr(args, variant)
        lock = dspark.verify_draft(path, variant)
        out = args.output / (variant+".json")
        result = read(out) if out.exists() else dict(config=config, variant=variant, lock=lock, cases={})
        require(result["config"] == config and result["lock"] == lock and result["variant"] == variant
                and result["cases"].keys() <= target["cases"].keys(), "Resume mismatch")
        engine, weights = dspark_cpu.load_draft(path, args.site, embed, head)
        print("Loaded", variant, flush=True)
        for name, row in sorted(target["cases"].items(), key=lambda x: x[1]["tokens"]):
            if name in result["cases"]:
                require(row == result["cases"][name]["target"], "Trajectory changed")
                continue
            data = args.target / (name + ".safetensors")
            require(sha(data) == row["features_sha256"], "Trajectory file changed")
            arrays = load_file(data)
            ids, taps = arrays["ids"].tolist(), arrays["features"]
            n = row["input_length"]
            require(n == len(dev[name]["input_ids"]) and 1 < len(ids) == row["tokens"] <= dev[name]["max_tokens"]
                    and taps.shape == (n+len(ids)-1, 4, 2304) and taps.isfinite().all(), "Invalid features")
            info = frame(dev[name], ids, row["finish"])
            points, checks = score(engine, ids, taps, n, args.batch)
            result["cases"][name] = dict(points=points, checks=checks, frame=info, target=row)
            print(variant, name, len(points), "prefixes", round(time.monotonic()-start, 2),
                  "s", [v for v in checks if not v["same_ids"]], flush=True)
            require(all(v["same_matches"] and v["same_first"] for v in checks), "Batch parity failed")
            save(out, result)
        del engine, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("native", "target", "site", "output", "checkpoint", "original", "intuit"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    run(parser.parse_args())
