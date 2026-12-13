"""Real MTP, synthetic target features. Compare cold and mixed prefix reuse on CPU."""

import argparse
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from safetensors import safe_open

from cdna2 import dspark, hf_reference
from cdna2.dflash_cpu import CPUProjection
from cdna2.dspark_emulate import CpuDraft
from cdna2.io import save, sha
from cdna2.models import checkpoint_check

HIT, PAGE = 1088, 16


def mixed(candidate, features, anchors, order, cold):
    model = candidate.draft
    cfg = model.config
    layers = [layer.self_attn.attn for layer in model.model.layers]
    prefix = HIT // PAGE
    # Two nonoverlapping private three-page suffixes, one shared prefix.
    tables = []
    for layer, attn in enumerate(layers):
        attn.kv_cache = torch.full((prefix+7, cfg.num_key_value_heads, PAGE, 2*cfg.head_dim),
                                   float("nan"), dtype=torch.bfloat16)
        shared = torch.arange(1, prefix+1)
        if layer in cfg.local_layer_ids:
            shared[:(HIT-cfg.sliding_window_size)//PAGE] = 0
        tables.append(torch.stack([torch.cat([shared, torch.arange(prefix+1+i*3, prefix+4+i*3)])
                                   for i in order]))

    def mapped(layer, request, positions):
        page = tables[layer][request, positions//PAGE]
        return torch.where(page > 0, page*PAGE + positions % PAGE, -1)

    def store(rows, positions, req, rejected):
        slots = [mapped(i, req, positions) for i in range(len(layers))]
        if rejected:
            for s in slots:
                s[-rejected:] = -1
        model.precompute_and_store_context_kv(rows.flatten(1), positions, slots)
        candidate.mixes.clear()

    for start in range(0, HIT, 512):
        end = min(HIT, start+512)
        store(features[0][start:end], torch.arange(start, end), 0, 0)
    frozen = [a.kv_cache[:prefix+1].clone() for a in layers]
    queries, inputs, lengths = [], [], []
    for req, branch in enumerate(order):
        end = len(features[branch])
        tail = features[branch][HIT:]
        pad = 7-branch
        # Rejected features are poison. Their positions are padded to zero.
        store(torch.cat([tail, torch.full_like(tail[:pad], float("nan"))]),
              torch.cat([torch.arange(HIT, end), torch.zeros(pad, dtype=torch.long)]), req, pad)
        queries.append(torch.arange(end, end+8))
        inputs.extend([anchors[branch]]+[0]*7)
        lengths.append(end+8)
    for i, attn in enumerate(layers):
        candidate.md[attn.layer_name] = NS(
            block_table=tables[i], seq_lens=torch.tensor(lengths),
            slot_mapping=torch.cat([mapped(i, req, pos) for req, pos in enumerate(queries)]))
    hidden = model(torch.tensor(inputs), torch.cat(queries)).view(2, 8, -1)[:, 1:].contiguous()
    final = torch.stack([features[branch][-1] for branch in order])
    context = model.compute_f_rnn(final.flatten(1))
    states = model.model.markov_head.context(hidden.flatten(0, 1), context)
    logits = model.compute_base_logits(hidden.flatten(0, 1)).view(2, 7, -1)
    state = hidden.new_zeros(2, cfg.markov_rank)
    prev = torch.tensor([anchors[b] for b in order])
    proposals = []
    for step, row in enumerate(states):
        state, bias = model.markov_step(state, prev, row)
        prev = model.markov_argmax(logits[:, step], bias)
        proposals.append(prev)
    ids = torch.stack(proposals, dim=1)
    for old, attn in zip(frozen, layers, strict=True):
        torch.testing.assert_close(old, attn.kv_cache[:prefix+1], rtol=0, atol=0, equal_nan=True)
    records = []
    for req, branch in enumerate(order):
        expected, ref_hidden, ref_caches = cold[branch]
        errors = []
        for i, attn in enumerate(layers):
            first = max(0, lengths[req]-1032) if i in cfg.local_layer_ids else 0
            positions = torch.arange(first, lengths[req])
            pages = tables[i][req, positions//PAGE]
            values = attn.kv_cache[pages, :, positions % PAGE]
            if not values.isfinite().all():
                raise ValueError("Missing, rejected or stale K/V row")
            errors.append(float((values.float()-ref_caches[i][positions].float()).abs().max()))
        records.append(dict(branch=branch, request=req, same_proposals=ids[req].tolist() == expected,
                            max_kv_error=errors, max_hidden_error=float((hidden[req]-ref_hidden).abs().max())))
    return records


@torch.inference_mode()
def run(checkpoint, mtp, site, output):
    if output.exists() or checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError("Need fresh output and verified Mini")
    if sha(site / "cdna2_inkling/dspark.py") != sha(Path("vendor/cdna2_inkling/dspark.py")):
        raise ValueError("Unexpected draft source")
    lock = dspark.verify_draft(mtp)
    shard, = checkpoint.glob("model-*.safetensors")
    with safe_open(str(shard), framework="pt", device="cpu") as weights:
        target, _, source = hf_reference.load(torch, checkpoint, weights, "cpu", cpu_projection=CPUProjection())
        head = weights.get_tensor("model.llm.unembed.weight")
    with safe_open(str(mtp / dspark.WEIGHT), framework="pt", device="cpu") as weights:
        draft = {k: weights.get_tensor(k) for k in weights.keys()}
    cfg = dspark.profile()
    candidate = CpuDraft(site, cfg, draft, target.model.language_model.embed_tokens, head)
    torch.manual_seed(124)
    shape = (len(cfg["target_layer_ids"]), cfg["hidden_size"])
    prefix = torch.randn(HIT, *shape).bfloat16()
    features = [torch.cat([prefix, torch.randn(tail, *shape).bfloat16()]) for tail in (9, 17)]
    anchors, cold = [17, 31], []
    for branch, taps in enumerate(features):
        ids, trace = candidate(taps, anchors[branch])
        caches = [l.self_attn.attn.kv_cache.transpose(1, 2).flatten(0, 1).clone()
                  for l in candidate.draft.model.layers]
        cold.append((ids, trace["hidden"], caches))
    results = [mixed(candidate, features, anchors, order, cold) for order in ((0, 1), (1, 0))]
    save(output, dict(diagnostic=True, synthetic_features=True, mtp=lock, source=source,
                      history=HIT, suffixes=[9, 17], results=results))
    if not all(r["same_proposals"] and not any(r["max_kv_error"]) and r["max_hidden_error"] == 0
               for group in results for r in group):
        raise ValueError("Cold and mixed CPU draft differ. Inspect the private result.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "mtp", "site", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    torch.set_num_threads(4)
    run(**vars(p.parse_args()))
