"""Offline Mini + DSpark. Real weights, pinned sequential head and CPU sampling primitives."""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from tokenizers import Tokenizer
from transformers.cache_utils import DynamicCache

from cdna2 import dspark, dspark_cpu, hf_reference
from cdna2.compat import check_release
from cdna2.io import digest, save, sha
from cdna2.models import MINI, checkpoint_check, models
from cdna2.runtime import source_dir
from scripts.dspark_trajectories import Greedy, PackedCPU
from scripts.mini_dspark_stage import prepare
from scripts.prefetch_forward import MappedCheckpoint


def pinned_head(root):
    """Use both pinned sampler methods, replacing only the Gumbel device kernel."""
    check_release(root)
    ns = dict(torch=torch, gumbel_sample=cpu_gumbel)
    for path, cls, method in (
        ("models/inkling2/speculator.py", "Inkling2DSparkSpeculator", "_sample_sequential"),
        ("v1/worker/gpu/spec_decode/dspark/speculator.py", "DSparkSpeculator", "_sample_logits"),
    ):
        src = root / "vllm" / path
        owner, = [n for n in ast.parse(src.read_bytes()).body if isinstance(n, ast.ClassDef) and n.name == cls]
        fn, = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == method]
        tree = ast.parse("from __future__ import annotations")
        tree.body.append(fn)
        exec(compile(tree, str(src), "exec"), ns)
    return type("Head", (), {n: ns[n] for n in ("_sample_sequential", "_sample_logits")})


def cpu_gumbel(logits, idx, temperature, seeds, pos, *, apply_temperature, is_drafting,
               logits_cache, logits_cache_col, logits_cache_row_mapping, bias, use_fp64):
    # Test the pre-temperature buffer, including non-contiguous request maps.
    assert is_drafting and apply_temperature and bias is None and logits_cache_row_mapping is None
    assert logits.dtype == logits_cache.dtype == torch.bfloat16 and logits.isfinite().all()
    assert (temperature[idx] == 1).all() and len(idx.unique()) == len(idx)
    col = int(logits_cache_col)
    logits_cache[idx, col] = logits
    ids = []
    for row, seed, offset in zip(logits, seeds[idx], pos, strict=True):
        # CPU draws here can ignore the upper 32 bits of manual_seed. Mix
        # both inputs into the low word, independently of batch order.
        # The odd multiplier preserves distinct 32-bit seeds at fixed pos.
        key = ((int(seed) * 0x9E3779B1) ^ int(offset)) & 0xffffffff
        rng = torch.Generator().manual_seed(key)
        noise = torch.empty_like(row, dtype=torch.float64).exponential_(generator=rng)
        ids.append((row.double() - noise.log()).argmax())
    return torch.stack(ids)


def proposals(Head, engine, taps, anchors, slots, seeds, probabilistic):
    """Use a shared committed prefix and private 8-token blocks for 1 or 4 anchors."""
    m, n, b = engine.draft, len(taps), len(anchors)
    # Share only full pages. Copy partial pages to each private tail.
    pages, rem = divmod(n, 32)
    private = (rem+8+31)//32
    count = pages + b*private
    table = torch.cat([torch.arange(pages).expand(b, -1),
                       torch.arange(pages, count).view(b, private)], 1)
    pos = torch.arange(n)
    query = n + torch.arange(8).expand(b, -1)
    mapping = table.gather(1, query//32)*32 + query%32
    assert len(mapping.unique()) == 8*b and mapping.min() >= n
    md = NS(slot_mapping=mapping.flatten(), block_table=table, seq_lens=torch.full((b,), n+8))
    engine.mixes = []
    caches = []
    for layer in m.model.layers:
        a = layer.self_attn
        a.cu_seqlens_q = torch.arange(b+1, dtype=torch.int32)*8
        a.attn.kv_cache = taps.new_zeros(count, 8, 32, 256)
        caches.append(a.attn.kv_cache)
        engine.md[a.attn.layer_name] = md
    m.precompute_and_store_context_kv(taps.flatten(1), pos, [pos]*3)
    for cache in caches:
        if rem:
            for tail in table[1:, pages]:
                cache[tail, :, :rem].copy_(cache[pages, :, :rem])
    committed = [c[:pages].clone() for c in caches]
    ids = torch.zeros(b, 8, dtype=torch.long)
    ids[:, 0] = anchors
    hidden = m(ids.flatten(), query.flatten())
    head = Head()
    head.model = m
    head.num_speculative_steps = 7
    head.sample_indices = torch.arange(b*8).view(b, 8)[:, 1:].flatten()
    head.f_rnn = m.compute_f_rnn(taps[-1:].flatten(1).expand(b, -1).contiguous())
    head.sample_idx_mapping = slots.repeat_interleave(7)
    head.sample_pos = query[:, 1:].flatten()
    head.input_buffers = NS(input_ids=ids.flatten())
    head._anchor_idx = torch.arange(b)*8
    head.draft_tokens = torch.full((b, 7), -1, dtype=torch.long)
    head._maybe_predict_acceptance = lambda *args: None
    head._step_cols = torch.arange(7)
    head._d2t_scatter_index = head.draft_watermarker = None
    head.use_fp64_gumbel = True
    head.seeds, head.temperature = seeds, torch.ones(len(seeds))
    head.draft_logits = None
    if probabilistic:
        head.draft_logits = NS(values=taps.new_full((len(seeds), 7, m.config.vocab_size), torch.nan),
                               row_mapping=None)
    head._sample_sequential(b, hidden)
    for prefix, cache in zip(committed, caches, strict=True):
        assert torch.equal(prefix, cache[:pages]) and cache.dtype == torch.bfloat16
    tokens = head.draft_tokens
    assert (tokens >= 0).all() and (tokens < m.config.vocab_size).all()
    if not probabilistic:
        return tokens, None
    logits = head.draft_logits.values[slots]
    assert logits.isfinite().all()
    return tokens, logits.double().softmax(-1)


def verify_one(p, q, token, rng):
    """Standard rejection at T=1. q=None denotes a deterministic proposal."""
    if q is None:
        q = torch.zeros_like(p)
        q[token] = 1
    assert q[token] > 0
    accepted = torch.minimum(p, q)
    residual = (p-q).clamp_min(0)
    overlap = accepted.sum()
    # Check the whole output distribution, not just the proposed ID.
    torch.testing.assert_close(overlap + residual.sum(), p.new_tensor(1.), atol=1e-11, rtol=0)
    if residual.sum() > 0:
        torch.testing.assert_close(accepted + (1-overlap)*residual/residual.sum(), p, atol=1e-11, rtol=0)
    if torch.rand((), generator=rng, dtype=torch.float64) * q[token] < p[token]:
        return token, True
    return int(torch.multinomial(residual, 1, generator=rng)), False


class TargetCache(DynamicCache):
    """Quantise each new K and V once, storing the dequantised BF16 values for HF."""
    def __init__(self, config, mixed):
        super().__init__(config=config)
        self.mixed = mixed
        self.writes = []

    @staticmethod
    def restored(x):
        assert x.dtype == torch.bfloat16 and x.shape[1] == 8 and x.shape[-1] == 128
        scale = (x.float().abs().amax(-1, keepdim=True)/127).clamp_min(1e-6)
        y = x.float()*scale.reciprocal()
        codes = torch.where(y < 0, y-.5, y+.5).clamp(-127, 127).to(torch.int8)
        return (codes.float()*scale).bfloat16()

    def update(self, k, v, layer_idx, *args, **kwargs):
        if not self.is_sliding[layer_idx]:
            self.writes.append(layer_idx)
            if self.mixed:
                k, v = self.restored(k), self.restored(v)
        return super().update(k, v, layer_idx, *args, **kwargs)


def replay(target, engine, head, prompt, mixed, probabilistic, seed, cap):
    cache = TargetCache(target.text.config, mixed)
    rng = torch.Generator().manual_seed(seed)
    seeds = torch.arange(seed+7, seed+11)

    def forward(ids):
        states, tops, returned = target.forward(ids, cache)
        assert returned is cache and cache.writes == [5, 11, 17, 29, 35, 41, 47, 23]
        cache.writes.clear()
        logits = target.model.logit_softcap(target.model.lm_head(states[-1:, -1]).float())[0]
        assert tops[-1] == int(logits.argmax())
        return states, logits.double().softmax(-1)

    taps, initial = forward(prompt)
    emitted = [int(torch.multinomial(initial, 1, generator=rng))]
    blocks, rejects, bonus, verified, accepted = [], 0, 0, 0, 0
    while len(emitted) < cap:
        anchor = torch.tensor(emitted[-1:])
        assert cache.get_seq_length() == len(taps) == len(prompt)+len(emitted)-1
        tokens, probs = proposals(head, engine, taps, anchor, torch.tensor([2]), seeds, probabilistic)
        if not blocks:
            # Reorder the request states and change the other three anchors.
            slots = torch.tensor([1, 3, 2, 0])
            anchors = (anchor + torch.tensor([1, 2, 0, 3])) % engine.draft.config.vocab_size
            other, batch = proposals(head, engine, taps, anchors, slots, seeds, probabilistic)
            # Different GEMM batch shapes can round BF16 logits differently.
            # Compare two identical-size batches for exact isolation and
            # measure the single-vs-batched difference separately.
            anchors[[0, 1, 3]] += 1
            perm = torch.tensor([2, 0, 3, 1])
            changed, again = proposals(head, engine, taps, anchors[perm] % engine.draft.config.vocab_size,
                                       slots[perm], seeds, probabilistic)
            assert torch.equal(other[2], changed[0])
            batch_match = int((tokens[0] == other[2]).sum())
            batch_tv = None
            if probabilistic:
                assert torch.equal(batch[2], again[0])
                batch_tv = float((probs[0]-batch[2]).abs().sum(-1).max()/2)
        count = 0
        # Serial target oracle. Only committed tokens enter its cache, so the
        # next block starts from the recovered token, never a rejected suffix.
        for i in range(8):
            states, p = forward(emitted[-1:])
            taps = torch.cat([taps, states])
            if i == 7:
                emitted.append(int(torch.multinomial(p, 1, generator=rng)))
                bonus += 1
                break
            token, ok = verify_one(p, None if probs is None else probs[0, i], int(tokens[0, i]), rng)
            verified += 1
            emitted.append(token)
            if not ok:
                rejects += 1
                break
            accepted += 1
            count += 1
            if len(emitted) == cap:
                break
        blocks.append(count)
    assert len(emitted) == 1+accepted+rejects+bonus == cap and accepted+rejects == verified
    return dict(emitted=cap, accepted=accepted, rejected=rejects, bonus=bonus,
                accepted_by_block=blocks, output_digest=digest(emitted),
                batch_match=batch_match, max_batch_tv=batch_tv)


@torch.inference_mode()
def run(args):
    if not __debug__ or args.output.exists() or not 8 <= args.tokens <= 128:
        raise ValueError("Run with assertions, a fresh output and 8-128 continuation tokens")
    sites = prepare(args.builds, bf16_only=args.bf16_only)
    torch.set_num_threads(6)
    head = pinned_head(args.root)
    lock = dspark.verify_draft(args.mtp)
    if checkpoint_check(args.checkpoint, hash_weights=True):
        raise ValueError("Invalid Mini checkpoint")
    hf_reference.check_rounding(torch, "cpu")
    shard, = [f for f in models()[MINI]["files"] if f["name"].startswith("model-")]
    projection = None
    if args.library:
        if sha(args.library) != "890de7b28eeba3a39195edc367d7ecba0d8b7abbc2fcfa0970d9073112faa791":
            raise ValueError("Unverified CPU projection library")
        projection = PackedCPU(args.library, 6)
    try:
        bank = MappedCheckpoint(args.checkpoint / shard["name"], None)
        model, _, source = hf_reference.load(torch, args.checkpoint, bank, "cpu", cpu_projection=projection)
        target = Greedy(model)
        tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
        report = dict(device_execution=False, builds=sites, torch=torch.__version__, script=sha(__file__),
                      target=shard["sha256"], draft=lock["sha256"], source=source, temperature=1.,
                      cases={}, complete=False)
        for arm in (("bf16",) if args.bf16_only else ("int8", "bf16")):
            engine, weights = dspark_cpu.load_draft(args.mtp, args.builds/arm/"site",
                                                   target.text.embed_tokens, model.lm_head.weight)
            del weights
            prompts = {name: tokenizer.encode(prompt, add_special_tokens=False).ids
                       for name, prompt in dspark_cpu.PROMPTS.items()}
            # A shared full draft page, a private partial one, and an eight-row
            # query straddling both the 32- and 64-token page boundaries.
            prompts["boundary"] = (prompts["prose"]*64)[:61]
            for name, ids in prompts.items():
                for sampler in ("probabilistic", "greedy"):
                    key = f"{arm}/{name}/{sampler}"
                    result = replay(target, engine, head, ids, arm == "int8", sampler == "probabilistic",
                                    args.seed, args.tokens)
                    print(key, result, flush=True)
                    report["cases"][key] = dict(result, prompt_tokens=len(ids))
                    save(args.output, report)
            del engine
        report["complete"] = True
        save(args.output, report)
    finally:
        if projection is not None:
            projection.pool.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--checkpoint", type=Path, default=Path("staging/mini-fcd43a4"))
    cli.add_argument("--mtp", type=Path, default=Path("staging/dspark-mini-mtp"))
    cli.add_argument("--root", type=Path, default=source_dir())
    cli.add_argument("--library", type=Path)
    cli.add_argument("--bf16-only", action="store_true", help="Replay the serving build without an INT8 site")
    cli.add_argument("--tokens", type=int, default=16)
    cli.add_argument("--seed", type=int, default=1217)
    run(cli.parse_args())
