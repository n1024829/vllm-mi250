"""Bounded sparse cache execution and long-prefix CPU comparisons."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from vllm_cdna2.io import save
from vllm_cdna2.models.mistral5 import mistral5 as fixtures
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5.mistral5_probe import compare, fingerprint, load, sub


def index_inputs(x, t, dsa):
    def norm(a, key):
        return F.layer_norm(
            a.float(), (a.shape[-1],), t[key + ".weight"].float(), t[key + ".bias"].float(), dsa["norm_eps"]
        ).to(cpu.BF)

    q = cpu.linear(norm(x, "q_input_norm"), t, "wq_b").view(dsa["n_heads"], dsa["head_dim"])
    k = norm(cpu.linear(x, t, "wk"), "k_norm")
    return q, cpu.linear(x, t, "weights_proj")[0], cpu.fp8_rows(k)


class SparseHistory:
    """Preallocated single-request cache. Append overwrites any rejected suffix."""

    def __init__(self, capacity, dsa):
        self.dsa = dsa
        self.fp8 = dsa["fp8_kv_cache"]
        self.index = torch.empty(capacity, 132, dtype=torch.uint8)
        self.kv = (
            torch.empty(capacity, 528, dtype=torch.uint8)
            if self.fp8
            else torch.empty(capacity, 512, dtype=cpu.BF)
        )
        self.end = 0

    def __len__(self):
        return self.end

    def rollback(self, prefix):
        if type(prefix) is not int or not 0 <= prefix <= self.end:
            raise ValueError("Invalid sparse prefix")
        self.end = prefix

    def attend(self, x, t, q, kv):
        if self.end >= len(self.index) or kv.shape != (1, 512) or len(x) != 1:
            raise ValueError("Sparse cache capacity or shape mismatch")
        iq, weights, key = index_inputs(x, sub(t, "indexer."), self.dsa)
        self.index[self.end] = key[0]
        self.kv[self.end] = (cpu.fp8_rows(kv) if self.fp8 else kv)[0]
        end = self.end + 1
        if end > self.dsa["topk"]:
            ids = fast.sparse_indices(iq, weights, self.index, self.dsa["topk"], end)
        else:
            ids = torch.arange(end)
        y = self.gather(q, ids, end)
        self.end = end
        return y

    def gather(self, q, ids, end):
        if self.fp8:
            return cpu.sparse_mqa(q, self.kv, ids, end)
        if (
            ids.ndim != 1
            or not len(ids)
            or (ids < 0).any()
            or (ids >= end).any()
            or ids.unique().numel() != len(ids)
            or not 0 < end <= len(self.kv)
        ):
            raise ValueError("Bad BF16 sparse indices")
        k, v = self.kv[ids].float().chunk(2, -1)
        return ((q.float() @ k.T / q.shape[-1] ** 0.5).softmax(-1) @ v).to(cpu.BF)


def check(cfg, t, draft, lengths):
    """Compare bounded index selection and attention to chronological controls."""
    dsa = cfg["mtp"]["dsa"] if draft else cfg["dsa"]
    gen = torch.Generator().manual_seed(801)
    x = torch.randn(1, cfg["dim"], generator=gen).to(cpu.BF)
    q = cpu.linear(x, t, "wq").view(cfg["n_heads"], 256)
    kv = torch.cat([cpu.linear(x, t, p) for p in ("wk", "wv")], -1)
    iq, weights, _ = index_inputs(x, sub(t, "indexer."), dsa)
    cache = SparseHistory(max(lengths) + 1, dsa)
    results = []
    for end in lengths:
        for start in range(cache.end, end - 1, 2048):
            count = min(2048, end - 1 - start)
            keys = torch.randn(count, 128, generator=gen).to(cpu.BF)
            values = torch.randn(count, 512, generator=gen).to(cpu.BF)
            cache.index[start : start + count] = cpu.fp8_rows(keys)
            cache.kv[start : start + count] = values if draft else cpu.fp8_rows(values)
        cache.end = end - 1
        start = perf_counter()
        y = cache.attend(x, t, q, kv)
        elapsed = perf_counter() - start
        ids = fast.sparse_indices(iq, weights, cache.index, dsa["topk"], end)
        baseline = cpu.sparse_indices(iq, weights, cache.index, dsa["topk"], end)
        compare(ids, baseline)
        # Chronological order provides a separate FP32 softmax control.
        rows = cache.kv[baseline.sort().values]
        k, v = (rows.float() if draft else cpu.unpack_rows(rows)).chunk(2, -1)
        ref = (q.float() @ k.T / 16).softmax(-1) @ v
        torch.testing.assert_close(y.float(), ref, atol=2e-5, rtol=0.005)
        cache.attend(-x, t, q, -kv)
        cache.rollback(end - 1)
        compare(cache.attend(x, t, q, kv), y)
        results.append(
            dict(
                length=end,
                selected=len(ids),
                positions=fingerprint(ids),
                output=fingerprint(y),
                max_abs=float((y.float() - ref).abs().max()),
                seconds=elapsed,
                cache_bytes=end * (132 + cache.kv.shape[1] * cache.kv.element_size()),
            )
        )
        print("draft" if draft else "target", end, "passed", flush=True)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("nano", "flash"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists() or not __debug__:
        cli.error("Use assertions and a fresh path")
    torch.set_num_threads(2)
    with torch.inference_mode():
        root = Path("staging/mistral5") / args.name
        cfg, w, manifest = store.load(root, args.name)
        _, lock = fixtures.fixture(args.name)
        lengths = (8192, 32768, 131072, 262144)
        target = fast.prepare(sub(load(root, lock), "layers.5.attention."))
        draft = fast.prepare(sub(w, "mtp_layers.0.attention."))
        save(
            args.output,
            dict(
                model=args.name,
                synthetic_prefix=True,
                revision=manifest["revision"],
                target=check(cfg, target, False, lengths),
                draft=check(cfg, draft, True, lengths),
            ),
        )
