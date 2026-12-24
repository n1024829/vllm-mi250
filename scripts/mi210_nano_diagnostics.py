"""Checkpoint-free gfx90a parity checks. Run each case in a fresh, offline container."""

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


class Yield(Exception):
    """Not enough time to start another comparison."""


def checkpoint(start, deadline, end, now, monotonic, *, boundary=False):
    require(0 < deadline - start <= 600 and start <= now < deadline and monotonic < end, "Deadline")
    if boundary and min(deadline - now, end - monotonic) < 90:
        raise Yield


def difference(torch, actual, reference):
    require(actual.keys() == reference.keys(), "Missing result")
    for name, expected in reference.items():
        value = actual[name]
        require(value.shape == expected.shape and value.dtype == expected.dtype, "Changed result layout")
        require(torch.isfinite(expected).all(), "Nonfinite reference")
        a, b = (x.contiguous().view(torch.uint8).flatten() for x in (value, expected))
        if not torch.equal(a, b):
            bad = (a != b).nonzero().flatten()
            i = int(bad[0])
            return dict(tensor=name, changed_bytes=len(bad), byte=i, expected=int(b[i]), actual=int(a[i]))
    return None


def compare(torch, name, run, check):
    check(boundary=True)
    reference = run(False)
    check()
    actual = run(True)
    check()
    drift = difference(torch, actual, reference)
    require(difference(torch, run(False), reference) is None, "Rollback failed")
    check()
    emit(probe=name, difference=drift, rollback="passed")
    return drift is None


# Replace the checkpoint computations only. Keep the real controller, replay,
# slot indexing, page writes and cache invalidation under test.
ENDS = (
    126,
    127,
    128,
    129,
    130,
    131,
    132,
    133,
    2047,
    2048,
    2049,
    2050,
    2051,
    2052,
    2053,
    4095,
    4096,
    126,
    127,
    128,
)


def graph(torch, check, enabled, first, device="cuda"):
    from vllm_cdna2.models.mistral5_nano import decode_graph, model, ordered_graph, sparse

    kinds = {i: k for i, k, _ in decode_graph.layers()}
    gdp = next(i for i, k in kinds.items() if k == "M")
    attn = next(i for i, k in kinds.items() if k == "*")
    t = SimpleNamespace(
        candidate=True,
        tp=1,
        draft=False,
        reduce=None,
        model=SimpleNamespace(ordered=object(), serial_projections=True, observer=None),
        lm_head=SimpleNamespace(weight=torch.ones(1, device=device)),
        pool=(
            torch.zeros(3, 3, 3072, dtype=torch.bfloat16, device=device),
            torch.zeros(3, 3072, dtype=torch.bfloat16, device=device),
        ),
        pages=sparse.Paged(torch.zeros(33, 256, 660, dtype=torch.uint8, device=device), False),
    )
    t.lookup = lambda i: (t.pool, t.meta) if kinds[i] == "M" else (t.pages, t.batch)
    t._logits = t._eager_logits = lambda x: x[:, :32].float() * t.lm_head.weight

    def step(bank, prefix, x, history, state):
        y = x + history[0] + state * 0.5
        return y, torch.cat((history[1:], x)), y

    def forward(bank, x, lookup, reduce):
        pages, batch = lookup(attn)
        pages.write(batch, x[:, :128], x[:, :512])
        table = batch.table.index_select(0, batch.requests.long())
        x = x + (table[:, :1] + batch.ends[:, None] % 127).bfloat16()
        pool, meta = lookup(gdp)
        if isinstance(meta, torch.Tensor):
            recurrent = getattr(ordered_graph, "recurrent_rows", None) or ordered_graph.recurrent_one
            return recurrent(bank, "", x, pool, meta)
        return model.gdp(bank, "", x, pool, meta)

    ctrl = decode_graph.DecodeGraph()
    results = {}
    with patch.object(model, "target", forward), patch.object(model, "gdp_window", step):
        for i, end in enumerate(ENDS):
            check()
            slot = first if i % 2 == 0 else 3 - first
            if end == 131:
                t.pool = tuple(v.clone() for v in t.pool)
            if end == 2051:
                t.pages = sparse.Paged(t.pages.cache.clone(), False)
            if end == 4095:
                for v in t.pool:
                    v[slot].fill_(7)
            pages = list(range(1, 17)) if slot == 1 else list(range(32, 16, -1))
            dst = pages[(end - 1) // 256] * 256 + (end - 1) % 256
            t.batch = sparse.Batch(
                torch.tensor([pages], device=device, dtype=torch.int32),
                torch.tensor([dst], device=device),
                torch.zeros(1, device=device, dtype=torch.int32),
                torch.tensor([end], device=device, dtype=torch.int32),
                end,
            )
            t.batch.is_prefilling = torch.tensor([False])
            t.meta = SimpleNamespace(
                num_prefills=0,
                num_decodes=1,
                spec_state_indices_tensor=None,
                non_spec_state_indices_tensor=torch.tensor([slot], device=device),
                non_spec_token_indx=None,
                non_spec_query_start_loc=torch.tensor([0, 1]),
                has_initial_state=None,
            )
            x = torch.full((1, 3072), i + 1, dtype=torch.bfloat16, device=device)
            if enabled:
                before = ctrl.replay_count
                head = ctrl.head
                previous = head.calls if head else 0
                y = ctrl(t, x)
                logits = ctrl.logits(t, y)
                evicted = end in (131, 2051)
                if evicted:
                    require(ctrl.body is None and ctrl.head is None, "Stale graph")
                else:
                    capacity = 128 if end <= 128 else 2048 if end <= 2048 else 4096
                    require(ctrl.inputs.limit == capacity, "Wrong graph capacity")
                    require(ctrl.head.calls == previous + int(head is not None), "Vocabulary replay")
                warm = end in (126, 129, 132, 2049, 2052)
                require(ctrl.replay_count - before == int(not (warm or evicted)), "Replay dispatch")
            else:
                y = forward(t.model, x, t.lookup, None)
                logits = t._logits(y)
            results[f"hidden-{i}"] = y
            results[f"logits-{i}"] = logits
            results[f"state-{i}"] = t.pool[1].clone()
            results[f"history-{i}"] = t.pool[0].clone()
        results["cache"] = t.pages.cache
        if enabled:
            ctrl.invalidate()
    return results


def recurrence(torch, check, enabled, n):
    from vllm_cdna2.models.mistral5_nano import ordered_device, prefill

    gen = torch.Generator().manual_seed(216 + n)
    state = torch.randn(24, 64, 128, generator=gen).cuda()
    q, k, v = (
        torch.randn(n, *shape, generator=gen).bfloat16().cuda() for shape in ((3072,), (9216,), (24, 3, 64))
    )
    q[2, :128].zero_()
    k[3, 128:256].zero_()
    beta, decay = (torch.randn(n, *shape, generator=gen).sigmoid().cuda() for shape in ((24, 3), (24,)))
    original = state.clone()
    if enabled:
        y, final = prefill.recurrent_chunk(state, q, k, v.contiguous().view(n, -1), beta, decay)
    else:
        outputs = []
        final = state
        for i in range(n):
            if i % 16 == 0:
                check()
            row, final = ordered_device.recurrent(
                final, q[i].view(24, 128), k[i].view(24, 3, 128), v[i], beta[i], decay[i], divide=True
            )
            outputs.append(row)
        y = torch.stack(outputs)
    require(torch.equal(original.view(torch.int32), state.view(torch.int32)), "Premature GDP commit")
    return dict(readout=y, state=final)


def attention_fixture(torch):
    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import sparse

    gen = torch.Generator().manual_seed(216)
    table = torch.tensor([[2, 1] + [-1] * 7, list(range(11, 2, -1))], dtype=torch.int32)
    ends = torch.tensor([*range(249, 258), *range(2043, 2050), 0], dtype=torch.int32)
    req = torch.tensor([0] * 9 + [1] * 7 + [-1], dtype=torch.int32)
    slots = table[req.long(), (ends - 1) // 256].long() * 256 + (ends - 1) % 256
    slots[-1] = -1
    batch = sparse.Batch(table, slots, req, ends, 2049)
    pages = sparse.Paged(torch.full((12, 256, 660), 255, dtype=torch.uint8), False)
    for r, n in enumerate((248, 2042)):
        pos = torch.arange(n)
        block = table[r, pos // 256].long()
        pages.kv[block, pos % 256] = cpu.fp8_rows(torch.randn(n, 512, generator=gen).bfloat16())
        pages.keys[block, pos % 256] = 0
        pages.scales[block, pos % 256] = 1
    q, kv = (torch.randn(len(ends), *shape, generator=gen).bfloat16() for shape in ((16, 256), (512,)))
    iq = torch.ones(len(ends), 4, 128, dtype=torch.bfloat16)
    key = torch.zeros(len(ends), 128, dtype=torch.bfloat16)
    key[-2, 0] = 1
    weights = torch.ones(len(ends), 4, dtype=torch.bfloat16)
    return batch, pages, (q, kv, iq, key, weights)


def attention(torch, enabled):
    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import candidate, sparse

    batch, original, inputs = attention_fixture(torch)
    pages = sparse.Paged(original.cache.cuda(), False)
    _, kv, _, key, _ = inputs
    original.write(batch, key, kv)
    m = sparse.Batch(
        *(t.cuda() for t in (batch.table, batch.slots, batch.requests, batch.ends)), batch.maximum
    )
    q, kv, iq, key, weights = (v.cuda() for v in inputs)
    ordered = object.__new__(candidate.Ordered)
    ordered.fuse_softmax = False
    ordered.prefill, ordered.prefill_count = enabled, 0
    ordered.lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float().cuda()
    y = ordered.attend(pages, m, q, kv, iq, key, weights)
    require(ordered.prefill_count == int(enabled), "Prefill dispatch")
    require(torch.equal(original.cache, pages.cache.cpu()), "FP8 cache write")
    ids = pages.select(m, iq, weights)
    require(ids[-2].tolist() == [2048, *range(2047)], "Unstable sparse cutoff")
    require(not y[-1].any(), "Poisoned padding")
    return dict(attention=y, cache=pages.cache, selection=ids)


def scores(torch, enabled, device="cuda"):
    from vllm_cdna2.models.mistral5_nano.ordered_attention import _score
    from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS
    from vllm_cdna2.models.mistral5_nano.prefill_attention import _product

    gen = torch.Generator().manual_seed(218)
    q = torch.randn(2, 16, 256, generator=gen).bfloat16().to(device)
    data = torch.randn(2, 512, 512, generator=gen).bfloat16().float().to(device)
    data[0, 256:] = torch.nan
    data[1, 257:] = torch.nan
    lengths = torch.tensor([256, 257], dtype=torch.int32, device=device)
    live = torch.arange(512, device=device)[None, :] < lengths[:, None]
    result = torch.full((2, 16, 512), torch.nan, device=device)
    if enabled:
        keys = data[:, :, :256].transpose(1, 2).contiguous()
        _product[(2, 16, 8)](q, keys, result, lengths, 512, True, **OPTS)
        require(not result[0, :, 256:].any() and not result[1, :, 320:].any(), "Skipped score tiles")
    else:
        _score[(2, 16)](q, data, result, lengths, 512, **OPTS)
    return dict(scores=result.masked_select(live[:, None, :]))


def router(torch, enabled):
    from vllm_cdna2.models.mistral5_nano.ordered_panel import router_logits
    from vllm_cdna2.models.mistral5_nano.ordered_router import ordered_route

    gen = torch.Generator().manual_seed(217)
    x = torch.randn(17, 3072, generator=gen).bfloat16().cuda()
    w = (torch.randn(512, 3072, generator=gen) / 64).bfloat16().cuda()
    x[0].zero_()
    bias = torch.zeros(512, device="cuda")
    bias[511] = 0.25
    scores, gains, ids = [], [], []
    for chunk in x.split(17 if enabled else 1):
        logits = router_logits(chunk, w)
        weight, index = ordered_route(logits, bias, vector_exp=True)
        scores.append(logits)
        gains.append(weight)
        ids.append(index)
    require(ids[0][0].tolist() == [511, *range(9)], "Stable tied routing")
    return dict(logits=torch.cat(scores), gains=torch.cat(gains), ids=torch.cat(ids))


def run(torch, case, check):
    if case == "graph":
        for slot in (1, 2):
            if not compare(torch, f"slot-{slot}", lambda enabled: graph(torch, check, enabled, slot), check):
                return False
        return True
    for n in (17, 504, 512):
        if not compare(torch, f"gdp-{n}", lambda enabled: recurrence(torch, check, enabled, n), check):
            return False
    for probe in (scores, attention, router):
        if not compare(torch, probe.__name__, lambda enabled: probe(torch, enabled), check):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--approved-synthetic", action="store_true", required=True)
    parser.add_argument("--case", choices=("graph", "prefill"), required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--stop-epoch", type=int, required=True)
    args = parser.parse_args()
    start = time.time()
    end = time.monotonic() + args.stop_epoch - start

    def check(*, boundary=False):
        checkpoint(start, args.stop_epoch, end, time.time(), time.monotonic(), boundary=boundary)

    check()
    require(
        not any(k.startswith("VLLM_CDNA2_NANO") for k in os.environ)
        and os.getenv("VLLM_CDNA2_ENABLE", "0") == "0"
        and os.getenv("TRITON_INTERPRET", "0") == "0"
        and "vllm_cdna2" not in sys.modules,
        "Inherited implementation or flags",
    )
    blob = args.wheel.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == args.sha256, "Wheel digest")
    os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
    os.environ["OMP_NUM_THREADS"] = "2"
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            z.extractall(folder)
        sys.path.insert(0, folder)
        import torch
        import triton

        import vllm_cdna2

        require(Path(vllm_cdna2.__file__).resolve().is_relative_to(folder), "Foreign package")
        require(
            torch.version.hip and triton.__version__ == "3.8.0" and torch.cuda.device_count() == 1,
            "ROCm stack",
        )
        gpu = torch.cuda.get_device_properties(0)
        require(
            ("MI210" in gpu.name or "MI250" in gpu.name) and gpu.gcnArchName.split(":")[0] == "gfx90a",
            "Device",
        )
        identity = dict(job=args.case, wheel=args.sha256, scope="synthetic")
        emit(
            **identity, arch=gpu.gcnArchName, gpu=gpu.name, torch=torch.__version__, triton=triton.__version__
        )
        try:
            with torch.inference_mode():
                ok = run(torch, args.case, check)
        except Yield:
            torch.cuda.synchronize()
            check()
            emit(**identity, status="overrun", at=int(time.time()))
            return 75
        torch.cuda.synchronize()
        check()
        emit(**identity, status="complete" if ok else "rejected", rollback="passed", at=int(time.time()))
        return 0 if ok else 1


if __name__ == "__main__":
    try:
        status = main()
    except Exception:
        traceback.print_exc()
        status = 2
    sys.exit(status)
