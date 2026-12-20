"""Run the real timing loops with CPU PyTorch, recorded launches and fake events.

No simulator is used for accuracy claims. Arithmetic is tested separately with
the Triton interpreter. This rehearsal checks arguments, mutation and replay.
"""
from contextlib import contextmanager
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from cdna2 import linear_timing as linear, verifier, verifier_device
from scripts.verifier_select import stats


class Graph:
    active = None

    def __init__(self):
        self.operations = []

    @classmethod
    def submit(cls, operation):
        if cls.active is not None:
            cls.active.operations.append(operation)
        else:
            operation()

    def replay(self):
        assert self.operations
        for op in self.operations:
            op()


@contextmanager
def capture(graph):
    assert Graph.active is None
    Graph.active = graph
    try:
        yield
    finally:
        Graph.active = None


class Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            Graph.submit(lambda: self.fn(grid, *args, **kwargs))
        return launch


def host(fn):
    def invoke(*args, device, **kwargs):
        assert device == "cuda"
        return fn(*args, device="cpu", **kwargs)
    return invoke


def fake_event(**kwargs):
    return NS(record=lambda: None, synchronize=lambda: None, elapsed_time=lambda end: 1.0)


def cdiv(n, d):
    return (n + d - 1) // d


def plan(grid, ids, slots, owners, end, R, **kw):
    assert grid == (R,) and ids.numel() == R
    flat = ids.flatten().tolist()
    groups = {}
    for i, e in enumerate(flat):
        groups.setdefault(e, []).append(i)
    order, experts = [R] * (16 * R), [-1] * R
    for e, items in groups.items():
        first = items[0]
        experts[first] = e
        order[first*16:first*16+len(items)] = items
    slots.copy_(torch.tensor(order))
    owners.copy_(torch.tensor(experts))
    end.fill_(16 * R)


def aligned(ids, bm, n, mapping, **kwargs):
    r = ids.numel()
    assert bm == 16 and n == mapping.numel() == 128
    route = [torch.empty(k, dtype=torch.int32) for k in (16*r, r, 1)]
    Graph.submit(lambda: plan((r,), ids, *route, R=r))
    return route


def project(x, weight, scales, peak, den, route, r, repeat):
    result = torch.empty((r, 2304), dtype=torch.bfloat16)
    # The first owner is always a real expert. Encode routing changes and
    # projection order in the output so stale replay can be detected.
    result.fill_(int(route[1][0]) + repeat)
    return result


def expert(grid, act, w, scales, peaks, amax, den, slots, owners, end, out, r, **opts):
    repeat = opts["REPEAT"]
    assert grid == (r, 72) and act.shape == (r // repeat, opts["K"])
    assert opts["BK"] in (64, 128) and opts["N"] == out.shape[1] == 2304
    assert opts["num_warps"] == 2 and opts["LOADER"] == 2
    out.fill_(int(owners[0]) + repeat)


def projection(x, w, dtype):
    return x[..., :1].expand(*x.shape[:-1], w.shape[-2]).to(dtype).contiguous()


def dense(grid, x, w, out, t, n, k, bm, bn, split, **opts):
    assert grid == (cdiv(n, bn), 1, cdiv(k, 1024) if split else 1)
    assert x.shape == (t, k) and w.shape == (n, k)
    assert out.shape == ((cdiv(k, 1024), t, n) if split else (t, n))
    out.copy_(x[..., :1])


def add(grid, partial, y, mn, groups, block):
    assert grid == (cdiv(mn, block),) and y.numel() == mn and partial.numel() == groups * mn
    y.copy_(partial[0])


def grouped(grid, x, w, out, t, n, k, bm, bn, bk, **opts):
    assert grid == (len(x), 1, cdiv(n, bn)) and x.shape == (len(x), t, k)
    assert out.shape == (len(x), t, n) and w.shape == (len(x), n, k)
    out.copy_(x[..., :1])


def run():
    torch.set_num_threads(1)
    torch.manual_seed(verifier.SEED)
    proxy = NS(**{k: getattr(torch, k) for k in ("bfloat16", "float16", "float32", "int32", "int16",
               "empty_like", "randn_like", "cat", "equal", "isfinite", "manual_seed")},
               empty=host(torch.empty), arange=host(torch.arange), tensor=host(torch.tensor), randn=host(torch.randn),
               cuda=NS(CUDAGraph=Graph, graph=capture, Event=fake_event))
    modules = {
        "vllm.triton_utils": NS(triton=NS(cdiv=cdiv)),
        "cdna2_inkling.ops.linear": NS(_k_group_kernel=Kernel(dense), _k_group_sum_kernel=Kernel(add),
                                      linear_k_groups=projection),
        "cdna2_inkling.ops.loop": NS(_grouped_linear_kernel=Kernel(grouped), grouped_linear=projection),
        "cdna2_inkling.ops.cdna2": NS(_quantize_rows=Kernel(lambda *a, **kw: None), project=project),
        "vllm.model_executor.layers.fused_moe.moe_align_block_size": NS(moe_align_block_size=aligned),
    }
    ns = {key: Kernel(expert) for key in ("_grouped_mm", "_thin_mm", "_packed_mm")}
    ns["_verify_plan"] = Kernel(plan)
    counts = [0, 0]
    with patch.dict(sys.modules, modules):
        for tokens in (8, 16):
            for nv in (True, False):
                for pattern in verifier.PATTERNS:
                    row = verifier_device.measure(proxy, ns, [(None,)*4]*2, tokens, pattern, nv)
                    assert not row["rejected"]
                    counts[0] += len(stats(row, "ms", verifier.expert_arms(nv), "control"))
            for s, n, k, fp in linear.shapes():
                row = linear.measure(proxy, s, n, k, torch.float32 if fp else torch.bfloat16, tokens)
                assert not row["rejected"]
                names = ["-".join(map(str, p)) for p in linear.launches(s, n)]
                counts[1] += len(stats(row, "us", names, names[0]))
    return dict(device_execution=False, simulated_expert_arms=counts[0], simulated_linear_launches=counts[1])


if __name__ == "__main__":
    print(run())
