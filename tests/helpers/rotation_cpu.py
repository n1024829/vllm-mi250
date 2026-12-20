"""Check shape, pointers, invalidation and output reuse with mock launches on CPU."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from cdna2 import linear_rotation as study, linear_timing as linear
from cdna2.io import save
from scripts import verifier_harness as h


def run(widths=study.WIDTHS, shapes=None, budget=64*study.MIB):
    if not __debug__:
        raise ValueError("Enable assertions")
    proxy = NS(**{k: getattr(torch, k) for k in ("bfloat16", "float32", "int16", "empty_like",
              "randn_like", "cat", "equal", "manual_seed")}, empty=h.host(torch.empty), randn=h.host(torch.randn),
              cuda=NS(CUDAGraph=h.Graph, graph=h.capture, Event=h.fake_event))
    seen = Counter()

    def signal(x, w):
        return x[..., :1] + w.flatten()[0]

    def project(x, w, dtype):
        return signal(x, w).expand(*x.shape[:-1], w.shape[-2]).to(dtype).contiguous()

    def operation(check):
        def call(grid, x, w, out, *args, **kwargs):
            seen[w.data_ptr()] += 1
            check(grid, x, w, out, *args, **kwargs)
            out.copy_(signal(x, w))
        return h.Kernel(call)

    modules = {
        "vllm.triton_utils": NS(triton=NS(cdiv=h.cdiv)),
        "cdna2_inkling.ops.linear": NS(_k_group_kernel=operation(h.dense), _k_group_sum_kernel=h.Kernel(h.add),
                                      linear_k_groups=project),
        "cdna2_inkling.ops.loop": NS(_grouped_linear_kernel=operation(h.grouped), grouped_linear=project),
    }
    counts = Counter()
    with patch.dict(sys.modules, modules):
        for tokens in widths:
            for s, n, k, fp in shapes or linear.shapes():
                pair = []
                variants = len(list(linear.launches(s, n)))
                slots, size, reps = linear.rotation(s, n, k, budget)
                for rotating in (False, True):
                    torch.manual_seed(49)
                    seen.clear()
                    arm = linear.measure(proxy, s, n, k, torch.float32 if fp else torch.bfloat16, tokens,
                                         ring_bytes=budget, rotate=rotating)
                    assert not arm["rejected"] and len(seen) == (slots if rotating else 1)
                    # One uncaptured launch followed by two checks and 15 timed replays.
                    visits = variants * 17 * reps // len(seen)
                    assert sorted(seen.values()) == [visits]*(len(seen)-1) + [visits+variants]
                    counts["mock_calls"] += sum(seen.values())
                    counts["variants"] += variants
                    pair.append(arm)
                assert not study.compare(*pair, budget)["changed"] and size >= budget
                counts["pairs"] += 1
    return dict(device_execution=False, budget=budget, **counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    summary = run()
    save(args.output, summary)
    print(summary)
