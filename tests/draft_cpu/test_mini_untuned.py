"""CPU contracts for the teacher-consistent untuned Mini target reader."""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_cdna2.catalog import DATA


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def readers():
    root = DATA.parent / "kernels/common/attention"
    triton = SimpleNamespace(
        jit=lambda fn=None, **kw: fn if fn is not None else (lambda f: f),
        cdiv=lambda a, b: -(-a // b),
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(
            sys.modules,
            "vllm.triton_utils",
            SimpleNamespace(triton=triton, tldevice=None, tl=SimpleNamespace(constexpr=int)),
        )
        mp.setitem(sys.modules, "vllm.utils.platform_utils", SimpleNamespace(num_compute_units=lambda: 104))
        yield load_module(root / "untuned.py"), load_module(root / "parity.py")


def test_target_plan_is_unsplit_only_for_stock_reader(readers):
    untuned, parity = readers
    args = (False, 1, 1, 24, 8, 1024)
    # Stock target decode uses the prefill reader; the split planner and
    # draft behaviour remain available for draft block attention.
    assert untuned.plan_target_decode_attention(*args) == 0
    assert untuned.plan_decode_attention(*args) == 26
    # The default parity reader keeps its logical-tile split plan unchanged.
    assert parity.plan_target_decode_attention(*args) == parity.plan_decode_attention(*args) == 26


def test_untuned_target_decode_matches_teacher_tile(readers, monkeypatch):
    untuned, _ = readers
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            def capture(*args, **opts):
                launches.append((grid, opts["BLOCK_Q"] * opts["BLOCK_H"], opts["num_warps"], opts["SPLIT"]))

            return capture

    monkeypatch.setattr(untuned, "_rel_attention_kernel", Kernel())
    monkeypatch.setattr(untuned, "gate_sink", lambda *args: None)

    def call(n):
        q = torch.zeros(n, 24, 128, dtype=torch.bfloat16)
        kv = torch.zeros(3, 64, 8, 128, dtype=torch.bfloat16)
        bias = torch.zeros(n + 128, 24, 1280, dtype=torch.bfloat16)
        gate = torch.zeros(n, 24 * 128, dtype=torch.bfloat16)
        sinks = torch.zeros(n, 24, dtype=torch.bfloat16)
        out = torch.empty_like(gate)

        def idx(xs):
            return torch.tensor(xs, dtype=torch.int32)

        untuned.gated_rel_attention(
            q,
            kv,
            kv,
            bias,
            gate,
            sinks,
            out,
            block_table=idx([[0, 1, 2]]),
            cache_seqlens=idx([133 if n == 1 else 144]),
            cu_seqlens_q=idx([0, n]),
            max_seqlen_q=n,
            num_actual_tokens=n,
            softmax_scale=128**-0.5,
            window=-1,
        )

    call(1)
    call(144)
    # Singleton decode now uses the same 128-row target tile as teacher
    # prefill, including the 8-warp compilation geometry.
    assert launches == [
        ((1, 8, 1), 128, 8, False),
        ((5, 8, 1), 128, 8, False),
    ]
