"""Compile Flash TP8 arithmetic for gfx90a or exercise it under the CPU interpreter."""

import json
import os
from unittest.mock import patch

DENSE = (896, 2816)
EXPERTS = {"flash_up": (1536, 896, 10), "flash_down": (896, 1536, 1)}
FULL = {"aligned_up": (1536, 7168, 10), "aligned_down": (7168, 1536, 1)}
RMS = (64, 1536, 5632)


def signatures():
    from vllm_cdna2.models.mistral5_nano import ordered_device as state
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four
    from vllm_cdna2.models.mistral5_nano.ordered_panel import _panels

    yield (
        "gate",
        _panels,
        dict(X="*bf16", W="*bf16", S="*bf16", Ids="*bf16", Y="*fp32"),
        dict(K=5632, N=512, MODE="bf16", REPEAT=1, B=16, PREFIX=5120, TAIL=256),
    )
    for name, (k, n, r) in FULL.items():
        yield (
            name,
            _panels,
            dict(X="*bf16", W="*u8", S="*u8", Ids="*i32", Y="*fp32"),
            dict(K=2048 if k == 1536 else k, N=n, MODE="packed", REPEAT=r, B=16, PREFIX=0, TAIL=1024),
        )
    for k in DENSE:
        yield f"dense_{k}", ordered_mv, dict(X="*u16", W="*u16", Y="*fp32", M="i32"), dict(K=k)
    for name, (k, n, r) in EXPERTS.items():
        yield (
            name,
            _expert_four,
            dict(X="*bf16", W="*u8", S="*u8", Ids="*i32", Y="*bf16"),
            dict(K=k, N=n, REPEAT=r, B=16, TILED=False, STORAGE=0),
        )
    for n in RMS:
        yield f"rms_{n}", state._rms_scale, dict(X="*fp32", S="*fp32"), dict(N=n, EPS=1e-5)
    yield "normalize", state._normalize, dict(X="*bf16", Y="*fp32"), {}
    for j in range(4):
        yield (
            f"step_{j}",
            state._step,
            dict(M="*fp32", Key="*fp32", V="*bf16", Beta="*fp32", Dst="*fp32" if j < 3 else "*bf16"),
            dict(J=j, DIVIDE=j == 3),
        )


def compile_all():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS
    from vllm_cdna2.models.mistral5_nano.search_compile import inspect

    records = {}
    for name, fn, sig, constants in signatures():
        source = ASTSource(fn=fn, signature=sig, constexprs=constants)
        obj = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=OPTS)
        if not obj.asm["hsaco"]:
            raise ValueError(f"Missing gfx90a object for {name}")
        records[name] = inspect(obj.asm["amdgcn"], "gfx90a", 64)
    return records


def _expert_panel(k, repeat):
    import torch

    from vllm_cdna2.models.mistral5.mistral5_fast import _decode_pairs
    from vllm_cdna2.models.mistral5_flash import expert_panel

    # Compare one tile per expert before rounding, with distinct scales and reversed IDs.
    x = torch.randn(2, k).bfloat16()
    w = torch.randint(0, 256, (2, 16, k // 2), dtype=torch.uint8)
    scales = torch.randint(118, 134, (2, 16, k // 32), dtype=torch.uint8)
    ids = torch.tensor([1, 0], dtype=torch.int32)
    result = expert_panel.project(x, w, scales, ids, repeat)
    for slot, expert in enumerate(ids.tolist()):
        products = _decode_pairs(w[expert], scales[expert]).float() * x[slot // repeat].float()
        total = torch.zeros(16)
        for panel in products.split(1024, dim=1):
            partial = torch.zeros_like(total)
            for pair in panel.split(2, dim=1):
                even, odd = pair.unbind(1)
                partial = partial + odd + even
            total += partial
        if not torch.equal(result[slot], total):
            return False
    return True


def interpret():
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("Enable the CPU interpreter before importing Triton")
    import torch

    from vllm_cdna2.models.mistral5_flash.ordered import _panel
    from vllm_cdna2.models.mistral5_nano import ordered_device as state
    from vllm_cdna2.models.mistral5_nano import ordered_fp32, search_oracle
    from vllm_cdna2.models.mistral5_nano.ordered_panel import project

    torch.manual_seed(512)
    records = {}
    for k in DENSE:
        x = torch.randn(1, k).bfloat16()
        w = torch.randn(8, k).bfloat16()
        records[f"dense_{k}"] = torch.equal(_panel(x, w)[0], w.float() @ x[0].float())
    for op, (k, _, repeat) in FULL.items():
        records[op] = _expert_panel(k, repeat)
    with patch.dict(search_oracle.EXPERTS, EXPERTS):
        for op in EXPERTS:
            records[op] = search_oracle.experts(op, 16, state.OPTS)
    for n in RMS:
        # Exact squares and sums isolate the final FP32 normalization.
        x = torch.randint(-32, 33, (3, n)).float() / 32
        scales = torch.full((3,), torch.nan)
        state._rms_scale[(3,)](x, scales, n, 1e-5, **state.OPTS)
        records[f"rms_{n}"] = torch.equal(scales, (x.square().mean(-1) + 1e-5).sqrt().reciprocal())
    q = torch.randn(40, 128).bfloat16()
    records["normalize"] = torch.equal(state.normalize(q), ordered_fp32.normalize(q))
    records["updates"] = search_oracle.gdp(state.OPTS)
    m = torch.randn(1, 64, 128)
    query = torch.randint(-1, 2, (1, 128)).float() / 8
    out = torch.full((1, 64), torch.nan, dtype=torch.bfloat16)
    state._step[(1, 4)](
        m, query, torch.zeros(1, dtype=torch.bfloat16), torch.zeros(1), out, 3, True, **state.OPTS
    )
    records["read"] = torch.equal(out.float(), search_oracle.truncate(ordered_fp32.dot(m, query) / 128**0.5))
    # One full-width tile. Use a separate CPU reference with explicit panel boundaries.
    x = torch.randn(1, 5632).bfloat16()
    w = torch.randn(16, 5632).bfloat16()
    out = torch.full((1, 16), torch.nan)
    project(x, w, w, w, out, "bf16")
    products = x.float() * w.float()
    reference = sum(sum(panel.unbind(1)) for panel in products.split([320] * 16 + [256, 256], dim=1))
    records["gate"] = torch.equal(out[0], reference)
    if not all(records.values()):
        raise ValueError(f"Interpreter mismatch {records}")
    return records


if __name__ == "__main__":
    print(json.dumps(interpret() if os.environ.get("TRITON_INTERPRET") == "1" else compile_all()))
