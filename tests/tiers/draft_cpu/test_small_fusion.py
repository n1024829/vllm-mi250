"""CPU launch contracts for the standalone Small TP8 operator."""
import ast

import pytest
import torch

from cdna2.backend import stock_sources
from cdna2.small_fusion import generate


def test_stock_math_and_aligner_are_preserved():
    stock = stock_sources()
    module = generate()
    assert module.startswith(stock["ops/cdna2.py"])
    assert "_small_prepare" not in stock["ops/cdna2.py"]
    assert "_mini_" not in module
    assert "small_down" not in stock["moe.py"]
    assert module.count("for width in tl.static_range(3, -1, -1)") == 2
    assert module.count("active_experts = min(weight.shape[0], rows)") == 2
    compile(module, "candidate.py", "exec")


def dispatch():
    calls = []

    class Launch:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def record(*args, **kwargs):
                assert kwargs["enable_fp_fusion"] is False
                calls.append((self.name, grid, args, kwargs))
            return record

    ns = dict(torch=torch)
    for k in ("_small_prepare", "_grouped_mm", "_small_sum8"):
        ns[k] = Launch(k)
    tree = ast.parse(generate())
    tree.body = [f for f in tree.body if getattr(f, "name", "") in ("small_down", "small_combine")]
    exec(compile(tree, "candidate.py", "exec"), ns)
    return ns, calls


def operands(nv, rank):
    def t(shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device="meta")

    return dict(
        x=t((136, 4608), torch.bfloat16), gamma=t((17, 8)), table=t((2, 65536)),
        ids=t((17, 8), torch.int64), padding=t((17,), torch.bool), rank=rank,
        weight=t((48, 4608, 1152 if nv else 2304), torch.uint8 if nv else torch.float8_e4m3fn),
        scales=t((48, 4608, 144 if nv else 72), torch.float8_e4m3fn if nv else torch.uint8),
        amax=t((48,)) if nv else None, denominator=t((1,)) if nv else None,
        routing=tuple(t((s,), torch.int32) for s in (2176, 136, 1)),
    )


@pytest.mark.parametrize("rank", [0, 1, 7])
@pytest.mark.parametrize("nv", [True, False])
def test_small_launch_order(nv, rank):
    ns, calls = dispatch()
    tensors = operands(nv, rank)
    down = ns["small_down"](**tensors)
    out = ns["small_combine"](down, tensors["padding"])
    assert out.shape == (17, 4608) and out.dtype == torch.bfloat16
    prepare, w2, combine = calls
    assert prepare[:2] == ("_small_prepare", (136,))
    assert prepare[2][0].shape == (136, 2304) and prepare[2][0].dtype == torch.int32
    assert prepare[2][5] == rank*48
    assert prepare[3]["NV"] is nv and prepare[3]["num_warps"] == (8 if nv else 4)
    assert w2[:2] == ("_grouped_mm", (53, 144))
    assert w2[2][0] is prepare[2][6] and w2[2][3] is prepare[2][7]
    assert w2[2][0].dtype == (torch.float16 if nv else torch.bfloat16)
    assert w2[2][10:] == (136, 2304, 4608, 1, nv, 16, 32, 64)
    assert combine[:2] == ("_small_sum8", (17, 18))
    assert combine[2][0] is down and combine[2][1] is tensors["padding"]


def test_reject_invalid_operands_before_launch():
    ns, calls = dispatch()
    args = operands(True, 0)
    for key, value in (("rank", -1), ("rank", 8), ("rank", True), ("denominator", None),
                       ("weight", args["weight"][:47]), ("padding", args["padding"].int()),
                       ("x", args["x"].float()), ("ids", args["ids"].int()),
                       ("gamma", args["gamma"].T.contiguous().T), ("table", args["table"][:, :-1]),
                       ("routing", tuple(t.long() for t in args["routing"]))):
        with pytest.raises(ValueError):
            ns["small_down"](**{**args, key: value})
    with pytest.raises(ValueError):
        ns["small_combine"](args["x"][:8], args["padding"])
    assert not calls
