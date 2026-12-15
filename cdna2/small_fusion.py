"""Build a standalone Small TP8 experiment. Never install it in the serving plugin."""
from .backend import stock_sources
from .layouts import SMALL
from .models import ROOT, models

HIDDEN, INNER, TP, LOCAL, TOP = 4608, 2304, 8, 48, 8


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Review Small fusion anchor {old!r}")
    return text.replace(old, new)


def generate():
    """Share the exact stock rounding body and grouped projection with the baseline."""
    c = models()[SMALL]["config"]["text_config"]
    if (c["hidden_size"], c["intermediate_size"], c["n_routed_experts"], c["num_experts_per_tok"],
            c["mlp_gate_softcap"], c["mlp_up_softcap"], c["route_scale"]) != (
            HIDDEN, INNER, TP * LOCAL, TOP, 4, 25, 8):
        raise ValueError("Unexpected native Small dimensions or activation")
    stock = stock_sources()["ops/cdna2.py"]
    helpers = (ROOT / "cdna2/fusion_ops.py").read_text(encoding="utf8")
    # Only the parameterised arithmetic is shared. Mini's dispatch and
    # hard-coded projection sizes must never be used for this experiment.
    helpers = helpers[helpers.index("def activation_table("):helpers.index("def supports(")]
    helpers = helpers.replace("_mini_", "_small_")
    helpers = _replace(helpers, "_small_sum8(Down, Out,", "_small_sum8(Down, Padding, Out,")
    helpers = _replace(helpers, "    # Historical ReduceOp", """    if tl.load(Padding + token):
        tl.store(Out + token * H + col, 0.)
        return
    # Historical ReduceOp""")
    prep = stock[stock.index("@triton.jit\ndef _quantize_rows("):stock.index("@triton.jit\ndef _grouped_mm(")]
    prep = _replace(prep, "_quantize_rows(X,", "_small_prepare(Pairs, Gamma, Table, Ids, Padding, First,")
    prep = _replace(prep, "    x = tl.load(X + row * K + cols, cols < K, other=0).to(tl.float32)",
                    """    expert = tl.load(Ids + row)
    if (expert < First) | (expert >= First + 48) | tl.load(Padding + row // 8):
        return
    x = _small_activation(Pairs, Gamma, Table, row, K, B).to(tl.float32)""")
    # Reuse the stock W2 launch, including zero initialization of remote
    # slots, the bound on local blocks, integer weight views and REPEAT=1.
    tail = stock[stock.index("    out = x.new_zeros((rows, n)"):]
    return stock + "\n\n" + helpers + prep + WRAPPERS + tail


WRAPPERS = '''def small_combine(down, padding):
    """Per-rank BF16 partials. The caller still owns the TP all-reduce."""
    tokens = padding.numel()
    if (tokens < 1 or padding.shape != (tokens,) or padding.dtype != torch.bool
            or down.shape != (tokens * 8, 4608) or down.dtype != torch.bfloat16
            or not down.is_contiguous() or not padding.is_contiguous() or down.device != padding.device):
        raise ValueError("Invalid Small combine")
    out = down.new_empty((tokens, 4608))
    _small_sum8[(tokens, 18)](down, padding, out, H=4608, BLOCK=256,
                              num_warps=1, num_stages=1, enable_fp_fusion=False)
    return out


def small_down(x, gamma, table, ids, padding, rank, weight, scales, amax, denominator, routing):
    """x is the interleaved W13 output. Supply the matching stock aligner result."""
    rows, n, k, repeat = ids.numel(), 4608, 2304, 1
    tokens = rows // 8
    nv = amax is not None
    if type(rank) is not int or not 0 <= rank < 8 or tokens == 0 or nv != (denominator is not None):
        raise ValueError("Invalid Small rank, routes or NV scale pair")
    expected = [
        (x, (rows, n), torch.bfloat16), (gamma, (tokens, 8), torch.float32),
        (table, (2, 65536), torch.float32), (ids, (tokens, 8), torch.int64),
        (padding, (tokens,), torch.bool),
        (weight, (48, n, k // (2 if nv else 1)), torch.uint8 if nv else torch.float8_e4m3fn),
        (scales, (48, n, k // (16 if nv else 32)), torch.float8_e4m3fn if nv else torch.uint8),
    ]
    if nv:
        expected.extend([(amax, (48,), torch.float32), (denominator, (1,), torch.float32)])
    if any(v.device != x.device or v.dtype != dtype or v.shape != shape or not v.is_contiguous()
           for v, shape, dtype in expected):
        raise ValueError("Unexpected Small operand")
    sorted_ids, expert_ids, padded = routing
    if any(v.device != x.device or v.dtype != torch.int32 or not v.is_contiguous()
           for v in routing) or padded.numel() != 1 or sorted_ids.numel() < rows:
        raise ValueError("Unexpected Small routing")
    act = x.new_zeros((rows, k), dtype=torch.float16 if nv else torch.bfloat16)
    row_max = x.new_zeros((rows,), dtype=torch.float32)
    # The 4-warp NV shape spills registers in the offline gfx90a compiler.
    _small_prepare[(rows,)](x.view(torch.int32), gamma, table, ids, padding, rank * 48, act, row_max,
                            K=k, B=4096, NV=nv, num_warps=8 if nv else 4, num_stages=1, enable_fp_fusion=False)
'''
