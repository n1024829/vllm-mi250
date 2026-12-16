"""Shared specifications for the Mini controller down experiment."""

import ast
from pathlib import Path

from cdna2.io import digest, read
from cdna2.models import DATA

WIDTHS = (1, 2, 8, 16)
STREAMS = (1, 3)
K = 4608
N = 64
LAYERS = tuple(range(6, 18))
ORDER = ("attn", "k", "v", "mlp")
SHORTLIST = ("ahead128", "lanes256", "pipe128")
JOB = "loop-down"
SAMPLES = 20
KERNEL_SHA256 = "af23ffbeeb27879c537cdcf81b20f29d9f78cf104bae62857aba5c827f650788"
# Layer-major BF16 bytes in ORDER, from the fully hashed Mini snapshot.
WEIGHTS_SHA256 = "2e7822fa1d8dd50a18c82986d87f95c71691ced6398a7519ee840339219b63a5"
CASES = tuple((w, s, r) for w in WIDTHS for s in STREAMS for r in (False, True))


def arms(width):
    return ("control", *(("tuned",) if width != 1 else ()), *SHORTLIST)


def control(site):
    """Extract the unchanged staged kernel without importing vLLM or Torch."""
    import triton
    import triton.language as tl

    path = Path(site) / "cdna2_inkling/ops/loop.py"
    source = path.read_text(encoding="utf-8")
    if digest(source) != read(DATA / "backend.lock.json")["measured"]["ops/loop.py"]:
        raise ValueError("Unexpected controller source")
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_grouped_linear_kernel"]
    ns = dict(__name__="loop_control", triton=triton, tl=tl)
    exec(compile(tree, str(path.resolve()), "exec"), ns)
    return ns["_grouped_linear_kernel"]


def spec(arm, streams, tokens):
    """The control is the staged plan. 'tuned' is the prior one-wave shortlist."""
    if streams not in STREAMS or tokens not in WIDTHS:
        raise ValueError("Unsupported controller shape")
    if arm in ("control", "tuned"):
        small = tokens == 1 or arm == "tuned"
        bn = 16 if small else 32
        return (streams, 1, N // bn), dict(N=N, K=K, BM=16, BN=bn, BK=64), dict(
            num_stages=1, num_warps=1 if small else 4, enable_fp_fusion=False
        )
    bk, stages, ahead, lanes = VARIANTS[arm]
    return (4, streams), dict(T=tokens, BK=bk, AHEAD=ahead, LANES=lanes), dict(
        num_stages=stages, num_warps=1, enable_fp_fusion=False
    )


VARIANTS = {
    f"{mode}{bk}": (bk, stages, ahead, lanes)
    for bk in (64, 128, 256, 512)
    for mode, stages, ahead, lanes in (
        ("plain", 1, False, False), ("stage2_", 2, False, False), ("ahead", 1, True, False),
        ("lanes", 1, False, True), ("pipe", 1, True, True)
    )
    if not lanes or bk <= 256
}
