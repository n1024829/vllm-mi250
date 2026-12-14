"""Closed set of source transformations on the verified mini-parity backend."""
import textwrap
import zipfile

from .io import digest, read, sha
from .models import ROOT
from .runtime import verified_site

VARIANTS = ("A", "activation", "B")
OPS = "ops/cdna2.py"
CHANGES = ("moe.py", OPS)


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Review Mini fusion anchor {old!r}")
    return source.replace(old, new)


def adapt(sources, variant):
    if variant not in VARIANTS:
        raise ValueError("Select one Mini fusion")
    op, moe = sources[OPS], sources["moe.py"]
    op += f'\n\nMINI_FUSION = {variant!r}\nfrom cdna2 import fusion_ops as fusion\n'
    guard = ('        fuse = (getattr(self, "_mini_fusion", False)\n'
             '                and cdna2.fusion.supports(x, gate, exp, pairs, gamma))\n')
    if variant != "B":
        guard = guard.rstrip()[:-1] + """
                and getattr(self, "_mini_table", None) is not None
                and self._mini_table.device == x.device and self._mini_table.dtype == torch.float32
                and self._mini_table.shape == (2, 65536) and self._mini_table.is_contiguous())
"""
    anchor = '        pairs = project(x, "w13", gate.topk)\n'
    moe = replace(moe, anchor, anchor + guard)
    if variant == "B":
        start = moe.index("        out = (\n", moe.index(guard))
        stop = moe.index("        if envs.VLLM_MOE_SKIP_PADDING", start)
        moe = moe[:start] + """        if (fuse and down.is_contiguous() and down.dtype == torch.bfloat16
                and down.shape == (ids.numel(), 2304) and down.device == x.device):
            out = cdna2.fusion.combine(down, x)
        else:
""" + textwrap.indent(moe[start:stop], "    ") + moe[stop:]
    else:
        start = moe.index("        g, u = pairs", moe.index(guard))
        stop = moe.index("        out = (\n", start)
        fast = """            activated = cdna2.fusion.activate(pairs, gamma, self._mini_table)
            del pairs
            down = project(activated, "w2", 1)
"""
        if variant == "A":
            # Retain the original kernel for W13 and fallback. Copy its locked
            # reduction, ties, nonfinite handling and stores without edits.
            first = op.index("@triton.jit\ndef _quantize_rows(")
            end = op.index("@triton.jit\ndef _grouped_mm(", first)
            kernel = replace(op[first:end], "_quantize_rows(X,", "_mini_prepare(Pairs, Gamma, Table,")
            kernel = replace(kernel,
                "tl.load(X + row * K + cols, cols < K, other=0).to(tl.float32)",
                "_mini_activation(Pairs, Gamma, Table, row, K, B).to(tl.float32)")
            op += "from cdna2.fusion_ops import _mini_activation\n\n\n" + kernel
            op += """def prepare(pairs, gamma, table, nv):
    m = pairs.shape[0]
    act = pairs.new_empty((m, 1152), dtype=torch.float16 if nv else torch.bfloat16)
    maxima = pairs.new_empty(m, dtype=torch.float32)
    _mini_prepare[(m,)](pairs.view(torch.int32), gamma, table, act, maxima, 1152, 2048, nv,
                        num_warps=4, num_stages=1, enable_fp_fusion=False)
    return act, maxima
"""
            # Use the same grouped launch for both entry paths.
            op = replace(op, "routing, rows, repeat):", "routing, rows, repeat, *, prepared=None):")
            a = op.index("    act = torch.empty_like(x,")
            b = op.index("    out = x.new_zeros", a)
            op = op[:a] + "    if prepared is None:\n" + textwrap.indent(op[a:b], "    ") + """    else:
        if (repeat != 1 or m != rows or k != 1152 or n != 2304 or weight.shape[0] != 128
                or x.dtype != (torch.float16 if nv else torch.bfloat16)
                or prepared.dtype != torch.float32 or prepared.shape != (m,)
                or prepared.device != x.device or not prepared.is_contiguous()):
            raise ValueError("Invalid prepared Mini W2 operands")
        act, row_max = x, prepared
""" + op[b:]
            fast = """            nv = getattr(exp, "w2_weight_amax", None) is not None
            act, maxima = cdna2.prepare(pairs, gamma, self._mini_table, nv)
            del pairs
            down = cdna2.project(
                act, exp.w2_weight, exp.w2_weight_scale,
                getattr(exp, "w2_weight_amax", None),
                getattr(exp, "w2_weight_outer_scale_denominator", None),
                routing, ids.numel(), 1, prepared=maxima,
            )
"""
        moe = moe[:start] + "        if fuse:\n" + fast + "        else:\n" + textwrap.indent(
            moe[start:stop], "    ") + moe[stop:]
    return {"moe.py": moe, OPS: op}


def install(backend, variant):
    from .stage import check_tree
    sources = check_tree(backend, "mini-parity")
    changed = adapt(sources, variant)
    for name, source in changed.items():
        compile(source, name, "exec")
        (backend / name).write_text(source, encoding="utf8", newline="\n")
    return {**sources, **changed}


def manifest(variant, expected):
    return dict(variant=variant, base="mini-parity", sources={k: digest(expected[k]) for k in CHANGES},
                helpers_sha256=sha(ROOT / "cdna2/fusion_ops.py"))


def check_sources(site, expected):
    for name, source in expected.items():
        if (site / "cdna2_inkling" / name).read_text(encoding="utf8") != source:
            raise ValueError(f"Unexpected staged difference in {name}")
    if sha(site / "cdna2/fusion_ops.py") != sha(ROOT / "cdna2/fusion_ops.py"):
        raise ValueError("Stale fusion helpers")


def verify(site, variant, control):
    """Reconstruct each allowed change from the locked base, including rollback."""
    from .stage import check_tree, inspect_site
    sources = check_tree(control / "cdna2_inkling", "mini-parity")
    if variant != "control":
        verify(control, "control", control)
        sources.update(adapt(sources, variant))
    identity = verified_site(site)
    build = read(site.parent / "build.json")
    expected = None if variant == "control" else manifest(variant, sources)
    if (build.get("fusion") != expected or build.get("diagnostic") != "mini-parity"
            or build.get("attention_sha256") != sha(site / "cdna2_inkling/ops/attention.py")
            or build["mini_expert_warps"] != 2 or build["mini_decode_waves"] != 3
            or build["mini_projection"] != "lut-32x128+lut-32x64"
            or build["mini_linear"] != read(ROOT / "scripts/mini-mi210-linear.json")
            or build["backend_files"] != inspect_site(site)):
        raise ValueError("Wrong Mini build or profile")
    check_sources(site, sources)
    for name in sources.keys() - set(CHANGES):
        if sha(site / "cdna2_inkling" / name) != sha(control / "cdna2_inkling" / name):
            raise ValueError(f"Changed backend bytes in {name}")
    with zipfile.ZipFile(site.parent / build["wheel"]) as archive:
        files = {p.relative_to(site).as_posix(): p for p in site.rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts}
        controller = {p.relative_to(ROOT).as_posix() for p in (ROOT / "cdna2").rglob("*")
                      if p.suffix in (".py", ".json")}
        if controller != {p for p in files if p.startswith("cdna2/")}:
            raise ValueError("Unexpected controller file set")
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError("Unexpected packaged files")
        for name, path in files.items():
            if archive.read(name) != path.read_bytes():
                raise ValueError(f"Wheel differs from site in {name}")
            if name.startswith("cdna2/") and (path.read_bytes() != (ROOT / name).read_bytes()
                                               or path.read_bytes() != (control / name).read_bytes()):
                raise ValueError(f"Stale controller in {name}")
    return identity
