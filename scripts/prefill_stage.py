"""Build an isolated paired Mini wheel from the exact, locked parity control."""
import argparse
from base64 import urlsafe_b64encode
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from cdna2 import fusion, stage
from cdna2.io import read, save, sha
from cdna2.runtime import site_hash, verified_site

OPS = "ops/cdna2.py"
PLANNER = """

@triton.jit
def _later(a, b):
    return tl.maximum(a, b)


@triton.jit
def _pair_plan(Experts, Padded, Width, Blocks: tl.constexpr):
    # One scan per routing, shared by W13 and W2. No device scalar readback.
    i = tl.arange(0, 512)
    end = tl.minimum(tl.load(Padded) // 16, Blocks)
    e = tl.load(Experts + i, i < end, other=-1)
    prev = tl.load(Experts + i - 1, (i > 0) & (i < end), other=-1)
    nxt = tl.load(Experts + i + 1, i + 1 < end, other=-1)
    head = tl.associative_scan(tl.where(e != prev, i, 0), 0, _later)
    leader = ((i - head) % 2 == 0) & (e >= 0)
    tl.store(Width + i, tl.where(leader, 1 + (nxt == e).to(tl.int32), 0), i < Blocks)


def plan_pairs(routing, rows):
    _, experts, padded = routing
    blocks = min(experts.numel(), 128 + (rows - 128) // 16)
    if not 0 < blocks <= 512:
        raise ValueError("Unsupported prefill tile count")
    width = experts.new_empty(blocks)
    _pair_plan[(1,)](experts, padded, width, blocks, num_warps=4, num_stages=1)
    return width
"""

GUARD = """

def _solo_prefill(ctx, tokens):
    # Decode graphs may replay with different inputs. Only use eager,
    # unpadded, ordinary one-request chunks. Inspect host metadata only.
    if (not 256 <= tokens <= 512 or getattr(getattr(ctx, "cudagraph_runtime_mode", None), "name", None) != "NONE"
            or getattr(ctx, "ubatch_slices", None) is not None or getattr(ctx, "dp_metadata", None) is not None):
        return False
    metadata = getattr(ctx, "attn_metadata", None)
    if not isinstance(metadata, dict):
        return False
    # Inkling short convolutions have neither query field. Every attention
    # entry must independently confirm the same single, unpadded request.
    found = False
    for md in metadata.values():
        if not hasattr(md, "max_query_len") and not hasattr(md, "query_start_loc"):
            continue
        query = getattr(md, "max_query_len", None)
        actual = getattr(md, "num_actual_tokens", None)
        if (type(query) is not int or type(actual) is not int or query != tokens or actual != tokens
                or getattr(getattr(md, "query_start_loc", None), "shape", None) != (2,)
                or getattr(getattr(md, "seq_lens", None), "shape", None) != (1,)):
            return False
        found = True
    return found


def _mini_layout(x, gate, exp):
    if (x.shape[1:] != (2304,) or x.dtype != torch.bfloat16 or gate.weight.shape != (128, 2304)
            or gate.topk != 8 or exp.ep_size != 1 or exp.ep_rank != 0 or exp.num_experts != 128):
        return False
    nv = getattr(exp, "w13_weight_amax", None) is not None
    for name, k in (("w13_weight", 2304), ("w2_weight", 1152)):
        w, s = getattr(exp, name), getattr(exp, name + "_scale")
        peak = getattr(exp, name + "_amax", None)
        den = getattr(exp, name + "_outer_scale_denominator", None)
        if (w.shape != (128, 2304, k // (2 if nv else 1))
                or s.shape != (128, 2304, k // (16 if nv else 32))
                or w.dtype != (torch.uint8 if nv else torch.float8_e4m3fn)
                or s.dtype != (torch.float8_e4m3fn if nv else torch.uint8)
                or (peak is not None) != nv or (den is not None) != nv
                or (nv and (peak.shape != (128,) or den.shape != (1,)
                            or peak.dtype != torch.float32 or den.dtype != torch.float32))
                or any(t.device != x.device or not t.is_contiguous() for t in (w, s, peak, den) if t is not None)):
            return False
    return True
"""


def paired_kernel(op):
    """Clone only the second activation, dot and epilogue. Keep the LUT body verbatim."""
    replace = fusion.replace
    kernel = op[op.index("@triton.jit\ndef _grouped_mm("):op.index("def project(")]
    kernel = replace(kernel, "_grouped_mm(\n", "_paired_mm(\n    Width,\n")
    kernel = replace(kernel, "    block = tl.program_id(0)", """    block = tl.program_id(0)
    width = tl.load(Width + block)
    if width == 0:
        return
    if width == 1:
        _grouped_mm(A, W, S, RowMax, WeightMax, Den, Sorted, Experts, Padded,
                    Out, R, K, N, REPEAT, NV, BM, BN, BK, LOADER)
        return""")
    kernel = replace(kernel, "    src = r // REPEAT", """    src = r // REPEAT
    r2 = tl.load(Sorted + (block + 1) * BM + tl.arange(0, BM)).to(tl.int64)
    src2 = r2 // REPEAT
    acc2 = tl.full((BM, BN), 0, tl.float32)""")
    kernel = replace(kernel, "        wrow = e * N", """        a2 = tl.load(A + src2[:, None] * K + col[None, :], r2[:, None] < R, other=0)
        wrow = e * N""")
    dot = "        acc = tl.dot(a, tl.trans(w), acc)"
    kernel = replace(kernel, dot, dot + "\n        acc2 = tl.dot(a2, tl.trans(w), acc2)")
    return kernel.rstrip() + """
    if NV:
        amax2 = tl.load(RowMax + src2, r2 < R, other=0)
        outer2 = (amax2 * tl.load(WeightMax + e)) * tl.div_rn(1.0, 1536.0 * tl.load(Den))
        acc2 = acc2 * outer2[:, None]
    tl.store(Out + r2[:, None] * N + n[None, :], acc2.to(tl.bfloat16), r2[:, None] < R)
"""


def adapt(base):
    replace = fusion.replace
    moe, op = base["moe.py"], base[OPS]
    init = "        ids = torch.arange(config.n_routed_experts, dtype=torch.int32)"
    moe = replace(moe, init, """        from vllm.config import get_current_vllm_config_or_none
        cfg = get_current_vllm_config_or_none()
        self._pair_enabled = (cfg is not None and cfg.speculative_config is None
                              and cfg.compilation_config.mode == 0)
""" + init)
    anchor = "        def project(a, name, repeat):"
    moe = replace(moe, anchor, """        widths = None
        if (256 <= x.shape[0] <= 512 and getattr(self, "_pair_enabled", False)
                and is_forward_context_available() and _solo_prefill(get_forward_context(), x.shape[0])
                and _mini_layout(x, gate, exp)):
            widths = cdna2.plan_pairs(routing, ids.numel())

""" + anchor)
    moe = replace(moe, "                ids.numel(),\n                repeat,",
                  "                ids.numel(),\n                repeat,\n                widths=widths,")
    pair = paired_kernel(op)
    op = replace(op, "routing, rows, repeat):", "routing, rows, repeat, *, widths=None):")
    launch = "    _grouped_mm[(min(expert_ids.numel(), max_blocks), n // bn)]("
    op = replace(op, launch, """    if widths is not None:
        _paired_mm[(widths.numel(), n // bn)](
            widths, act, weight.view(torch.uint8), scales.view(torch.uint8), row_max,
            amax if nv else row_max, denominator if nv else row_max,
            sorted_ids, expert_ids, padded, out, rows, k, n, repeat, nv, 16, bn, bk,
            LOADER=loader, num_warps=2, num_stages=1, enable_fp_fusion=False,
        )
        return out
""" + launch)
    return {OPS: op + PLANNER + "\n\n" + pair, "moe.py": moe + GUARD}


def changes(builds):
    control = builds / "control/site"
    fusion.verify(control, "control", control)
    backend = control / "cdna2_inkling"
    changed = adapt(stage.check_tree(backend, "mini-parity"))
    for name, source in changed.items():
        compile(source, name, "exec")
    stage.check_router((backend / "model.py").read_text(encoding="utf8"), changed["moe.py"])
    return {"cdna2_inkling/" + k: v.encode() for k, v in changed.items()}


def payload(builds):
    """Preserve all unmodified wheel members, rebuilding just the RECORD digests."""
    return wheel_payload(builds / "control", changes(builds))


def wheel_payload(control, changed):
    with ZipFile(control / read(control / "build.json")["wheel"]) as z:
        if not changed.keys() <= set(z.namelist()):
            raise ValueError("Unknown wheel member")
        files = {name: changed.get(name, z.read(name)) for name in z.namelist()}
    record, = [name for name in files if name.endswith(".dist-info/RECORD")]
    lines = []
    for name, data in files.items():
        if name != record:
            h = urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode()
            lines.append(f"{name},sha256={h},{len(data)}\n")
    files[record] = ("".join(lines) + record + ",,\n").encode()
    return files


def verify(builds):
    expected = payload(builds)
    site = builds / "pair/site"
    identity = verified_site(site)
    manifest = read(builds / "pair/build.json")
    control = read(builds / "control/build.json")
    if manifest != dict(control, prefill="pair", site_hash=identity, wheel_sha256=manifest["wheel_sha256"]):
        raise ValueError("Wrong build or changed profile")
    with ZipFile(site.parent / manifest["wheel"]) as z:
        if (sorted(z.namelist()) != sorted(expected)
                or sorted(p.relative_to(site).as_posix() for p in site.rglob("*")
                          if p.is_file() and "__pycache__" not in p.parts) != sorted(expected)
                or any(z.read(k) != v or (site / k).read_bytes() != v for k, v in expected.items())):
            raise ValueError("Unexpected change outside the reviewed pair transform")
    return {"control": control["site_hash"], "pair": identity}


def build(builds):
    write_wheel(builds / "control", builds / "pair", payload(builds), prefill="pair")


def write_wheel(base, dest, files, **metadata):
    control = read(base / "build.json")
    dest.mkdir()
    wheel = dest / control["wheel"]
    with ZipFile(base / wheel.name) as src, ZipFile(wheel, "x") as out:
        for info in src.infolist():
            out.writestr(info, files[info.filename])
    with ZipFile(wheel) as z:
        z.extractall(dest / "site")
    save(dest / "build.json", dict(control, **metadata, site_hash=site_hash(dest / "site"),
                                   wheel_sha256=sha(wheel)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify:
        build(args.builds)
    print(verify(args.builds))
