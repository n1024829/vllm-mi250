"""Build the opt-in plugin without checking out, patching or compiling vLLM."""
import argparse
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from importlib import metadata
from pathlib import Path

from .io import digest, read, save, sha
from .models import DATA, ROOT
from .runtime import runtime, site_hash

VENDOR = ROOT / "vendor"
BACKEND = VENDOR / "cdna2_inkling"
NOTICES = ("LICENSE-2.0.txt", "NOTICE.txt")


def tune_mini_experts(source):
    """Change only the grouped projection launch for TP1 Mini weight shapes."""
    old = "        num_warps=4,"
    if source.count(old) != 1 or source.count("_grouped_mm[") != 1:
        raise ValueError("Review the grouped Mini launch against the new source")
    return source.replace(old, "        num_warps=2 if weight.shape[0] == 128 and n == 2304 "
                          "and k in (1152, 2304) else 4,")


def projection_spec(value):
    if value == "grouped":
        return None
    parts = value.split("+")
    if len(parts) != 2 or not all(re.fullmatch(r"(direct|compact|packed|lut)-(16|32|64)x(32|64|128)", s)
                                  for s in parts):
        raise ValueError("Specify NVFP4+MXFP8 tiles, e.g. compact-32x64+direct-32x64")
    if parts[0].startswith(("packed-", "lut-")) != parts[1].startswith(("packed-", "lut-")):
        raise ValueError("Use a consistent routing path for both formats")
    return tuple((s.split("-")[0], *map(int, s.split("-")[1].split("x"))) for s in parts)


def adapt_packed(source, spec, mini_decode_waves=None):
    """Specialise the weight reads. Keep the original aligner, MFMA and epilogue."""
    if any(source.count(a) != 1 for a in ("        raw = tl.load(W + wrow", "        acc = tl.dot(a, tl.trans(w), acc)")):
        raise ValueError("Review packed loader boundaries")
    first = source.index("        raw = tl.load(W + wrow")
    end = source.index("        acc = tl.dot(a, tl.trans(w), acc)", first)
    original = "".join("    " + line for line in source[first:end].splitlines(keepends=True))
    source = source[:first] + """        if LOADER:
            pos = start // pack + tl.arange(0, BK // pack)
            raw = tl.load(W + wrow * (K // pack) + pos[None, :])
            idx = start // group + tl.arange(0, BK // group)
            s = tl.load(S + wrow * (K // group) + idx[None, :])
            if NV:
                pair = tl.join(raw & 15, raw >> 4)
                codes = tl.reshape(pair, (BN, BK)).to(tl.int32)
                if LOADER == 2:
                    # Low to high nibbles are twice the E2M1 magnitudes.
                    # Signed int32 spelling of 0xC8643210 for Triton's shift.
                    mag = (-932957680 >> ((codes & 7) * 4)) & 15
                    q = tl.where(codes < 8, mag.to(tl.float32), -mag.to(tl.float32)) * 0.5
                else:
                    q = _e2m1(codes)
                scale = _e4m3(s)
                w = tl.reshape(tl.reshape(q, (BN, BK // 16, 16)) * scale[:, :, None],
                               (BN, BK)).to(tl.float16)
            else:
                exponent = s.to(tl.int32)
                scale = tl.where(exponent == 0, tl.full((), 2.0**-127, tl.float32),
                                 (exponent << 23).to(tl.float32, bitcast=True))
                scale = tl.where(exponent == 255, float("nan"), scale)
                if LOADER == 2:
                    # Exact exponent rebias including subnormals via IEEE FP16.
                    u = raw.to(tl.int32)
                    bits = ((u & 127) << 7) | ((u & 128) << 8)
                    q = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
                    q = tl.where((u & 127) == 127, float("nan"), q)
                else:
                    q = _e4m3(raw)
                w = tl.reshape(tl.reshape(q, (BN, BK // 32, 32)) * scale[:, :, None],
                               (BN, BK)).to(tl.bfloat16)
        else:
""" + original + source[end:]
    launch = "    _grouped_mm[(min(expert_ids.numel(), max_blocks), n // 32)]("
    signature = "    BK: tl.constexpr,\n):"
    tile = "        32,\n        64,\n        num_warps="
    if any(source.count(key) != 1 for key in (signature, launch, tile)):
        raise ValueError("Review packed expert tiling against the pinned source")
    source = source.replace(signature, "    BK: tl.constexpr,\n    LOADER: tl.constexpr = 0,\n):")
    options = tuple((1 if kind == "packed" else 2, n, k) for kind, n, k in spec)
    source = source.replace(launch, f"""    loader, bn, bk = 0, 32, 64
    if weight.shape[0] == 128 and n == 2304 and k in (1152, 2304):
        loader, bn, bk = {options!r}[0 if nv else 1]
    _grouped_mm[(min(expert_ids.numel(), max_blocks), n // bn)](""")
    if mini_decode_waves is not None:
        marker = "        enable_fp_fusion=False,\n    )\n    return out"
        if source.count(marker) != 1:
            raise ValueError("Review the grouped expert schedule against the pinned source")
        source = source.replace(marker, "        enable_fp_fusion=False,\n"
            f'        **({{"waves_per_eu": {mini_decode_waves}}} if loader and rows == 8 else {{}}),\n'
            "    )\n    return out")
    return source.replace(tile, "        bn,\n        bk,\n        LOADER=loader,\n        num_warps=")


def adapt_single(source, spec):
    anchor = "        routing = moe_align_block_size(\n"
    local = "        def project(a, name, repeat):\n"
    if source.count(anchor) != 1 or source.count(local) != 1 or source.index(anchor) > source.index(local):
        raise ValueError("Review the Mini router before installing the single-token projection")
    source = source.replace(anchor, """        single = (x.shape == (1, 2304) and gate.topk == 8 and gate.weight.shape[0] == 128
                  and exp.num_experts == 128 and exp.ep_rank == 0)
        routing = None if single else moe_align_block_size(
""")
    return source.replace(local, local + f"""            if single:
                from cdna2.single import project_one
                return project_one(a, getattr(exp, name + "_weight"), getattr(exp, name + "_weight_scale"),
                                   getattr(exp, name + "_weight_amax", None),
                                   getattr(exp, name + "_weight_outer_scale_denominator", None),
                                   ids, repeat, {spec!r})
""")


def linear_plan(rows):
    """Validate measured Mini shapes before injecting literal launch parameters."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty Mini linear plan")
    allowed = {(0, n, 2304) for n in (8600, 6552, 1024, 128, 96, 32)} | {(0, 2304, 3072)}
    allowed.update((s, n, k) for s in (1, 3) for n, k in ((64, 4608), (4608, 64)))
    result = {}
    for streams, n, k, bn, warps, split in rows:
        key = streams, n, k
        if (any(type(i) is not int for i in (*key, bn, warps)) or key not in allowed or key in result
                or bn not in (16, 32, 64) or warps not in (1, 2, 4) or type(split) is not bool
                or (streams and split)):
            raise ValueError("Invalid Mini linear shape or launch")
        result[key] = (bn, warps, split)
    return result


def adapt_linear(source, plan, loop):
    """Keep all multirow launches unchanged, including the isolation control."""
    if loop:
        anchor = "        _grouped_linear_kernel["
        old = "            num_warps=4,"
        config = f"""        warps = 4
        if tokens == 1:
            bn, warps, _ = {plan!r}.get((streams, n, k), (bn, warps, False))
"""
        new = "            num_warps=warps,"
    else:
        anchor = "    split = groups > 1 and tokens < 4096\n"
        old = "        num_warps=4 if block_n <= 64 else 8,"
        config = anchor + f"""    warps = 4 if block_n <= 64 else 8
    if tokens == 1 and on_gfx90a():
        block_n, warps, split = {plan!r}.get((0, n, hidden), (block_n, warps, split))
"""
        new = "        num_warps=warps,"
    if source.count(anchor) != 1 or source.count(old) != 1 or source.index(old) < source.index(anchor):
        raise ValueError("Review the pinned linear projection launch")
    before, after = source.split(anchor)
    return before + config + (anchor if loop else "") + after.replace(old, new, 1)


def check_tree(root, profile):
    """Read the complete, reviewed module set before applying any launch tuning."""
    locks = read(DATA / "backend.lock.json")
    expected = locks[profile]
    if profile == "mini-parity":
        expected = {**locks["measured"], **expected}
    sources = {}
    for path in sorted(root.rglob("*.py")):
        if path.is_symlink():
            raise ValueError(f"Unexpected backend symlink: {path}")
        sources[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
    found = {name: digest(source) for name, source in sources.items()}
    drift = sorted(k for k in expected.keys() | found.keys() if expected.get(k) != found.get(k))
    if drift:
        raise ValueError(f"Review {profile} backend source drift in {drift}")
    return sources


def check_router(model, moe):
    selected = [n for n in ast.walk(ast.parse(model)) if isinstance(n, ast.If)
                and ast.unparse(n.test) == "on_gfx90a()"
                and any(isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == "self.mlp"
                        and isinstance(s.value, ast.Call) and ast.unparse(s.value.func) == "Cdna2MoE" for s in n.body)]
    methods = [m for c in ast.parse(moe).body if isinstance(c, ast.ClassDef) and c.name == "Cdna2MoE"
               for m in c.body if isinstance(m, ast.FunctionDef) and m.name == "forward"]
    if len(selected) != 1 or len(methods) != 1:
        raise ValueError("Review active gfx90a router")
    calls = {ast.unparse(n.func): n for n in ast.walk(methods[0]) if isinstance(n, ast.Call)}
    if (not {"torch.argsort", "linear_k_groups", "moe_align_block_size"} <= calls.keys()
            or not any(k.arg == "stable" and ast.unparse(k.value) == "True" for k in calls["torch.argsort"].keywords)
            or any(c.endswith(".route") for c in calls)):
        raise ValueError("Review stable gfx90a routing")


def assemble(destination, mini_expert_warps=4, mini_projection="grouped", mini_linear=None,
             mini_decode_waves=None):
    if mini_expert_warps not in (2, 4):
        raise ValueError("Unsupported Mini launch")
    spec = projection_spec(mini_projection)
    if mini_decode_waves is not None and (type(mini_decode_waves) is not int or mini_decode_waves != 3
                                         or mini_projection != "lut-32x128+lut-32x64"):
        raise ValueError("Decode occupancy requires the measured LUT tiles and waves_per_eu=3")
    grouped = spec and spec[0][0] in ("packed", "lut")
    if (spec or mini_linear is not None) and mini_expert_warps != 2:
        raise ValueError("Experimental Mini projections require two expert warps")
    plan = linear_plan(mini_linear) if mini_linear is not None else None
    for name, source in check_tree(BACKEND, "stock").items():
        if mini_expert_warps == 2:
            if name == "ops/cdna2.py":
                source = tune_mini_experts(source)
                if grouped:
                    source = adapt_packed(source, spec, mini_decode_waves)
            elif name == "__init__.py":
                source += "\nMINI_EXPERT_WARPS = 2\n"
                if spec:
                    source += f"MINI_PROJECTION = {mini_projection!r}\n"
                if plan:
                    source += f"MINI_LINEAR = {mini_linear!r}\n"
                if mini_decode_waves is not None:
                    source += f"MINI_DECODE_WAVES = {mini_decode_waves}\n"
            elif name == "moe.py" and spec and not grouped:
                source = adapt_single(source, spec)
            if plan and name in ("ops/loop.py", "ops/linear.py"):
                loop = name == "ops/loop.py"
                selected = {k: v for k, v in plan.items() if bool(k[0]) == loop}
                if selected:
                    source = adapt_linear(source, selected, loop)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        compile(source, str(target), "exec")
        target.write_text(source, encoding="utf-8", newline="\n")


def inspect_site(site):
    expected = read(DATA / "backend.lock.json")["stock"]
    backend = site / "cdna2_inkling"
    actual = {p.relative_to(backend).as_posix() for p in backend.rglob("*") if p.is_file()}
    if actual != set(expected):
        raise ValueError("Unexpected AMD backend contents")
    for child in site.iterdir():
        if child.name not in ("cdna2", "cdna2_inkling") and not child.name.endswith(".dist-info"):
            raise ValueError(f"Unexpected wheel package {child.name}")
    plugins = [(ep.name, ep.value) for dist in metadata.distributions(path=[str(site)])
               for ep in dist.entry_points if ep.group == "vllm.general_plugins"]
    if plugins != [("cdna2", "cdna2.plugin:register")]:
        raise ValueError("Invalid plugin discovery metadata")
    return sorted(actual)


def apply_mini_parity(backend):
    """Patch only a newly assembled measured backend. Keep the vendor tree immutable."""
    check_tree(backend, "measured")
    patch = DATA / "mini-parity.patch"
    # Ignore the enclosing checkout, including when staging under its worktree.
    subprocess.run(["git", "apply", "--no-index", "--whitespace=error",
                    "--include=ops/attention.py", str(patch.resolve())],
                   cwd=backend, check=True, timeout=30,
                   env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(backend.resolve().parent)))
    check_tree(backend, "mini-parity")
    target = backend / "ops/attention.py"
    compile(target.read_text(encoding="utf-8"), str(target), "exec")


def build(directory, offline=False, mini_expert_warps=4, mini_projection="grouped", mini_linear=None,
          mini_decode_waves=None, *, mini_parity=False, mini_fusion=None):
    if mini_fusion is not None:
        from . import fusion
        if not mini_parity or mini_fusion not in fusion.VARIANTS:
            raise ValueError("Mini fusion requires the mini-parity profile and one candidate")
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("Stage experimental builds in a fresh directory")
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        project = Path(tmp) / "project"
        project.mkdir()
        shutil.copy2(ROOT / "pyproject.toml", project)
        for name in NOTICES:
            shutil.copy2(VENDOR / name, project)
        shutil.copytree(ROOT / "cdna2", project / "cdna2",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        assemble(project / "cdna2_inkling", mini_expert_warps, mini_projection,
                 mini_linear, mini_decode_waves)
        if mini_parity:
            apply_mini_parity(project / "cdna2_inkling")
        if mini_fusion:
            expected = fusion.install(project / "cdna2_inkling", mini_fusion)
        if shutil.which("uv"):
            command = ["uv", "build", "--quiet", "--wheel", "--out-dir", tmp]
            if offline:
                command.append("--offline")
        else:
            command = [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", tmp, "."]
            if offline:
                command += ["--no-index", "--no-build-isolation"]
        subprocess.run(command, cwd=project, check=True, timeout=180,
                       env=dict(os.environ, SOURCE_DATE_EPOCH="315532800"))
        wheel, = Path(tmp).glob("*.whl")
        site = Path(tmp) / "site"
        with zipfile.ZipFile(wheel) as archive:
            for name in NOTICES:
                matches = [p for p in archive.namelist() if ".dist-info/" in p and p.endswith("/" + name)]
                if len(matches) != 1 or archive.read(matches[0]) != (VENDOR / name).read_bytes():
                    raise ValueError(f"Missing or changed backend notice: {name}")
            archive.extractall(site)
        backend_files = inspect_site(site)
        backend = site / "cdna2_inkling"
        check_router(*((backend / name).read_text(encoding="utf8") for name in ("model.py", "moe.py")))
        if mini_expert_warps == 4:
            check_tree(backend, "stock")
        if (mini_decode_waves == 3 and mini_linear == read(ROOT / "scripts/mini-mi210-linear.json")
                and mini_projection == "lut-32x128+lut-32x64"):
            if mini_fusion:
                fusion.check_sources(site, expected)
            else:
                check_tree(backend, "mini-parity" if mini_parity else "measured")
        fingerprint = site_hash(site)
        # Never overwrite a plugin that may be in use by a running campaign.
        target = directory / "site"
        if target.exists():
            if site_hash(target) != fingerprint:
                raise ValueError("Plugin site differs. Stage the new build in a fresh --output directory.")
        else:
            site.rename(target)
        shutil.copy2(wheel, directory / wheel.name)
        save(directory / "build.json", {"runtime": runtime(), "site_hash": fingerprint,
                                        **({"diagnostic": "mini-parity",
                                            "patch_sha256": sha(DATA / "mini-parity.patch")} if mini_parity else {}),
                                        **({"fusion": fusion.manifest(mini_fusion, expected)} if mini_fusion else {}),
                                        "backend_files": backend_files,
                                        "mini_expert_warps": mini_expert_warps,
                                        "mini_projection": mini_projection,
                                        "mini_linear": mini_linear,
                                        "mini_decode_waves": mini_decode_waves,
                                        "wheel": wheel.name, "wheel_sha256": sha(wheel)})
        return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("staging/plugin"))
    parser.add_argument("--profile", choices=("stock", "graph-control", "measured", "mini-parity"))
    parser.add_argument("--offline", action="store_true", help="Use only locally available Python build tools")
    parser.add_argument("--mini-expert-warps", type=int, choices=(4, 2), default=4,
                        help="Build a separate experimental two-warp Mini backend with 2")
    parser.add_argument("--mini-projection", default="grouped", help="NVFP4+MXFP8 Mini projection kernels and tiles")
    parser.add_argument("--mini-linear-plan", type=Path, help="One-row BF16 plan as JSON launch tuples")
    parser.add_argument("--mini-decode-waves", type=int, choices=(3,), help="Single-token LUT waves per EU")
    from .fusion import VARIANTS
    parser.add_argument("--mini-fusion", choices=VARIANTS, action="append",
                        help="One experimental mini-parity change (A, activation only, or B)")
    args = parser.parse_args()
    if args.mini_fusion and (args.profile != "mini-parity" or len(args.mini_fusion) != 1):
        parser.error("Use one --mini-fusion with --profile mini-parity")
    if args.profile:
        if args.mini_linear_plan or args.mini_projection != "grouped" or args.mini_decode_waves or args.mini_expert_warps != 4:
            parser.error("Use a named profile or explicit tuning")
        if args.profile != "stock":
            args.mini_expert_warps = 2
        if args.profile in ("measured", "mini-parity"):
            if args.profile == "mini-parity" and args.output.resolve() == (ROOT / "staging/plugin").resolve():
                parser.error("Stage the parity diagnostic in a separate --output directory")
            args.mini_projection = "lut-32x128+lut-32x64"
            args.mini_linear_plan = ROOT / "scripts/mini-mi210-linear.json"
            args.mini_decode_waves = 3
    print(build(args.output.resolve(), args.offline, args.mini_expert_warps,
                args.mini_projection, read(args.mini_linear_plan) if args.mini_linear_plan else None,
                args.mini_decode_waves, mini_parity=args.profile == "mini-parity",
                mini_fusion=args.mini_fusion[0] if args.mini_fusion else None))


if __name__ == "__main__":
    main()
