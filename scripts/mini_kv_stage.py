"""Build an isolated full-attention INT8 site from a verified Mini parity wheel."""
import argparse
import ast
from pathlib import Path
from zipfile import ZipFile

from cdna2 import backend
from cdna2.fusion import replace
from cdna2.io import read, sha
from cdna2.models import ROOT
from cdna2.runtime import verified_site
from scripts.prefill_stage import wheel_payload, write_wheel


# Each 264-byte cell contains K[128], V[128], then two aligned FP32 scales.
# The base pointer of a sliced V view is already 128 bytes into the cell.
STORE = """    if key_cache_ptr.dtype.element_ty == tl.int8:
        tl.static_assert(DYNAMIC and D == 128 and W == 4)
        # Encode the value the BF16 writer would have stored.
        rounded = y.to(tl.bfloat16).to(tl.float32)
        peak = tl.max(tl.abs(rounded), 1)
        step = tl.maximum(tl.div_rn(peak, 127.0), 1.0e-6)
        scaled = rounded * tl.div_rn(1.0, step)[:, None]
        codes = tl.where(scaled < 0, scaled - 0.5, scaled + 0.5)
        code = tl.maximum(-127.0, tl.minimum(127.0, codes)).to(tl.int8)
        offset = ((safe // kv_block_size) * stride_kv_blk
                  + (safe % kv_block_size) * stride_kv_n + head * stride_kv_h)
        ptr = key_cache_ptr + offset + 256 + tl.program_id(2) * 4
        tl.store(ptr.to(tl.pointer_type(tl.float32)), step, mask=kv_slot >= 0)
        tl.store(dst, code, mask=(kv_slot >= 0)[:, None])
    else:
"""


def kernels(reader, writer):
    for x, offset, anchor in (("k", 256, "s = tl.dot(q, tl.trans(k))"),
                              ("v", 132, "acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)")):
        ptr = x.upper()
        marker = "        " + anchor
        reader = replace(reader, marker, f"""        if {ptr}.dtype.element_ty == tl.int8:
            tl.static_assert(WINDOW == -1 and not DRAFT and SPLIT and D == 128 and GROUP == 3)
            ptr = ({ptr} + page * stride_{x}b + slot * stride_{x}p + kv_head * stride_{x}h + {offset})
            step_{x} = tl.load(ptr.to(tl.pointer_type(tl.float32)), key_valid, other=0.0)
            {x} = ({x}.to(tl.float32) * step_{x}[:, None]).to(tl.bfloat16)
""" + marker)
    original = "    tl.store(dst, y.to(cache.dtype.element_ty), mask=(kv_slot >= 0)[:, None])"
    writer = replace(writer, original, STORE + "    " + original)
    return reader, writer


def adapt(src, cache, mini):
    """Only the experimental site's target owns the new storage format."""
    src = backend.check_sources(src, "mini-parity").copy()
    src["ops/attention.py"], src["ops/sconv.py"] = kernels(src["ops/attention.py"], src["ops/sconv.py"])
    src["attention.py"] = replace(src["attention.py"], "        key_cache, value_cache = kv_cache.transpose",
        """        if not self.is_local:
            if (kv_cache.dtype != torch.int8 or kv_cache.ndim != 4 or kv_cache.shape[1] != 8
                    or kv_cache.shape[-1] != 264 or kv_cache.stride(-1) != 1
                    or any(s % 4 for s in kv_cache.stride()[:-1]) or kv_cache.storage_offset() % 4):
                raise ValueError("Invalid Mini full INT8 cache or scale alignment")
            cells = kv_cache.transpose(1, 2)
            return cells[..., :128], cells[..., 128:256]
        if kv_cache.dtype != torch.bfloat16:
            raise ValueError("Sliding cache must remain BF16")
        key_cache, value_cache = kv_cache.transpose""")
    # The planner pads the 32-token BF16 and 8-token conv pages to 135168
    # bytes. Leaving the conv block at four would waste half of that page.
    init = "        super().__init__(hidden_size=hidden_size * tp_size, **kwargs)"
    src["sconv.py"] = replace(src["sconv.py"], init, init + "\n        self.block_size = 8")
    cache = replace(cache, "    return FullAttentionManager.layer_config(spec)", """    import torch
    spec = AttentionSpec(block_size=64, num_kv_heads=8, head_size=128,
                         dtype=torch.int8, state_content_bytes=264)
    return FullAttentionManager.layer_config(spec)""")
    init = "        validate_loop_config(vllm_config.model_config.hf_config.text_config)"
    mini = replace(mini, init, """        from .mini_kv import validate
        validate(vllm_config, os.environ.get("CDNA2_MINI_INT8_KV"))
""" + init)
    mini = replace(mini, '"kv": dtype,', '"kv": "int8_full_bf16_sliding", "kv_scale": "fp32_per_token_head",')
    files = {"cdna2_inkling/" + k: v for k, v in src.items()}
    files.update({"cdna2/cache.py": cache, "cdna2/mini.py": mini})
    for name, data in files.items():
        compile(data, name, "exec")
    return files


def prepare(root, *, create=False):
    parent, dest = root / "control", root / "int8"
    base = parent / "site"
    fingerprint = verified_site(base)
    control = read(parent / "build.json")
    if (control.get("diagnostic") != "mini-parity" or "mini_kv" in control
            or (base / "cdna2/mini_kv.py").read_text(encoding="utf8")
            != (ROOT / "cdna2/mini_kv.py").read_text(encoding="utf8")):
        raise ValueError("Rebuild the ordinary Mini parity control with the reviewed admission rules")
    src = backend.read_tree(base / "cdna2_inkling")
    files = adapt(src, *((base / "cdna2" / name).read_text(encoding="utf8")
                         for name in ("cache.py", "mini.py")))
    changes = {k: v.encode() for k, v in files.items() if v != (base / k).read_text(encoding="utf8")}
    expected = wheel_payload(parent, changes)
    meta = dict(algorithm="int8_full_bf16_sliding", control=fingerprint)
    if create:
        write_wheel(parent, dest, expected, mini_kv=meta)
    identity = verified_site(dest / "site")
    manifest = read(dest / "build.json")
    if manifest != dict(control, mini_kv=meta, site_hash=identity,
                        wheel_sha256=manifest["wheel_sha256"]):
        raise ValueError("Changed Mini KV build record")
    installed = {p.relative_to(dest / "site").as_posix() for p in (dest / "site").rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts}
    with ZipFile(dest / manifest["wheel"]) as z:
        if installed != expected.keys() or sorted(z.namelist()) != sorted(expected) or any(
                z.read(k) != data or (dest / "site" / k).read_bytes() != data for k, data in expected.items()):
            raise ValueError("Unexpected Mini KV payload")
    return dict(control=fingerprint, int8=identity)


def kernel_source(site):
    """Extract exactly the staged JIT functions for offline compilation or replay."""
    text = "# SPDX-License-Identifier: Apache-2.0\n# Modified for Mini KV diagnostics.\n"
    text += "import triton\nimport triton.language as tl\n"
    names = {"_cached_taps", "_cached_tap", "_tap_sum", "_conv", "_l2_clip",
             "qr_clip_rel_tokens", "_attn_prologue_kernel", "_kv_conv_tile",
             "_sigmoid", "_split_combine_kernel", "_rel_attention_kernel"}
    for name in ("norm", "sconv", "attention"):
        module = (site / f"cdna2_inkling/ops/{name}.py").read_text(encoding="utf8")
        lines = module.splitlines(keepends=True)
        for f in ast.parse(module).body:
            if isinstance(f, ast.FunctionDef) and f.name in names:
                names.remove(f.name)
                text += "\n" + "".join(lines[f.decorator_list[0].lineno-1:f.end_lineno])
    if names:
        raise ValueError(f"Missing kernels {names}")
    return text


def review(builds, compiled, replayed, layout):
    """Cross-check local CPU artefacts before taking this particular pair to hardware."""
    from scripts.mini_kv_probe import geometry

    identity = prepare(builds)
    comp, run = (read(p / "summary.json") for p in (compiled, replayed))
    pages = read(layout)
    if any(m["builds"] != identity or m["device_execution"] is not False for m in (comp, run, pages)):
        raise ValueError("Mismatched CPU builds")
    for path, report in ((compiled, comp), (replayed, run)):
        if report["triton"] != "3.9.0" or report["script_sha256"] != sha(ROOT / "scripts/mini_kv_fused.py"):
            raise ValueError("Stale Triton harness")
        for file, arm, key in (("fused.py", "int8", "source_sha256"), ("control.py", "control", "control_sha256")):
            if (report[key] != sha(path / file) or report[key] != comp[key]
                    or (path / file).read_text(encoding="utf8") != kernel_source(builds / arm / "site")):
                raise ValueError("Stale staged kernels")
    if (run["replay_sha256"] != sha(ROOT / "scripts/mini_kv_replay.py")
            or pages["script_sha256"] != sha(ROOT / "scripts/mini_kv_layout.py")):
        raise ValueError("Stale replay or layout probe")
    for key, path, count in (("objects", compiled, 13), ("controls", compiled / "control", 8)):
        if len(comp[key]) != count or any(
                sha(path / (name + ".hsaco")) != obj["sha256"] for name, obj in comp[key].items()):
            raise ValueError("Missing or changed gfx90a object")
    for name, control in comp["controls"].items():
        if (comp["same_text"].get(name) is not True
                or control["stats"]["text_sha256"] != comp["objects"][name]["stats"]["text_sha256"]):
            raise ValueError("Changed BF16 machine code")
    rows = run["replay"]
    actual = [(r["layer"], r["loop"]) for r in rows if r["real_weights"]]
    if (actual != geometry(1)["visits"] or len(rows) != 12
            or [r["length"] for r in rows[:4]] != [5, 9, 65, 129]
            or not rows[0]["masked"] or not rows[2]["swapped_scales_rejected"]
            or not rows[2]["token_major"] or rows[3]["raw_prefill"]["orders"] != 2):
        raise ValueError("Incomplete replay. Include the verified Mini checkpoint")
    sizes = [v["history_bytes_256k"] for v in pages["layouts"]]
    if (sizes != [8 * 2**30, 8 * 2**30, 4224 * 2**20] * 2 or pages["hits"]["branch"] != 262144
            or pages["control_hits"]["branch"] != 262144 or pages["hits"]["repeat"] != 262592
            or pages["control_hits"]["repeat"] != 262624):
        raise ValueError("Changed layout or prefix reuse")
    return dict(builds=identity, device_execution=False, history_bytes_saved=sizes[0]-sizes[2],
                scale_words=sum(r["scale_words"] for r in rows), output_words=sum(r.get("words", 0) for r in rows),
                changed_vs_bf16=sum(r.get("changed", 0) for r in rows), max_abs=max(r.get("max_abs", 0) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--create", action="store_true")
    mode.add_argument("--review", type=Path, nargs=3, metavar=("COMPILE_DIR", "REPLAY_DIR", "LAYOUT_JSON"))
    args = parser.parse_args()
    print(review(args.builds, *args.review) if args.review else prepare(args.builds, create=args.create))
