"""Generate component-only Mini experiments from the hash-checked parity site."""

import ast
import re
from pathlib import Path

from cdna2.io import digest, read
from cdna2.models import DATA
from cdna2.verifier import projection_sources
from scripts.prefill_stage import PLANNER, paired_kernel


def section(source, name):
    (node,) = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    return "\n".join(source.splitlines()[node.decorator_list[0].lineno - 1 : node.end_lineno]) + "\n"


def expert(source):
    """Prime one packed fragment. Load the successor before decoding the current fragment."""
    loop = source.index("    for start in range(0, K, BK):")
    start = source.index("        wrow = e * N", loop)
    end = source.index("            if NV:", start)
    prime = """    tl.static_assert(LOADER == 2)
    tl.static_assert(K % BK == 0)
    wrow = e * N + n[:, None]
    wp = W + wrow * (K // pack) + tl.arange(0, BK // pack)[None, :]
    sp = S + wrow * (K // group) + tl.arange(0, BK // group)[None, :]
    next_raw = tl.load(wp)
    next_scale = tl.load(sp)
"""
    body = """        if LOADER:
            raw = next_raw
            s = next_scale
            future = start + BK
            valid_w = future // pack + tl.arange(0, BK // pack)[None, :] < K // pack
            valid_s = future // group + tl.arange(0, BK // group)[None, :] < K // group
            next_raw = tl.load(wp + future // pack, valid_w, other=0)
            next_scale = tl.load(sp + future // group, valid_s, other=0)
"""
    return source[:loop] + prime + source[loop:start] + body + source[end:]


def attention(source, kv):
    """One split-strided lookahead. Every indirect load uses the matching logical key mask."""
    start = source.index("    for i in range(num_iters):")
    body = source.index("        keys =", start)
    finish = source.index("        s = tl.dot", body)
    value = source.index("        v = tl.load(", finish)
    tail = source.index("        acc = acc * alpha", value)
    kv_load = source[source.index("        k = tl.load(", body) : finish] + source[value:tail]
    addr = source[body : source.index("        k = tl.load(", body)]
    current = addr[: addr.index("        page =")] + "        page = ahead_page\n        slot = keys % PAGE\n"
    load = addr + (kv_load if kv else "")
    for name in ("keys", "key_valid", "page", "slot", "k", "v"):
        load = re.sub(r"\b" + name + r"\b", "ahead_" + name, load)
    prime = re.sub(r"^    ", "", load.replace("n_first + i * step", "n_first"), flags=re.M)
    advance = load.replace("n_first + i * step", "n_first + (i + 1) * step")
    if kv:
        current += "        k = ahead_k\n        v = ahead_v\n"
    return (
        source[:start]
        + prime
        + source[start:body]
        + current
        + advance
        + ("" if kv else source[source.index("        k = tl.load(", body) : finish])
        + source[finish:value]
        + ("" if kv else source[value:tail])
        + source[tail:]
    )


def generate(site):
    lock = read(DATA / "backend.lock.json")

    def read_op(name):
        key = "ops/" + name + ".py"
        text = (site / "cdna2_inkling" / key).read_text(encoding="utf8")
        profile = "mini-parity" if name == "attention" else "measured"
        if digest(text) != lock[profile][key]:
            raise ValueError("Changed Mini source " + name)
        return text

    base = read_op("cdna2")
    signed = projection_sources(base)
    regular = section(signed, "_grouped_mm")
    packed = section(signed, "_packed_mm").replace("def _packed_mm(", "def _grouped_mm(")
    parts = [signed, PLANNER, read_op("linear"), read_op("loop")]
    for tag, body in (("lut", regular), ("int", packed)):
        pair = paired_kernel(body + "\ndef project(")
        for label, kernel, orig in (("single", body, "_grouped_mm"), ("pair", pair, "_paired_mm")):
            for pf in (False, True):
                name = f"_{label}_{tag}" + ("_next" if pf else "")
                text = expert(kernel) if pf else kernel
                parts.append(text.replace("def " + orig + "(", "def " + name + "("))
    attn = read_op("attention")
    parts.append(section(attn, "_rel_attention_kernel"))
    for kv, tag in ((False, "page"), (True, "kv")):
        code = attention(section(attn, "_rel_attention_kernel"), kv)
        parts.append(code.replace("def _rel_attention_kernel(", "def _ahead_" + tag + "("))
    # Extract only Triton functions. Never import the worker, a runtime or the installed plugin.
    definitions = []
    for piece in parts:
        lines = piece.splitlines()
        for node in ast.parse(piece).body:
            if isinstance(node, ast.FunctionDef) and any(
                ast.unparse(d).startswith("triton.jit") for d in node.decorator_list
            ):
                definitions.append("\n".join(lines[node.decorator_list[0].lineno - 1 : node.end_lineno]))
    return (
        "# SPDX-License-Identifier: Apache-2.0\n# Derived from vLLM and the local Mini component studies.\n"
        "import triton\nimport triton.language as tl\n\n" + "\n\n".join(definitions) + "\n"
    )


def load(site, dest):
    path = Path(dest) / "components.py"
    path.write_text(generate(site), encoding="utf8", newline="\n")
    ns = dict(__name__="mini_prefetch_components")
    exec(compile(path.read_text(encoding="utf8"), str(path.resolve()), "exec"), ns)
    return ns
