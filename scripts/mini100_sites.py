"""Isolated bundled seven-proposal experiments. No changes to the installed backend."""
import argparse
from pathlib import Path
from textwrap import indent
from zipfile import ZipFile

from cdna2 import dspark
from cdna2.fusion import replace
from cdna2.io import read
from cdna2.runtime import verified_site
from scripts import mini_dspark_stage
from scripts.dspark_pair import require
from scripts.prefill_stage import wheel_payload, write_wheel

OPS = "cdna2_inkling/ops/cdna2.py"
MOE = "cdna2_inkling/moe.py"
DRAFT = "cdna2_inkling/dspark.py"
PICK = "cdna2_inkling/ops/dspark.py"
TARGET = "cdna2/mini.py"
ARMS = ("bf16", "epilogue", "cache", "pick", "combined")

# Retain the intermediate BF16 rounding before using the two 16-bit words
# to address the FP32 tables. Do not approximate the capped gate with SiLU.
STORE = """    bits = acc.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    g, u = tl.split(tl.reshape(bits, (BM, BN // 2, 2)))
    gate = tl.load(Table + g.to(tl.int32))
    up = tl.load(Table + 65536 + u.to(tl.int32))
    gamma = tl.load(Gamma + r, r < R, other=0.0)
    y = (gate * up) * gamma[:, None]
    j = tl.program_id(1) * (BN // 2) + tl.arange(0, BN // 2)
    tl.store(Out + r[:, None] * (N // 2) + j[None, :], y.to(tl.bfloat16), r[:, None] < R)
"""

# Preserve packed projection scheduling, decoding, FP32 dot order and scaling.
def epilogue(op, moe, target):
    start = op.index("@triton.jit\ndef _packed_mm(")
    end = op.index("def project(", start)
    kernel = op[start:end]
    kernel = replace(kernel, "_packed_mm(\n", "_activated_w13(\n    Gamma,\n    Table,\n")
    kernel = replace(kernel, "    tl.store(Out + r[:, None] * N + n[None, :], acc.to(tl.bfloat16), r[:, None] < R)", STORE)
    op = op[:end] + kernel + op[end:]
    op = replace(op, "*, choice='control'):", "*, choice='control', activation=None):")
    op = replace(op, "    out = x.new_zeros((rows, n), dtype=torch.bfloat16)", """    if activation is not None:
        if not (choice == "packed_both" and nv and repeat == 8 and k == n == 2304
                and rows == m * 8 and weight.shape[0] == 128):
            raise ValueError("Unexpected fused W13 layout")
    out = x.new_zeros((rows, n if activation is None else n // 2), dtype=torch.bfloat16)""")
    op = replace(op, "        kernel = _packed_mm",
                 "        kernel = _packed_mm if activation is None else _activated_w13")
    op = replace(op, "        act,\n        weight.view", "        *(activation or ()),\n        act,\n        weight.view")
    target = replace(target, '        fusion = getattr(ops, "MINI_FUSION", None)', '''        from cdna2.fusion_ops import activation_table
        table = activation_table(self.model.layers[0].mlp.gate.weight.device)
        for layer in self.model.layers:
            layer.mlp._verifier_table = table
        fusion = getattr(ops, "MINI_FUSION", None)''')
    moe = replace(moe, "        def project(a, name, repeat):", """        def project(a, name, repeat, activation=None):""")
    moe = replace(moe, "                choice=choice,", "                choice=choice, activation=activation,")
    a = moe.index('        pairs = project(x, "w13", gate.topk)')
    b = moe.index('        down = project(activated, "w2", 1)', a)
    moe = moe[:a] + '''        table = getattr(self, "_verifier_table", None)
        if (choice == "packed_both" and exp.ep_size == 1 and exp.num_experts == 128
                and exp.intermediate_size == 1152 and exp.gate_cap == 4 and exp.up_cap == 25
                and gate.topk == 8 and x.shape[1] == 2304 and x.dtype == torch.bfloat16
                and gamma.shape == (x.shape[0], 8) and gamma.dtype == torch.float32
                and gamma.is_contiguous() and gamma.device == x.device
                and table is not None and table.shape == (2, 65536) and table.dtype == torch.float32
                and table.device == x.device and table.is_contiguous()):
            activated = project(x, "w13", 8, (gamma, table))
            cdna2.verifier_launches.seen.add(f"activated/{x.shape[0]}")
        else:
''' + indent(moe[a:b], "    ") + moe[b:]
    return {OPS: op, MOE: moe, TARGET: target}


def cache(draft):
    # Attach after loading and folding, before graph capture. Use exactly the
    # original sliced transposes, once. Keep the parameter and state dict intact.
    hook = "        head.rnn_bias = head.rnn_proj.bias.float()"
    draft = replace(draft, hook, hook + """
        cut = 2 * head.markov_rank
        head.register_buffer("_step_fp32", head.rnn_proj.weight[:, :cut].T.float(), persistent=False)
        head.register_buffer("_context_fp32", head.rnn_proj.weight[:, cut:].T.float(), persistent=False)""")
    for view, attr in ((": 2 * self.markov_rank", "_step_fp32"), ("2 * self.markov_rank :", "_context_fp32")):
        draft = replace(draft, f"        weight = self.rnn_proj.weight[:, {view}]\n", "")
        draft = replace(draft, "inputs.float(), weight.T.float()" if attr == "_step_fp32" else
                        "inputs.flatten(0, 1).float(), weight.T.float()",
                        ("inputs.float(), " if attr == "_step_fp32" else "inputs.flatten(0, 1).float(), ") + "self." + attr)
    return draft


def pick(source):
    # Keep the previous BF16 addition / softcap kernel exactly as compiled.
    # The isolated Mini worker requires TP1. Larger inputs use the original code.
    source = replace(source, '    logits[:, valid:] = float("-inf")', '''    if (valid == 200058 and 1 <= logits.shape[0] <= 4 and logits.shape[1] >= valid
            and logits.is_contiguous() and logits.is_cuda):
        return _pick_valid(logits, valid)
    logits[:, valid:] = float("-inf")''')
    return source + "\n" + Path(__file__).with_name("mini100_pick.py").read_text(encoding="utf8").split("# STAGE\n")[1]


def changes(site, arm):
    require(arm in ARMS[1:], "Unknown decode study")
    def load(name):
        return (site / name).read_text(encoding="utf8")
    files = {}
    if arm in ("epilogue", "combined"):
        files.update(epilogue(load(OPS), load(MOE), load(TARGET)))
    if arm in ("cache", "combined"):
        files[DRAFT] = cache(load(DRAFT))
    if arm in ("pick", "combined"):
        files[PICK] = pick(load(PICK))
    for key, source in files.items():
        compile(source, key, "exec")
    return {k: v.encode() for k, v in files.items()}


def prepare(builds, create=False):
    sites = mini_dspark_stage.prepare(builds, bf16_only=True)
    parent = builds / "bf16"
    base = read(parent / "build.json")
    for arm in ARMS[1:]:
        dest = builds / arm
        files = wheel_payload(parent, changes(parent / "site", arm))
        meta = dict(arm=arm, parent=sites["bf16"], draft=dspark.draft_lock()["sha256"])
        if create:
            write_wheel(parent, dest, files, mini100=meta)
        sites[arm] = verified_site(dest / "site")
        manifest = read(dest / "build.json")
        require(manifest == dict(base, mini100=meta, site_hash=sites[arm],
                                 wheel_sha256=manifest["wheel_sha256"]), "Wrong trial metadata")
        with ZipFile(dest / base["wheel"]) as z:
            require(sorted(z.namelist()) == sorted(files) == sorted(
                p.relative_to(dest/"site").as_posix() for p in (dest/"site").rglob("*")
                if p.is_file() and "__pycache__" not in p.parts)
                and all(z.read(k) == data == (dest/"site"/k).read_bytes() for k, data in files.items()),
                "Unexpected trial wheel payload")
    require(len(set(sites.values())) == len(ARMS), "Duplicate trial")
    return sites


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    print(prepare(args.builds, args.create))
