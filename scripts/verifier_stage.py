"""Build isolated verifier candidates from the locked parity and Fusion A wheels."""
import json
import textwrap
from zipfile import ZipFile

from cdna2 import fusion, stage, verifier
from cdna2.io import canonical, digest, read
from cdna2.runtime import verified_site
from scripts import prefill_stage
from scripts.dspark_pair import require
from scripts.verifier_select import validate

replace = fusion.replace
OPS = "ops/cdna2.py"


def variants(table):
    validate(table)
    kinds = [k for k, values in table.items() if values]
    if len(kinds) == 2:
        kinds.append("both")
    result = {}
    for key in sorted(kinds):
        selected = {k: v if key in (k, "both") else {} for k, v in table.items()}
        for base in ("control", "A"):
            result[("A-" if base == "A" else "") + key] = base, selected
    return result


def adapt(control, base, table, *, joint=False):
    """No external code is interpolated. Only whitelisted launch tuples and keys."""
    if joint:
        from cdna2.mini_kv_dspark import TABLE
        require(base == "control" and table == TABLE, "Expected fixed packed Mini DSpark plan")
    else:
        validate(table)
    table = json.loads(canonical(table))
    src = control.copy()
    if base == "A":
        src.update(fusion.adapt(control, "A"))
    elif base != "control":
        raise ValueError("Unsupported parent")
    loop = src["loop.py"]
    anchor = "        num_tokens, hidden = inputs_embeds.shape"
    loop = replace(loop, anchor, """        from .ops.cdna2 import verifier_launches
        with verifier_launches.target(inputs_embeds.shape[0]):
            return self._verifier_forward(positions, inputs_embeds)

    def _verifier_forward(self, positions, inputs_embeds):
""" + anchor)
    op = src[OPS]
    if table["expert"]:
        expanded = verifier.projection_sources(control[OPS])
        extra = expanded[expanded.index("@triton.jit\ndef _thin_mm("):]
        op = replace(op, "def project(", extra + "def project(")
        if base == "A":
            op = replace(op, "*, prepared=None):", "*, prepared=None, choice='control'):")
        else:
            op = replace(op, "routing, rows, repeat):", "routing, rows, repeat, *, choice='control'):")
        grid = "    _grouped_mm[(min(expert_ids.numel(), max_blocks), n // bn)]("
        op = replace(op, grid, """    kernel = _grouped_mm
    if choice in ("thin", "thin64"):
        kernel = _thin_mm
        if choice == "thin64":
            bk = 64
    elif nv and choice == ("packed_w13" if repeat == 8 else "packed_w2"):
        kernel = _packed_mm
""" + grid.replace("_grouped_mm", "kernel"))
        moe = src["moe.py"]
        a = moe.index("        routing = moe_align_block_size(")
        b = moe.index("        def project(a, name, repeat):", a)
        moe = moe[:a] + """        choice = cdna2.verifier_launches.expert(x.shape[0], hasattr(exp, "w13_weight_amax"))
        if choice in cdna2.dispatch.PLANNED:
            routing = cdna2.dispatch.align(ids)
        else:
""" + textwrap.indent(moe[a:b], "    ") + moe[b:]
        moe = replace(moe, "                ids.numel(),\n                repeat,",
                      "                ids.numel(),\n                repeat,\n                choice=choice,")
        if base == "A":
            moe = replace(moe, "1, prepared=maxima,", "1, prepared=maxima, choice=choice,")
        src["moe.py"] = moe
        if joint:
            op = replace(op, 'choice == ("packed_w13" if repeat == 8 else "packed_w2")',
                         'choice == "packed_both"')

    if table["linear"]:
        line = "    out = torch.empty(\n        (groups if split else 1, tokens, n),"
        src["ops/linear.py"] = replace(src["ops/linear.py"], line, """    from .cdna2 import verifier_launches
    block_n, warps, split = verifier_launches.linear(
        tokens, 0, n, hidden, (block_n, warps, split))
""" + line)
        line = "        _grouped_linear_kernel[(streams, triton.cdiv(tokens, bm), triton.cdiv(n, bn))]("
        src["ops/loop.py"] = replace(src["ops/loop.py"], line, """        from .cdna2 import verifier_launches
        bn, warps, _ = verifier_launches.linear(tokens, streams, n, k, (bn, warps, False))
""" + line)
    src[OPS] = (op + "\n\nfrom cdna2 import verifier_dispatch as dispatch\n"
                + f"verifier_launches = dispatch.Dispatch({table!r})\n")
    if joint:
        src[OPS] += "from cdna2.mini_kv_dspark import WIDTHS\nverifier_launches.widths = WIDTHS\n"
    src["loop.py"] = loop
    stage.check_router(src["model.py"], src["moe.py"])
    for name, source in src.items():
        compile(source, name, "exec")
    return src


def prepare(builds, name, selection, *, create=False):
    control = builds / "control/site"
    if name in ("control", "A"):
        return fusion.verify(builds / name / "site", name, control)
    base, table = variants(selection["table"])[name]
    parent = builds / base
    identity = fusion.verify(parent / "site", base, control)
    require(selection["source"] in ("device", "synthetic")
            and selection["build"] == ("synthetic" if selection["source"] == "synthetic"
                                       else verified_site(control)), "Wrong selection provenance")
    src = adapt(stage.check_tree(control / "cdna2_inkling", "mini-parity"), base, table)
    changed = {"cdna2_inkling/" + k: v.encode() for k, v in src.items()
               if (parent / "site/cdna2_inkling" / k).read_text(encoding="utf8") != v}
    files = prefill_stage.wheel_payload(parent, changed)
    dest = builds / name
    metadata = dict(base=base, parent=identity, choice=digest(selection), table=table, source=selection["source"])
    if create:
        prefill_stage.write_wheel(parent, dest, files, verifier=metadata)
    site = dest / "site"
    build = read(dest / "build.json")
    fingerprint = verified_site(site)
    require(build == dict(read(parent / "build.json"), site_hash=fingerprint, wheel_sha256=build["wheel_sha256"],
                          verifier=metadata), "Changed verifier manifest")
    with ZipFile(dest / build["wheel"]) as z:
        require(sorted(z.namelist()) == sorted(files) == sorted(p.relative_to(site).as_posix()
                for p in site.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
                and all(data == z.read(k) == (site / k).read_bytes() for k, data in files.items()),
                "Unexpected candidate wheel contents")
    return fingerprint
