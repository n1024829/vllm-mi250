"""Isolated, offline Mini load experiment wheels. No installed plugin is edited."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from cdna2 import fusion, stage
from cdna2.io import digest, read
from cdna2.runtime import verified_site
from scripts import mini_dspark_bench, mini_dspark_stage, prefill_stage
from scripts.dspark_pair import require
from scripts.prefetch_variants import expert, section

replace = fusion.replace
ARMS = ("bf16", "wide", "direct4", "prefill-control", "prefill")
OPS = "cdna2_inkling/ops/cdna2.py"
JOINT = "cdna2/mini_kv_dspark.py"


def depth(arm):
    return 4 if arm == "direct4" else 7


def table(arm):
    require(arm in ARMS, "Unknown load experiment")
    return dict(expert={f"{n*(depth(arm)+1)}/nvfp4": "packed_both" for n in range(1, 5)}, linear={})


def settings(builds, sites, arm):
    # Both long-prompt arms keep the short 512-row scheduler and caching off.
    length = 8704 if arm.startswith("prefill") else 4096
    cfg = mini_dspark_bench.settings_for(builds, sites, "bf16", "greedy", 4096)
    cfg.update(site=(builds/arm/"site").as_posix(), site_sha256=sites[arm], length=length,
               arm=arm, depth=depth(arm), clients=[1] if length == 8704 else [1, 2, 4])
    cmd = cfg["argv"]
    cmd[cmd.index("--max-model-len")+1] = str(length)
    if arm == "direct4":
        index = cmd.index("--speculative-config")+1
        cmd[index] = json.dumps(dict(json.loads(cmd[index]), num_speculative_tokens=4))
        cfg["env"]["CDNA2_MINI_WIDTH"] = "direct4"
    return cfg


def direct_four(load):
    # The config hook validates the original published shape before changing
    # the in-memory HF block sizes. Subsequent checks see the adapted shape.
    config = load("cdna2/dspark_config.py")
    config = replace(config, "            joint.validate_draft(spec, capture)",
                     '            configure(spec, "direct4", capture)')
    joint = replace(load(JOINT), "WIDTHS = (8, 16, 24, 32)", "WIDTHS = (5, 10, 15, 20)")
    joint = replace(joint, '(mini_width.ENV, "CDNA2_DSPARK_VARIANT",',
                    '("CDNA2_DSPARK_VARIANT",')
    joint = replace(joint, "    dspark.validate_spec(spec, capture, sampler=sampler)", '''    from copy import copy
    hf = spec.draft_model_config.hf_config
    if (os.environ.get(mini_width.ENV) != "direct4" or sampler != "greedy"
            or (spec.num_speculative_tokens, hf.draft_block_size, hf.dspark_block_size) != (4, 5, 4)):
        raise ValueError("Wrong direct-four configuration")
    original = copy(spec)
    original.num_speculative_tokens = 7
    original.draft_model_config = copy(spec.draft_model_config)
    orig = original.draft_model_config.hf_config = copy(hf)
    orig.draft_block_size, orig.dspark_block_size = 8, 7
    dspark.validate_spec(original, capture, sampler=sampler)''')
    joint = replace(joint, "num_query_per_req != 8 or worker.num_speculative_steps != 7",
                    "num_query_per_req != 5 or worker.num_speculative_steps != 4")
    dispatch = replace(load("cdna2/verifier_dispatch.py"), '"max_query_len", None) != 8',
                       '"max_query_len", None) != 5')
    dispatch = dispatch.replace("tokens // 8", "tokens // 5")
    op = replace(load(OPS), repr(json.loads(json.dumps(table("bf16"), sort_keys=True))),
                 repr(json.loads(json.dumps(table("direct4"), sort_keys=True))))
    return {OPS: op, JOINT: joint, "cdna2/dspark_config.py": config, "cdna2/verifier_dispatch.py": dispatch,
            "cdna2/mini_width.py": replace(load("cdna2/mini_width.py"), "max_num_seqs != 16", "max_num_seqs != 4")}


def prefill(load):
    # Both projections share one aligned tile plan. Odd and leftover tiles
    # use the same decoder as their paired neighbours.
    op = load(OPS)
    packed = section(op, "_packed_mm").replace("_packed_mm(", "_grouped_mm(")
    pair = prefill_stage.paired_kernel(packed + "\ndef project(")
    pair = replace(pair, "        _grouped_mm(", "        _packed_mm(")
    ahead = expert(packed).replace("_grouped_mm(", "_prefill_next(")
    op = replace(op, "def project(", prefill_stage.PLANNER + "\n" + pair + "\n" + ahead + "\ndef project(")
    op = replace(op, "*, choice='control'):", "*, choice='control', widths=None):")
    op = replace(op, "    kernel = _grouped_mm", '''    if widths is not None:
        _paired_mm[(widths.numel(), n // bn)](
            widths, act, weight.view(torch.uint8), scales.view(torch.uint8), row_max,
            amax if nv else row_max, denominator if nv else row_max,
            sorted_ids, expert_ids, padded, out, rows, k, n, repeat, nv, 16, bn, bk,
            LOADER=loader, num_warps=2, num_stages=1, enable_fp_fusion=False,
        )
        return out
    kernel = _prefill_next if choice == "prefill_next" else _grouped_mm''')
    moe = load("cdna2_inkling/moe.py")
    anchor = "        def project(a, name, repeat):"
    moe = replace(moe, anchor, '''        widths = None
        if (choice == "control" and x.shape[0] in (256, 512) and is_forward_context_available()
                and _solo_prefill(get_forward_context(), x.shape[0]) and _mini_layout(x, gate, exp)):
            nv = hasattr(exp, "w13_weight_amax")
            if nv and x.shape[0] == 256:
                choice = "prefill_next"
            else:
                widths = cdna2.plan_pairs(routing, ids.numel())
            cdna2.verifier_launches.seen.add(f"prefill/{x.shape[0]}/" + ("nv" if nv else "mx"))

''' + anchor)
    moe = replace(moe, "                choice=choice,", "                choice=choice, widths=widths,")
    moe += prefill_stage.GUARD
    stage.check_router(load("cdna2_inkling/model.py"), moe)
    return {OPS: op, "cdna2_inkling/moe.py": moe}


def changes(site, arm):
    def load(key):
        return (site/key).read_text(encoding="utf8")
    if arm == "direct4":
        return direct_four(load)
    if arm == "wide":
        # Double output columns only for the two largest NVFP4 verifier
        # batches. Keep BM, BK, accumulation order and decode paths intact.
        return {OPS: replace(load(OPS), "        kernel = _packed_mm",
                             """        kernel = _packed_mm
        if rows in (192, 256):
            bn = 64""")}
    require(arm in ("prefill", "prefill-control"), "Unreviewed wheel")
    return {JOINT: replace(load(JOINT), "length not in (4096, LONG)", "length != 8704"),
            **(prefill(load) if arm == "prefill" else {})}


def prepare(builds, *, create=False):
    return packed_sites(builds, ARMS[1:], changes, table, create=create)


def packed_sites(builds, variants, transform, dispatch_table, *, create):
    """Rebuild and byte-check isolated children of the packed BF16 control."""
    sites = mini_dspark_stage.prepare(builds, bf16_only=True)
    parent = builds/"bf16"
    base = read(parent/"build.json")
    for arm in variants:
        dest = builds/arm
        modified = transform(parent/"site", arm)
        for name, source in modified.items():
            compile(source, name, "exec")
        files = prefill_stage.wheel_payload(parent, {k: v.encode() for k, v in modified.items()})
        meta = dict(parent=sites["bf16"], arm=arm, table=digest(dispatch_table(arm)))
        if create:
            prefill_stage.write_wheel(parent, dest, files, load_study=meta)
        sites[arm] = verified_site(dest/"site")
        manifest = read(dest/"build.json")
        require(manifest == dict(base, site_hash=sites[arm], load_study=meta,
                                 wheel_sha256=manifest["wheel_sha256"]), "Wrong wheel metadata")
        with ZipFile(dest/base["wheel"]) as z:
            require(sorted(z.namelist()) == sorted(files) == sorted(
                p.relative_to(dest/"site").as_posix() for p in (dest/"site").rglob("*")
                if p.is_file() and "__pycache__" not in p.parts)
                and all(z.read(k) == v == (dest/"site"/k).read_bytes() for k, v in files.items()),
                "Wheel payload differs")
    return sites


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    print(prepare(args.builds, create=args.create))
