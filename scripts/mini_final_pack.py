"""Prepare the single Mini check on CPU. Exclude model weights and the checkout."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile

from cdna2.io import canonical, digest, sha
from cdna2.models import ROOT, checkpoint_check
from cdna2.runtime import runtime, site_hash, source_dir
from scripts.mini_dspark_stage import prepare
from scripts.mini_final import fixtures
from scripts.mini_reader_gate import ATTN


def gated_attention(source):
    from cdna2.fusion import replace
    from scripts.mi210.reader_sites import attention

    source = attention(source, "q8local")
    source = replace(source, "        selected = eligible(",
                     "        selected = page == 32 and num_heads == 24 and num_reqs in (1, 2) "
                     "and num_splits == 26 // num_reqs and eligible(")
    source = replace(source, "            reader = _reader_q8local", """            reader = _reader_q8local
            if num_reqs not in _q8local_widths:
                _q8local_widths.add(num_reqs)
                print(f"Mini q8local width={num_reqs}", flush=True)""")
    source += "\n_q8local_widths = set()\n"
    compile(source, ATTN, "exec")
    return source


def pack(builds, checkpoint, dest, *, fuse_w13=False, gate_q8local=False):
    from scripts.mini_pinned import Frontend

    if gate_q8local and not fuse_w13:
        raise ValueError("The q8local gate requires --fuse-w13")
    if fuse_w13:
        from scripts import mini100_sites
        variant = "epilogue"
        site = mini100_sites.prepare(builds)[variant]
    else:
        variant = "bf16"
        site = prepare(builds, bf16_only=True)[variant]
    if missing := checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError(f"Changed Mini snapshot: {missing}")
    frontend = Frontend(source_dir(), checkpoint)
    cases = fixtures(frontend._inkling_tokenizer, frontend.v.render_inkling2_messages)
    dest.mkdir(parents=True)
    job = dest/"mini-final"
    shutil.copytree(builds/variant/"site", job/"site", ignore=shutil.ignore_patterns("__pycache__"))
    if site_hash(job/"site") != site:
        raise ValueError("Packed Mini site changed during bundling")
    build = dict(variant=variant, site=site)
    if gate_q8local:
        from scripts.prefill_stage import wheel_payload
        source = gated_attention((job/"site"/ATTN).read_text(encoding="utf8"))
        for name, data in wheel_payload(builds/variant, {ATTN: source.encode()}).items():
            target = job/"q8local"/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        build["reader_sites"] = dict(original=site, q8local=site_hash(job/"q8local"))
    (job/"build.json").write_text(canonical(build), encoding="utf8")
    for name in ("mini_final.py", "mini_reader_gate.py", "dspark_device.py", "dspark_pair.py", "mi210/long_cache.py"):
        target = job/"scripts"/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/"scripts"/name, target)
    for folder in (job/"scripts", job/"scripts/mi210"):
        (folder/"__init__.py").touch()
    shutil.copyfile(ROOT/"configs/mini-chats-256k.yaml", job/"profile.yaml")
    shutil.copyfile(ROOT/"scripts/mini-final.sh", job/"run.sh")
    (job/"cases.json").write_text(canonical(cases), encoding="utf8")
    (job/"image").write_text(runtime()["stock_image"], encoding="utf8")
    files = sorted(p for p in job.rglob("*") if p.is_file())
    (job/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(job).as_posix()}\n" for p in files),
                                  encoding="utf8", newline="\n")
    archive = dest/"mini-final.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        tar.add(job, arcname=job.name)
    return dict(archive=str(archive), sha256=sha(archive), inputs=digest(cases), **build)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--fuse-w13", action="store_true", help="Use the isolated BF16 epilogue site from mini100_sites")
    cli.add_argument("--gate-q8local", action="store_true", help="Compare both BF16 readers before starting Mini")
    args = cli.parse_args()
    print(json.dumps(pack(args.builds, args.checkpoint, args.dest, fuse_w13=args.fuse_w13,
                          gate_q8local=args.gate_q8local), indent=2))
