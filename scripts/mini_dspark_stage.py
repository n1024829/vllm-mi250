"""Stage the two packed Mini DSpark wheels from a fresh offline parity control."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from cdna2 import backend, fusion
from cdna2.io import digest, read
from cdna2.mini_kv_dspark import TABLE
from cdna2.models import ROOT
from cdna2.runtime import verified_site
from scripts import mini_kv_stage, verifier_stage
from scripts.prefill_stage import wheel_payload, write_wheel


def adapt(src, core, arm):
    if arm not in ("int8", "bf16"):
        raise ValueError("Unknown target KV")
    src = backend.check_sources(src, "mini-parity")
    packed = verifier_stage.adapt(src, "control", TABLE, joint=True)
    changes = {"cdna2_inkling/" + k: v for k, v in packed.items() if v != src[k]}
    if arm == "int8":
        mixed = mini_kv_stage.adapt(src, core["cache.py"], core["mini.py"])
        # The joint worker checks both configurations before constructing the
        # model. The ordinary control's spec-is-None guard stays in its wheel.
        mixed["cdna2/mini.py"] = fusion.replace(mixed["cdna2/mini.py"],
            '        from .mini_kv import validate\n'
            '        validate(vllm_config, os.environ.get("CDNA2_MINI_INT8_KV"))\n', '')
        for key, text in mixed.items():
            if key in changes and text != src[key.removeprefix("cdna2_inkling/")]:
                raise ValueError(f"Overlapping packed and KV transforms in {key}")
            changes.setdefault(key, text)
    changes["cdna2/mini_kv_dspark.py"] = fusion.replace(
        core["mini_kv_dspark.py"], "ARM = None", f"ARM = {arm!r}")
    for name, text in changes.items():
        compile(text, name, "exec")
    return changes


def prepare(builds, *, create=False, bf16_only=False):
    parent = builds / "control"
    site = parent / "site"
    identity = fusion.verify(site, "control", site)
    base = read(parent / "build.json")
    src = backend.read_tree(site / "cdna2_inkling")
    core = {}
    for name in ("mini_kv_dspark.py", "mini_kv.py", "cache.py", "mini.py", "dspark.py",
                 "dspark_worker.py", "dspark_config.py", "verifier_dispatch.py"):
        core[name] = (site / "cdna2" / name).read_text(encoding="utf8")
        if core[name] != (ROOT / "cdna2" / name).read_text(encoding="utf8"):
            raise ValueError(f"Rebuild the Mini parity control with current {name}")
    result = {}
    for arm in (("bf16",) if bf16_only else ("bf16", "int8")):
        dest = builds / arm
        changes = adapt(src, core, arm)
        files = wheel_payload(parent, {k: v.encode() for k, v in changes.items()
                                     if v != (site / k).read_text(encoding="utf8")})
        meta = dict(target=arm, draft="bfloat16", table=digest(TABLE), parent=identity)
        if create:
            write_wheel(parent, dest, files, mini_dspark=meta)
        result[arm] = verified_site(dest / "site")
        manifest = read(dest / "build.json")
        if manifest != dict(base, mini_dspark=meta, site_hash=result[arm],
                            wheel_sha256=manifest["wheel_sha256"]):
            raise ValueError("Mismatched Mini DSpark build")
        installed = {p.relative_to(dest / "site").as_posix() for p in (dest / "site").rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts}
        with ZipFile(dest / manifest["wheel"]) as z:
            if (sorted(z.namelist()) != sorted(files) or installed != files.keys()
                    or any(z.read(k) != data or (dest / "site" / k).read_bytes() != data
                           for k, data in files.items())):
                raise ValueError("Unexpected Mini DSpark payload")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("--create", action="store_true")
    cli.add_argument("--bf16-only", action="store_true")
    args = cli.parse_args()
    print(prepare(args.builds, create=args.create, bf16_only=args.bf16_only))
