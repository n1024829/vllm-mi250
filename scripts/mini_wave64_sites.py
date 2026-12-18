"""Build two narrowly scoped trial wheels from the checked packed BF16 wheel."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from cdna2 import fusion, stage
from cdna2.io import read, sha
from cdna2.mini_kv_dspark import WIDTHS
from cdna2.models import ROOT
from cdna2.runtime import verified_site
from scripts import mini_dspark_stage, prefill_stage
from scripts.dspark_pair import require

ARMS = ("bf16", "argmax", "packed")
KERNEL = ROOT / "scripts/mini_wave64_kernel.py"
MOE = "cdna2_inkling/moe.py"
OPS = "cdna2_inkling/ops/cdna2.py"
BASE = """        # Stable selection gives the lower expert id precedence on exact ties.
        ids = torch.argsort(
            logits.sigmoid() + gate.bias, dim=-1, descending=True, stable=True
        )[:, : gate.topk].contiguous()"""


def marks(arm):
    require(arm in ARMS, "Unexpected router")
    return [] if arm == "bf16" else [f"wave64/{arm}/{n}" for n in WIDTHS]


def changes(site, arm):
    require(arm in ARMS[1:], "Unknown selector")
    moe = (site/MOE).read_text(encoding="utf8")
    model = (site/"cdna2_inkling/model.py").read_text(encoding="utf8")
    stage.check_router(model, moe)
    # Use the same full-target capture context as the verified packed projections.
    # Never key on row count alone. Keep the original branch for prefill and drafts.
    branch = f"""        raw = None
        if (x.shape[0] in cdna2.verifier_launches.widths
                and cdna2.dispatch._active.get() == x.shape[0] and gate.topk == 8):
            ids, raw = cdna2.wave64_select(logits.sigmoid() + gate.bias, logits, {arm == 'packed'})
            cdna2.verifier_launches.seen.add(f"wave64/{arm}/{{x.shape[0]}}")
        else:
""" + "\n".join("    " + line for line in BASE.splitlines())
    moe = fusion.replace(moe, BASE, branch)
    moe = fusion.replace(moe, "selected = torch.nn.functional.logsigmoid(logits.gather(1, ids))",
                         "selected = torch.nn.functional.logsigmoid(logits.gather(1, ids) if raw is None else raw)")
    stage.check_router(model, moe)
    # Reuse the staged vLLM Triton imports.
    kernel = KERNEL.read_text(encoding="utf8")
    ops = (site/OPS).read_text(encoding="utf8") + "\n\n" + kernel[kernel.index("@triton.jit"):]
    result = {MOE: moe, OPS: ops}
    for path, source in result.items():
        compile(source, path, "exec")
    return {k: v.encode() for k, v in result.items()}


def prepare(builds, create=False):
    sites = mini_dspark_stage.prepare(builds, bf16_only=True)
    parent = builds / "bf16"
    base = read(parent/"build.json")
    for arm in ARMS[1:]:
        folder = builds / arm
        files = prefill_stage.wheel_payload(parent, changes(parent/"site", arm))
        meta = dict(parent=sites["bf16"], selector=arm, kernel=sha(KERNEL), marks=marks(arm))
        if create:
            prefill_stage.write_wheel(parent, folder, files, wave64=meta)
        sites[arm] = verified_site(folder/"site")
        manifest = read(folder/"build.json")
        require(manifest == dict(base, site_hash=sites[arm], wave64=meta,
                                 wheel_sha256=manifest["wheel_sha256"]), "Wrong selector metadata")
        actual = {p.relative_to(folder/"site").as_posix() for p in (folder/"site").rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts}
        with ZipFile(folder/base["wheel"]) as z:
            require(sorted(z.namelist()) == sorted(files) and actual == files.keys()
                    and all(z.read(k) == v == (folder/"site"/k).read_bytes() for k, v in files.items()),
                    "Unexpected router wheel change")
    require(len(set(sites.values())) == 3, "Router sites must be distinct")
    return sites


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    print(prepare(args.builds, args.create))
