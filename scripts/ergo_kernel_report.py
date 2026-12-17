"""Cross-check full-layer runs and reproducible gfx90a builds, without Triton."""
import argparse
from math import sqrt
from pathlib import Path

from cdna2 import ergo_shard
from cdna2.io import read, save, sha

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = dict(sparse=1, tail=1, decode=1, mixed=8, repeated=17, coverage=32)


def require(condition, label):
    if not condition:
        raise ValueError(f"Inconsistent Ergo evidence for {label}")


def builds(root, family, count):
    a, b = (root / f"{family}{i}" for i in (1, 2))
    m = read(a / "manifest.json")
    digest = sha(a / "manifest.json")
    require(sha(b / "manifest.json") == digest and len(m["kernels"]) == count and
            m["target"] == "hip:gfx90a:64" and m["device_execution"] is False and
            m["triton"] == "3.9.0", family)
    for mod, expected in m["sources"].items():
        require(sha(ROOT / (mod.replace(".", "/") + ".py")) == expected, mod)
    rejected = []
    for name, row in m["kernels"].items():
        stats = row["stats"]
        if not stats["spill_free"]:
            rejected.append(name)
        for ext in ("hsaco", "amdgcn", "ttir", "ttgir", "llir"):
            file = f"{name}.{ext}"
            require(sha(a / file) == sha(b / file), file)
    return m, dict(objects=count, manifest=digest, spills=rejected)


def aggregate(rows):
    total = sum(c["words"] for c in rows)
    changed = sum(c["different"] for c in rows)
    denom = sum(c["squared_target"] for c in rows)
    error = sum(c["squared_error"] for c in rows)
    require(total > 0 and 0 <= changed <= total and error >= 0 and denom >= 0, "error metrics")
    return dict(words=total, different=changed, fraction=changed/total, max_abs=max(c["max_abs"] for c in rows),
                relative_l2=sqrt(error/denom) if denom else None)


def summarize(root):
    fast, a = builds(root, "build", 120)
    order, b = builds(root, "tune", 61)
    require(not b["spills"] and all("-a1-group-" in k and k.endswith("-128") for k in a["spills"]),
            "unexpected spills")
    wave, exact, interpreter, cpu_order = (read(root / path) for path in
                                         ("model/model.json", "order.json", "replay1.json", "ordered.json"))
    require(all(r["device_execution"] is False and set(r["cases"]) == set(LENGTHS)
                for r in (wave, exact, interpreter, cpu_order)), "case inventory")
    require(wave["audit"] == exact["audit"] and wave["audit"]["file_sha256"] == ergo_shard.SHA256,
            "pinned checkpoint")
    for report in (interpreter, cpu_order):
        require(report["cpu"] == wave["audit"]["report"] and report["model"] == sha(root / "model/model.json")
                and report["triton"] == "3.9.0", "references")
    sources = order["sources"]
    require(exact["source"] == sources["scripts.ergo_cpu_order"]
            and exact["helpers"] == wave["model"] == sources["scripts.ergo_kernel_model"]
            and interpreter["source"] == sha(ROOT / "scripts/ergo_kernel_check.py")
            and fast["compiler"] == sha(ROOT / "scripts/ergo_kernel_build.py")
            and cpu_order["script"] == order["script"] == sha(ROOT / "scripts/ergo_order_check.py")
            and cpu_order["sources"] == sources
            and interpreter["kernel"] == sources["cdna2.ergo_kernel_ops"] == fast["sources"]["cdna2.ergo_kernel_ops"]
            and interpreter["baseline"] == fast["sources"]["cdna2.ergo_fusion"], "source hashes")
    require(interpreter["sweeps"] == dict(folded=122368, integer=128512)
            and interpreter["scales"] == wave["scales"], "decoder checks")
    fresh = read(root / "fresh.json")
    holdout = fresh["cases"]["ordered"]
    require(fresh["file"] == ergo_shard.SHA256 and fresh["device"] == "cpu" and fresh["inputs"] == 7
            and fresh["source"] == sha(ROOT / "scripts/ergo_kernel_holdout.py")
            and fresh["ordered"] == exact["source"] and fresh["wave"] == wave["model"]
            and sum(c["words"] for c in holdout.values()) == 7*245760
            and all(c["bit_different"] == 0 for c in holdout.values()), "holdout")

    words = gathered = sensitive = dense = 0
    for name, n in LENGTHS.items():
        reference = exact["cases"][name]["checks"]
        model = wave["cases"][name]
        ordered = cpu_order["cases"][name]
        replay = interpreter["cases"][name]
        require(len(reference) == 10 and all(not c["bit_different"] for c in reference.values())
                and sum(c["words"] for c in reference.values()) == n*245760, name)
        words += sum(c["words"] for c in reference.values())
        require(sha(root / "model" / (name + ".npz")) == model["sha256"], name)
        require(ordered["merge"] == dict(inverses=9*n, final=8192*n), name)
        for key, stage in model["checks"].items():
            selection = ordered[key]
            require(stage["bit_different"] == selection["changed"] <= selection["gather"], key)
            gathered += selection["gather"]
            sensitive += selection["changed"]
            dense += selection["dense_per_tile"]
        for stage in ("up", "activation", "down"):
            require(replay["vec"][stage] == dict.fromkeys(("base", "folded", "integer"), n*8*8)
                    and replay["group"][stage]["exact"] == dict.fromkeys(("folded", "integer"), n*8*32), stage)
        if n == 1:
            require(replay["merge"]["permuted_gains"]["different"] > 0, "gain control")
    cases = interpreter["cases"]
    by_arm = {key: aggregate([r["merge"][key] for r in cases.values()])
              for key in ("eager", "routed_only", "shared_only", "model")}
    grouped = {key: aggregate([r["group"][key]["vs_eager"] for r in cases.values()])
               for key in ("up", "activation", "down")}
    return dict(device_execution=False, measured_speedup=None, cpu=wave["audit"]["report"],
                builds=dict(wave=a, desktop=b), ordered_model_exact_words=words, gather=gathered,
                changed_checked=sensitive, dense_per_tile=dense, wave_merge=by_arm, grouped=grouped,
                holdout={k: v["mlp"] for k, v in fresh["cases"].items()},
                by_case={name: {key: r["merge"][key]["different"] for key in by_arm} for name, r in cases.items()},
                hashes={k: sha(root / k) for k in ("order.json", "ordered.json", "model/model.json",
                                                  "replay1.json", "fresh.json")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output")
    save(args.output, summarize(args.root))
