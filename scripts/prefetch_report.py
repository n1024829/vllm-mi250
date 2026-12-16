"""Check CPU evidence and bundle only the reviewed components for a future device test."""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from cdna2.io import read, save, sha
from cdna2.linear_timing import shapes
from cdna2.models import ROOT
from scripts.prefetch_bench import plans, text_hash, verify
from scripts.prefetch_variants import generate


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked(folder, source):
    data = read(folder / "summary.json")
    require(
        data.get("complete") is True
        and data["cpu_only"] is True
        and (folder / "components.py").read_bytes() == source
        and sha(folder / "components.py") == data["generated"],
        "Missing, incomplete or stale CPU result in " + folder.name,
    )
    return data


def objects(folder, source):
    data = checked(folder, source)
    rows = data["objects"]
    require(
        data["target"] == "gfx90a" and data["compiler"] == "3.9.0" and len(rows) == 230,
        "Wrong compiler matrix",
    )
    for label, row in rows.items():
        obj = folder / (label + ".hsaco")
        stats = row["stats"]
        require(
            sha(obj) == row["object_sha256"] and text_hash(obj.read_bytes()) == stats["text_sha256"],
            "Changed executable " + label,
        )
        spills = any(
            stats[k]
            for k in ("sgpr_spill_count", "vgpr_spill_count", "private_segment_fixed_size", "scratch")
        )
        require(
            spills == row["spill"]
            and stats["wavefront_size"] == 64
            and (stats["mfma"] or label.startswith("plan_")),
            "Wrong resource screen " + label,
        )
    return {k: {name: v for name, v in r.items() if name != "object_sha256"} for k, r in rows.items()}


def screen(rows):
    def aggregate(group):
        return dict(
            objects=len(group),
            distinct_text=len({r["stats"]["text_sha256"] for r in group}),
            spills=sum(r["spill"] for r in group),
        )

    result = {
        prefix: aggregate([r for k, r in rows.items() if k.startswith(prefix)])
        for prefix in ("nv", "mx", "attn", "dense", "plan")
    }
    result["dense_triples"] = {}
    for t in (1, 8, 16, 512):
        groups = [
            [rows[k[:-1] + str(stage)]["stats"] for stage in (1, 2, 3)]
            for k in rows
            if k.startswith(f"dense_{t}_") and k.endswith("_s1")
        ]
        require(len(groups) == 11, "Missing dense shape")
        result["dense_triples"][t] = dict(
            unchanged=sum(len({r["text_sha256"] for r in g}) == 1 for g in groups),
            same_or_higher_occupancy=[
                sum(
                    g[j]["occupancy"] >= g[0]["occupancy"]
                    for g in groups
                    if g[j]["text_sha256"] != g[0]["text_sha256"]
                )
                for j in (1, 2)
            ],
        )
    return result


def evidence(replay, chunks, traffic, avx):
    require(
        len(replay["layouts"]) == 64
        and len(replay["expert"]) == 28
        and len(replay["dense"]) == 44
        and len(replay["attention"]) == 88
        and sum(len(x["kernels"]) for x in replay["expert"]) == 120,
        "Incomplete CPU interpreter run",
    )
    require(
        {(x["tokens"], x["nv"], x["projection"], x["k"]) for x in chunks["expert"]}
        == {
            (t, nv, p, k)
            for t in (256, 512)
            for nv in (True, False)
            for p, k in (("w13", 2304), ("w2", 1152))
        },
        "Missing full-K chunk",
    )
    if "policy" in avx:
        from scripts.mini_cpu_results import projections
        projections(avx)
    require(
        chunks["routes_sha256"] == traffic["routes_sha256"] == avx["routes_sha256"]
        and avx["cpu_only"]
        and avx["complete"]
        and ("policy" in avx or (len(avx["rows"]) == 16
             and all(x["unequal"] == 0 and x["n"] == 2304 and x["pairs"] >= 4 for x in avx["rows"]))),
        "Inconsistent CPU timings or captured routes",
    )
    for row in chunks["expert"]:
        visit = traffic["chunks"][str(row["tokens"])]["visits"][0 if row["nv"] else 44]
        require(
            visit["tiles"] == 2 * row["paired"] + row["single"]
            and visit["paired_tiles"] == row["paired"] + row["single"],
            "Planner cost disagrees with capture",
        )
    return dict(
        raw_fp32=avx["raw_words"],
        chunk_words=sum(x["words"] for x in chunks["expert"]),
        expert_words=sum(x["words"] * len(x["kernels"]) for x in replay["expert"]),
        dense_elements=sum(x["elements"] for x in replay["dense"]),
        attention=len(replay["attention"]),
    )


def build(site, first, second, replay, chunks, dense, long_kv, traffic, avx, forward, dest):
    source = generate(site).encode()
    rows = objects(first, source)
    require(objects(second, source) == rows, "Rebuild changed compiler output")
    counts = evidence(checked(replay, source), checked(chunks, source), read(traffic), read(avx))
    prefill = checked(dense, source)["dense"]
    require(
        {(r["tokens"], r["streams"], r["full_n"], r["k"], r["fp32"]) for r in prefill}
        == {(t, *shape) for t in (256, 512) for shape in shapes()},
        "Incomplete dense prefill",
    )
    counts["dense_prefill_elements"] = sum(r["elements"] for r in prefill)
    long_rows = checked(long_kv, source)["attention"]
    require(
        {(x["length"], x["window"]) for x in long_rows} == {(262143, 1023), (262144, -1)},
        "Missing long KV replay",
    )
    counts["long_attention"] = len(long_rows)
    model = read(forward)
    if "sweep" in model:
        from scripts.mini_cpu_results import summarise
        summarise(avx, forward)
        counts["hidden_words"] = sum((r["tokens"]+model["steps"])*2304 for r in model["comparisons"])
    else:
        require(
            model["complete"]
            and model["cpu_only"]
            and model["routes_sha256"] == read(traffic)["routes_sha256"]
            and model["library"] == read(avx)["library"]
            and [r["tokens"] for r in model["comparisons"]] == [8, 32, 256]
            and all(
                r["unequal"] == 0 and r["route_ids"] == r["tokens"] * 48 * 8 and r["words"] == r["tokens"] * 2304
                for r in model["comparisons"]
            ),
            "Incomplete CPU forward check",
        )
        counts["hidden_words"] = sum(r["words"] for r in model["comparisons"])
    jobs = plans(rows)
    require(
        jobs and all(not k.startswith("attn_") for j in jobs for k in j["control"] + j["candidate"]),
        "Unreviewed device work",
    )
    archive = dest.with_suffix(".zip")
    require(not archive.exists() and not dest.exists(), "Choose a fresh package path")
    dest.mkdir(parents=True)
    members = {
        "components.py": first / "components.py",
        "summary.json": first / "summary.json",
        "prefetch_bench.py": Path(__file__).with_name("prefetch_bench.py"),
        "NOTICE.txt": ROOT / "licenses/NOTICE.txt",
        "LICENSE-2.0.txt": ROOT / "licenses/LICENSE-2.0.txt",
    }
    for name, path in members.items():
        (dest / name).write_bytes(path.read_bytes())
    result = dict(
        cpu_only=True,
        device_execution=False,
        target="gfx90a",
        matched_builds=2,
        screen=screen(rows),
        checks=counts,
        job_counts=dict(Counter(x["kind"] for x in jobs)),
        files={name: sha(dest / name) for name in members},
        jobs=jobs,
    )
    save(dest / "plan.json", result)
    verify(dest)
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
        for name in [*members, "plan.json"]:
            z.write(dest / name, name)
    with ZipFile(archive) as z:
        require(z.testzip() is None and len(z.namelist()) == 6, "Invalid package")
    print(result["job_counts"], result["checks"], result["screen"])
    print(archive, sha(archive))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in (
        "site",
        "first",
        "second",
        "replay",
        "chunks",
        "dense",
        "long_kv",
        "traffic",
        "avx",
        "forward",
        "dest",
    ):
        cli.add_argument("--" + key, type=Path, required=True)
    build(**vars(cli.parse_args()))
