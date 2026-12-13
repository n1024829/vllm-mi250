"""Offline-only recalculation from private historical archives, in seconds."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from cdna2.io import digest, read, rows, sha
from cdna2.models import MINI, models
from cdna2.numerics import visits


def demand(n):
    c = models()[MINI]["config"]["text_config"]
    h, kv, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    width = h*(3*d + c["d_rel"] + 1) + 2*kv*d + 3*c["intermediate_size"]*c["num_experts_per_tok"]
    layers = visits(c)
    local = sum(i in c["local_layer_ids"] for i, _ in layers)
    assert (local, len(layers) - local) == (40, 8)
    pairs = 8*n*(n+1)//2 + local*sum(min(i, c["sliding_window_size"]) for i in range(1, n+1))
    work = 2*len(layers)*c["hidden_size"]*width + 4*h*d*pairs/n
    return [round(work*t/1e12, 2) for t in (3000, 5000)]


def serial(dev, old):
    # Short preparation and the completed four-engine export are in different directories.
    archive = dev / "focus/exports/final.zip"
    audit = read(dev / "focus/audit.json")
    assert sha(archive) == archive.with_suffix(".zip.sha256").read_text().split()[0]
    with ZipFile(archive) as z:
        receipts = [json.loads(z.read(n)) for n in z.namelist() if n.endswith("/receipt.json")]
    starts = set()
    for arm in ("m", "p"):
        timed, failures, outputs = [], 0, 0
        for i in range(2):
            key = f"short-{arm}{i}"
            assert audit["jobs"][key]["state"] == "pass"
            r, = [r for r in receipts if r.get("engine") == i and r["build_sha256"] == audit[key]["build_sha256"]]
            assert r["mode"] == "decode-graph" and not r["prefix_cache"] and r["graph_replay_verified"]
            assert r["full_graph_counts"]["1"] >= 635 and r["starts"] not in starts
            starts.add(r["starts"])
            failures += r["failures"]
            path = old / f"E/engine-{i}"
            base = rows(path / "warmups.jsonl") + rows(path / "requests.jsonl")
            for s, b in zip(r["checks"], base, strict=True):
                assert s["block"] == b["block"] and s["prompt_tokens"] == 1024 and s["generated"] == 128
                assert s["prompt_sha256"] == digest(b["prompt_token_ids"])
                outputs += s["generated_sha256"] == digest(b["output_token_ids"])
                if s["block"] >= 0:
                    timed.append(s)
        assert len(timed) == 10
        ttft = median(s["ttft_s"] for s in timed)
        print(arm, "TTFT", ttft, "fresh", 1024/ttft, "decode", median(1/s["tpot_s"] for s in timed),
              "elapsed", median(s["elapsed"] for s in timed), "output matches", outputs, "failures", failures)


def history(runs):
    archive = runs / "wiline-mi210-20261212T2209Z-overnight/downloads/final-1797127893296671809.zip"
    assert sha(archive) == read(archive.with_suffix(".review.json"))["verified"]["sha256"]
    with ZipFile(archive) as z:
        for n in (128, 512, 1024, 3840):
            base = f"results/profile-{n}/shape/"
            cfg = json.loads(z.read(base + "config.json"))
            assert cfg["prefix_cache"] is False and cfg["mode"] == "decode-graph"
            assert cfg["mini_projection"] == "lut-32x128+lut-32x64" and cfg["mini_decode_waves"] == 3
            phase = json.loads(z.read(base + "profile.json"))["phases"]["prefill"]
            samples = [json.loads(s) for s in z.read(base + "latency.jsonl").splitlines()]
            samples = [s for s in samples if s["case"] != "warmup"]
            assert len(samples) == 5 and phase["scheduled_tokens"] == n
            times = []
            for s in samples:
                a, b = s["after"], s["before"]
                assert a["request_prefill_time_count"] - b.get("request_prefill_time_count", 0) == 1
                times.append(a["request_prefill_time_sum"] - b.get("request_prefill_time_sum", 0))
            ttft = median(s["client_ttft"] for s in samples)
            ms = Counter()
            for k in phase["kernels"]:
                ms[k["operation"]] += k["total_ms"]
            print(n, "client/server ms", round(1000*ttft, 3), round(1000*median(times), 3),
                  "fresh tok/s", round(n/ttft), round(n/median(times)), "speedups",
                  [round(t*ttft/n, 3) for t in (3000, 5000)],
                  "counted TFLOP/s", demand(n),
                  "kernel %", {k: round(100*t/sum(ms.values()), 2) for k, t in ms.most_common()})
    dev = runs / "wiline-mi210-20261213T1415Z-dev"
    audit = read(dev / "rerun/audit.json")
    for key in ("time256", "parity256"):
        cold, *warm = audit[key]["timings"]
        warm = [s for s in warm if s["phase"] == "measured"]
        assert len(warm) == 10 and cold["cached_tokens"] == 0 and cold["passed"]
        assert all(s["cached_tokens"] == 262144 and s["passed"] and
                   s["prompt_tokens"] == cold["prompt_tokens"] == 262656 for s in warm)
        print(key, cold["ttft_s"], median(s["ttft_s"] for s in warm))
    old = runs / "wiline-mi210-20261212-optimise/complete"
    serial(dev, old)
    req = [r for i in range(2) for r in rows(old / f"E/engine-{i}/requests.jsonl")]
    assert len(req) == 10 and all(r["input_tokens"] == 1024 and r["output_tokens"] == 128 for r in req)
    print("E 1024/128", median(r["ttft_s"] for r in req), median(1/r["tpot_s"] for r in req))
    for name in ("matrix2", "schedule", "scheduleE"):
        for fmt in ("nvfp4", "mxfp8"):
            cases = [r for r in rows(old / name / "components.jsonl") if r["tokens"] == 512 and r["format"] == fmt]
            assert sorted(r["projection"] for r in cases) == ["w13", "w2"]
            common = set.intersection(*(set(r["samples_ms"]) for r in cases))
            totals = {k: sum(median(r["samples_ms"][k]) for r in cases) for k in common}
            print(name, fmt, "summed ms", {k: round(t, 4) for k, t in totals.items()
                  if k in ("grouped", "selected", "kpack-2", min(totals, key=totals.get))},
                  "kpack=2 errors", sum(r["rejected"].get("kpack-2", {}).get("elements", 0) for r in cases))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    history(cli.parse_args().runs)
