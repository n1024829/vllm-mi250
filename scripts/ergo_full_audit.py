"""Independent CPU checks on a full Ergo layer report and its archived eager tensors."""
import argparse
from pathlib import Path

import numpy as np

from cdna2 import ergo_shard as shard, ergo_slice
from cdna2.io import read, save, sha

LENGTHS = dict(sparse=1, tail=1, decode=1, mixed=8, repeated=17, coverage=32)


def fp(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def routing(x, gate, bias):
    logits = fp(x).astype(np.float64) @ gate
    scores = 1 / (1 + np.exp(-logits))
    ids = np.argsort(-(scores + bias), axis=1, kind="stable")[:, :8]
    return logits, np.sort(ids, axis=1)


def audit(directory, run):
    report = read(run / "report.json")
    if (report["device"] != "cpu" or report["exact"] is not True or report["file_sha256"] != shard.SHA256
            or report["revision"] != shard.REVISION or set(report["cases"]) != set(LENGTHS)):
        raise ValueError("Expected all six exact CPU comparisons from the pinned layer")
    path = directory / shard.FILE
    entries = {t["tensor"]: t for t in shard.verify(path)}

    def load(key, dtype):
        meta = entries[ergo_slice.PREFIX + key]
        return np.memmap(path, mode="r", offset=meta["offset"], shape=tuple(meta["shape"]), dtype=dtype)

    gate = fp(load("gate_kernel", np.uint16)).astype(np.float64)
    bias = load("router_bias", np.float32)
    summary = {}
    visits = np.zeros(256, dtype=np.int64)
    for name, length in LENGTHS.items():
        case = report["cases"][name]
        archive = run / (name + ".npz")
        if (sha(archive) != case["reference_sha256"] or case["inputs"] != length
                or case != read(run / (name + ".json")) or len(case["checks"]) != 13):
            raise ValueError(f"Stale case {name}")
        with np.load(archive, allow_pickle=False) as data:
            if set(data.files) != set(case["checks"]) | {"input"}:
                raise ValueError(f"Stage inventory mismatch in {name}")
            for key, check in case["checks"].items():
                if check["different"] or check["max_abs"] or check["count"] != data[key].size:
                    raise ValueError(f"Unexpected differences or counts in {name}.{key}")
            logits, ids = routing(data["input"], gate, bias)
            np.testing.assert_array_equal(ids, np.sort(data["ids"], axis=1))
            counts = np.bincount(ids.ravel(), minlength=len(bias))
            np.testing.assert_array_equal(counts, case["counts"])
            visits += counts
            if name == "coverage":
                np.testing.assert_array_equal(counts, np.ones(256, dtype=int))
            if name == "repeated":
                with np.load(run / "decode.npz", allow_pickle=False) as single:
                    for key in data.files:
                        if key != "router":
                            np.testing.assert_array_equal(data[key], np.tile(single[key], (length, 1)))
                    single_delta = np.abs(data["router"][0] - single["router"][0])
            summary[name] = dict(rows=length, slots=int(ids.size), active=int(np.count_nonzero(counts)),
                                 fp64_logit_max_abs=float(np.max(np.abs(logits - data["router"]))),
                                 final_values=int(data["mlp"].size),
                                 values=sum(c["count"] for c in case["checks"].values()))
    np.testing.assert_array_equal(visits, report["visits"])
    return dict(cases=summary, visits=visits.tolist(), report=sha(run / "report.json"),
                device="cpu", file_sha256=shard.SHA256, fp64_top8_agreement=True,
                repeated_vs_single=dict(non_router_arrays_identical=True,
                                        router_different=int(np.count_nonzero(single_delta)),
                                        router_max_abs=float(single_delta.max())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output")
    result = audit(args.directory, args.run)
    save(args.output, result)
    print(result["cases"], result["repeated_vs_single"])
