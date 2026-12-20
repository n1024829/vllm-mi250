"""Read-only review of paired A/E evidence. Never writes serving defaults or verdicts."""

import argparse
import math
from pathlib import Path

from vllm_cdna2 import oracle, recall
from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.cli import bench
from vllm_cdna2.io import read, rows, sha
from vllm_cdna2.runtime import linear_plan, runtime, verified_site


def short(result):
    checks = result["checks"]
    ids = result["generated"]["token_ids"]
    prompt = list(range(2, 130))
    stream = result["stream"]
    return (
        result.get("diagnostic") is False
        and result.get("unsplit") is False
        and len(ids) == len(checks) == len(result["generated"]["logprobs"]) == 16
        and stream["status"] == "pass"
        and stream["output_token_ids"] == ids
        and result["stream_match"] is True
        and stream["done"] is True
        and stream["finish_reason"] == "length"
        and result["max_difference"] == max(r["difference"] for r in checks)
        and stream["prompt_token_ids"] == result["generated"]["prompt_token_ids"] == prompt
        and all(
            r["position"] == i
            and r["teacher_top"] == r["token"] == ids[i - 1]
            and r["passed"] is True
            and max(r["teacher_logprob"], r["decode_logprob"]) <= 0
            and r["decode_logprob"] == result["generated"]["logprobs"][i - 1]
            and abs(r["teacher_logprob"] - r["decode_logprob"]) == r["difference"] < 0.02
            for i, r in enumerate(checks, 1)
        )
    )


def scores(reference, checks):
    if len(checks) != 2 * len(reference["cases"]):
        return False
    for case in reference["cases"]:
        teacher, greedy = [r for r in checks if r["case"] == case["id"]]
        if (
            any(
                r.get("diagnostic") or r["verdict"] != "pass" or r["token_ids"] != case["token_ids"]
                for r in (teacher, greedy)
            )
            or teacher["stage"] != "independent_teacher_forcing"
            or greedy["stage"] != "independent_greedy"
            or teacher["source_sha256"] != reference["source_sha256"]
            or teacher["expected"] != case["target_logprobs"]
            or teacher["expected_top"] != case["top"]
            or greedy["expected"] != case["greedy_token_ids"]
            or greedy["observed"] != greedy["expected"]
            or greedy["position"] is not None
        ):
            return False
        deltas = []
        for expected, actual, ref, top in zip(
            teacher["expected"], teacher["observed"], case["top"], teacher["top"], strict=True
        ):
            if (
                not math.isfinite(actual)
                or actual > 0
                or abs(expected - actual) > 0.10
                or (ref[0][0] != top[0][0] and ref[0][1] - ref[1][1] > 0.10)
            ):
                return False
            deltas.append(expected - actual)
        if (
            math.fsum(deltas) / len(deltas) > 0.01
            or teacher["target_tokens"] != len(deltas)
            or teacher["max_difference"] != max(map(abs, deltas))
            or teacher["mean_nll_delta"] != math.fsum(deltas) / len(deltas)
            or teacher["nll"] != -math.fsum(teacher["observed"]) / len(deltas)
            or any(r["reference_id"] != reference["implementation"] for r in (teacher, greedy))
        ):
            return False
    return True


def performance(comparison, peaks):
    return (
        len(peaks) == 2
        and all(math.isfinite(comparison[k]) for k in ("ci_low", "ratio", "ttft_ratio"))
        and comparison["pairs"] >= 10
        and comparison["ci_low"] > 1
        and comparison["ratio"] >= 1.05
        and 0 < comparison["ttft_ratio"] <= 1.05
        and comparison["replay_verified"] is True
        and comparison["identical_outputs"] == 10
        and comparison["identical_warmups"] == 6
        and comparison["token_mismatches"] == 0
        and 0 < peaks[1] <= peaks[0] * 1.05
        and all(not x["application_failures"] for x in comparison["runs"].values())
    )


def review(bundle, *, fusion_pair=None):
    missing = []

    def require(label, check):
        try:
            if not check():
                missing.append(label)
        except (KeyError, TypeError, IndexError, ValueError, OSError, StopIteration, AttributeError):
            missing.append(label)

    def reference():
        if sha(bundle["reference_scores"]) != bundle["reference_sha256"]:
            raise ValueError("Changed reference")
        return oracle.reviewed(read(bundle["reference_scores"]))

    require("Q3 reviewed reference and hash", reference)
    peaks = []
    for arm in ("control", "candidate"):
        data = bundle.get(arm, {})
        path = Path(data.get("run") or ".")

        def config():
            return read(path / "config.json")

        def identity():
            cfg = config()
            site = Path(data["site"])
            if verified_site(site) != cfg["build_sha256"]:
                return False
            tuned = cfg.get("mini_expert_warps") == 2
            manifest = dict(
                mini_expert_warps=2 if tuned else 4,
                mini_projection="lut-32x128+lut-32x64" if tuned else "grouped",
                mini_linear=linear_plan() if tuned else None,
                mini_decode_waves=3 if tuned else None,
            )
            return (
                all(
                    read(path / f"engine-{i}/dispatch.json")["device_name"] == bundle["device"]
                    for i in range(2)
                )
                and cfg["model"] == MINI
                and cfg["revision"] == models()[MINI]["revision"]
                and cfg["image"] == runtime()["stock_image"]
                and cfg["full_matrix"]
                and cfg["tp"] == 1
                and not cfg["prefix_cache"]
                and cfg.get("method", "none") == "none"
                and cfg["mode"] == "decode-graph"
                and all(
                    cfg.get(k) == manifest.get(k)
                    for k in ("mini_linear", "mini_projection", "mini_decode_waves", "mini_expert_warps")
                )
            )

        require(arm + " pinned profile", identity)

        def evidence():
            if sha(data["review"]) != data["review_sha256"]:
                raise ValueError("Changed review")
            result = read(data["review"])
            if result["build_sha256"] != config()["build_sha256"] or result["device"] != bundle["device"]:
                raise ValueError("Mismatched evidence")
            return result

        for gate in ("Q0", "Q1", "Q2", "scheduling", "held_out"):

            def checked():
                record = evidence()[gate]
                return (
                    record["reviewer"].strip()
                    and record["device_verified"] is True
                    and record["checks"] > 0
                    and record["failures"] == 0
                    and sha(record["artifact"]) == record["sha256"]
                )

            require(arm + " " + gate, checked)

        def accuracy():
            return [r for i in range(2) for r in rows(path / f"engine-{i}/accuracy.jsonl")]

        def isolation():
            from vllm_cdna2.isolation import GEOMETRIES, PAIRS, compare_continuations

            for i in range(2):
                subset = rows(path / f"engine-{i}/accuracy.jsonl")
                if any(r["engine"] != i or r["verdict"] != "pass" or r.get("diagnostic") for r in subset):
                    return False
                for stage, pairs in (("isolation", PAIRS), ("geometry", (("A", "AA", 0), ("B", "BB", 0)))):
                    matrix = [r for r in subset if r["stage"] == stage]
                    expected = {
                        (shape, rep, f"{a}-{b}-slot{s}")
                        for shape in GEOMETRIES
                        for rep in range(3)
                        for a, b, s in pairs
                    }
                    coverage = {
                        (tuple(r["geometry"]), r["repetition"], r["case"])
                        for r in matrix
                        if 0 <= r["max_difference"] < 0.10 and r["position"] is None
                    }
                    if coverage != expected or len(matrix) != len(expected):
                        return False
                greedy = [r for r in subset if r["stage"] == "greedy_isolation"]
                cases = ["A-vs-AB", "A-vs-BA"]
                if i:
                    cases.insert(0, "A-first-vs-after-B")
                if [r["case"] for r in greedy] != cases:
                    return False
                for row in greedy:
                    if len(row["expected"]["token_ids"]) != 16 or compare_continuations(
                        row["case"], row["expected"], row["observed"]
                    ) != {k: v for k, v in row.items() if k != "engine"}:
                        return False
            return True

        require(arm + " Q4 two-start isolation", isolation)
        require(
            arm + " Q5 original and confirmation",
            lambda: recall.check_suite([r for r in accuracy() if r["stage"] == "application"]),
        )
        require(
            arm + " Q3 scores and greedy",
            lambda: evidence()["scores_sha256"] == bundle["reference_sha256"]
            and scores(reference(), evidence()["checks"]),
        )
        for mode in ("eager", "decode-graph"):
            require(
                arm + " short " + mode,
                lambda: short(evidence()["short"][mode])
                and evidence()["short"][mode]["mode"] == mode
                and evidence()["short"][mode]["device"] == bundle["device"]
                and evidence()["short"][mode]["build_sha256"] == config()["build_sha256"],
            )

        def peak():
            value = evidence()["peak_hbm_bytes"]
            if type(value) is not int or value <= 0:
                return False
            peaks.append(value)
            return True

        require(arm + " peak memory", peak)
    require(
        "matched settings, starts, replay, parity, gain, CI, TTFT and memory",
        lambda: performance(
            bench.compare(
                Path(bundle["control"]["run"]),
                Path(bundle["candidate"]["run"]),
                measured_profile=fusion_pair is None,
                fusion_pair=fusion_pair,
            ),
            peaks,
        ),
    )
    return dict(missing=missing, recommendation="retain defaults" if missing else "eligible for owner review")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    result = review(read(cli.parse_args().bundle))
    print(result)
    raise SystemExit(bool(result["missing"]))
