"""CPU rehearsal of the extracted package. Never creates a device receipt."""
import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from textwrap import dedent

from cdna2.io import digest, read, save
from scripts import mini_load as load, mini_load_dry, mini_load_device, mini_wave64_bench as micro
from scripts.dspark_pair import require
from scripts.mini_study import INPUTS
from scripts.mini_study_driver import replay_counts
from scripts.mini_wave64_package import verify
from scripts.mini_wave64_report import compare
from scripts.mini_wave64_sites import ARMS, MOE, WIDTHS, marks


def dispatch(cfg):
    """Exercise the actual staged routing branch with CPU stand-ins for tensor operations."""
    arm = cfg["router"]
    source = (Path(cfg["site"])/MOE).read_text(encoding="utf8")
    body = source.split("class Cdna2MoE(")[1].split("        logits = linear_k_groups(x, gate.weight)\n")[1]
    end = "        gamma = selected.softmax(-1) * gate.route_scale"
    require(body.count(end) == 1, "Review changed routing weights")
    code = compile(dedent(body.split(end)[0] + end), MOE, "exec")
    cases = [(n, n) for n in WIDTHS] + [(8, 0), (16, 8), (1, 1), (512, 0)]
    for n, active in cases:
        seen, mock, logits = set(), MagicMock(), MagicMock()
        ids, raw, capture = object(), object(), MagicMock()
        fake = NS(verifier_launches=NS(widths=WIDTHS, seen=seen),
                  dispatch=NS(_active=NS(get=lambda: active)), wave64_select=MagicMock(return_value=(ids, raw)))
        exec(code, dict(x=NS(shape=(n, 2304)), gate=NS(topk=8, bias=1, route_scale=8),
                        logits=logits, self=NS(routing_captures=[NS(capture_fn=capture)]), pass_idx=0,
                        cdna2=fake, torch=mock))
        if arm != "bf16" and active == n and n in WIDTHS:
            require(seen == {f"wave64/{arm}/{n}"} and fake.wave64_select.call_args.args[-1] == (arm == "packed"),
                    "Wrong router captured")
            mock.argsort.assert_not_called()
            capture.assert_called_once_with(ids)
            mock.nn.functional.logsigmoid.assert_called_once_with(raw)
        else:
            fake.wave64_select.assert_not_called()
            mock.argsort.assert_called_once()
            logits.gather.assert_called_once()
            require(mock.argsort.call_args.kwargs["stable"] and not seen, "Wrong fallback")
    return len(cases)


def expect_failure(fn):
    try:
        fn()
    except ValueError:
        return
    raise ValueError("Accepted invalid evidence")


def rehearse(plan, inputs, out):
    require(digest(inputs) == INPUTS, "Unexpected private inputs")
    out.mkdir(parents=True)
    dispatch_cases = sum(dispatch(cfg) for cfg in plan["servers"].values())
    samples = [dict(order=list(order), us=dict(bf16=6., argmax=3., packed=2.)) for order in micro.ORDERS]
    stats = micro.summarize(samples)
    require(stats["argmax"]["median_paired_speedup"] == 2 and stats["packed"]["median_paired_speedup"] == 3,
            "Wrong timing ratio")
    expect_failure(lambda: micro.summarize(samples[:-1]))
    broken = deepcopy(samples)
    broken[0]["us"]["packed"] = float("nan")
    expect_failure(lambda: micro.summarize(broken))
    phases = {}
    for i, spec in enumerate(load.matrix("bf16", 0)):
        items = load.workloads(inputs, spec["kind"], spec["clients"], length=spec["length"])
        args = mini_load_dry.fixture(out/f"case-{i}", items, spec, 7)
        row = mini_load_device.reduce_phase(*args)
        counts = row["metrics"]["graphs"]
        replay_counts("\n".join(f"| {w} | {w} | 0 | FULL | {n} |" for w, n in counts.items()), [row["proof"]])
        phases[digest(spec)] = row
    for order in (0, 1):
        launches = {}
        for arm in ARMS:
            rows = [phases[digest(s)] for s in load.matrix("bf16", order)]
            summary = dict(synthetic=True, order=order, manifest="dry", micro="fixture", arm=arm,
                           marks=marks(arm), sampled=False, grouped=False, peak_hbm_bytes=1,
                           measurements=[dict(spec=r["spec"], metrics=r["metrics"]) for r in rows])
            launches[arm] = deepcopy((summary, [r["proof"]["requests"] for r in rows]))
        result = compare(launches)
        require(len(result["results"]) == 6 and result["output_parity"], "Incomplete comparison")
        for field, bad in (("marks", []), ("order", 1-order), ("micro", "other"), ("sampled", True)):
            changed = deepcopy(launches)
            changed["argmax"][0][field] = bad
            expect_failure(lambda: compare(changed))
        changed = deepcopy(launches)
        changed["packed"][1][0][0]["output"] = "changed"
        expect_failure(lambda: compare(changed))
    summary = dict(synthetic=True, device_execution=False, dispatch_cases=dispatch_cases,
                   phases=len(phases), orders=2, rejected_faults=12,
                   requests=sum(len(p["proof"]["requests"]) for p in phases.values()))
    save(out/"rehearsal.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(rehearse(verify(args.manifest), read(args.inputs), args.out))
