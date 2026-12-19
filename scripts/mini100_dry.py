"""Offline exercise of the exact staged dispatch and the two-order comparison."""
import argparse
from copy import deepcopy
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

from cdna2.io import digest, read, save
from cdna2.mini_kv_dspark import WIDTHS
from scripts import mini100_study as study, mini_load as load, mini_load_dry, mini_load_device
from scripts.dspark_pair import require
from scripts.mini100_sites import ARMS, MOE, OPS
from scripts.mini_study import INPUTS
from scripts.mini_study_driver import replay_counts


def dispatch(site):
    """Run actual forward slice and projection wrappers with launch spies."""
    src = (site/MOE).read_text(encoding="utf8").split("class Cdna2MoE(")[1]
    section = src[src.index("        def project("):src.index("        out = (")]
    code = compile(dedent(section), MOE, "exec")
    op = (site/OPS).read_text(encoding="utf8")
    body = op[op.index("def project("):op.index("from cdna2 import verifier_dispatch")]
    count = 0
    for n, mode in [(width, "fast") for width in WIDTHS] + [
            (8, "prefill"), (8, "mx"), (8, "cap"), (8, "gamma"), (8, "table"), (8, "ep")]:
        torch = MagicMock()
        def tensor(shape, dtype):
            t = MagicMock(shape=shape, device="device", dtype=dtype)
            t.is_contiguous.return_value = True
            return t
        g = tensor((n, 8), torch.float32)
        g.is_contiguous.return_value = mode != "gamma"
        x = tensor((n,2304), torch.bfloat16)
        def zeros(shape, dtype):
            return tensor(shape, dtype)
        x.new_zeros.side_effect = zeros
        exp = NS(num_experts=128, ep_size=2 if mode == "ep" else 1, intermediate_size=1152,
                 gate_cap=3 if mode == "cap" else 4, up_cap=25)
        for name, k in (("w13",2304), ("w2",1152)):
            setattr(exp, name+"_weight", tensor((128,2304,k//2), torch.uint8))
            setattr(exp, name+"_weight_scale", MagicMock())
            if mode != "mx":
                setattr(exp, name+"_weight_amax", MagicMock())
        ids = MagicMock()
        ids.numel.return_value = 8*n
        routing = (None, MagicMock(), None)
        routing[1].numel.return_value = 128
        launch = MagicMock()
        ns = dict(torch=torch, triton=MagicMock(), _quantize_rows=MagicMock(), _packed_mm=MagicMock(),
                  _activated_w13=launch, _grouped_mm=MagicMock())
        exec(compile(body, OPS, "exec"), ns)
        seen = set()
        def project(a, w, *args, **kw):
            if w is exp.w13_weight:
                return ns["project"](a, w, *args, **kw)
            if mode == "fast":
                require(a.shape == (n*8,1152) and kw["activation"] is None, "Wrong W2 input")
            return MagicMock()
        table = None if mode == "table" else tensor((2,65536), torch.float32)
        exec(code, dict(self=NS(_verifier_table=table), x=x, exp=exp, gate=NS(topk=8), ids=ids,
                        gamma=g, torch=torch, routing=routing,
                        cdna2=NS(project=project, verifier_launches=NS(seen=seen)),
                        choice="control" if mode in ("prefill","mx") else "packed_both"))
        if mode == "fast":
            launch.__getitem__.return_value.assert_called_once()
            args = launch.__getitem__.return_value.call_args.args
            require(args[0] is g and args[1] is table and seen == {f"activated/{n}"}, "Wrong W13 inputs")
        else:
            launch.__getitem__.assert_not_called()
            require(not seen, "Unexpected epilogue dispatch")
        count += 1
    return count


def rehearse(plan, inputs, out):
    require(digest(inputs) == INPUTS, "Unexpected workload")
    out.mkdir(parents=True)
    checks = sum(dispatch(Path(plan["servers"][arm]["site"])) for arm in ("epilogue","combined"))
    work = {}
    for spec in load.matrix("bf16", 0, profile=True):
        n = spec["clients"]
        items = load.workloads(inputs, "profile", n, length=spec["length"])
        args = mini_load_dry.fixture(out/f"profile-{n}", items, spec, 7)
        row = mini_load_device.reduce_phase(*args)
        work[str(n)] = study.profile_work(row, study.profile_schedule(*args[:2], row))
    # Synthetic inputs exercise the decision logic only. No device receipts are written.
    profiles = [dict(job, site=plan["servers"][job["arm"]]["site_sha256"], manifest="dry",
                     status="complete", synthetic=False, sampled=False, grouped=False, work=work,
                     marks=study.marks(job["arm"]), peak_hbm_bytes=1, target_graphs={"8": 1, "32": 1},
                     profiles={n: dict(graph_launches=1, busy_us=10-i) for n in work})
                for i, job in enumerate(plan["schedule"]["profiles"])]
    decision = study.select_finalists(plan, "dry", profiles)
    starts = len(profiles) + sum(map(len, decision["timings"]))
    require(decision["finalists"] == ["pick", "combined"] and starts == 13, "Unexpected shortlist")
    phases = {}
    for i, spec in enumerate(load.matrix("bf16", 0)):
        items = load.workloads(inputs, spec["kind"], spec["clients"], length=spec["length"])
        args = mini_load_dry.fixture(out/f"case-{i}", items, spec, 7)
        row = mini_load_device.reduce_phase(*args)
        if spec["clients"] == 1:
            study.round_metrics(row["metrics"], args[3])
        counts = row["metrics"]["graphs"]
        replay_counts("\n".join(f"| {w} | {w} | 0 | FULL | {n} |" for w, n in counts.items()), [row["proof"]])
        phases[digest(spec)] = row
    pairs = rejected = 0
    for order in (0, 1):
        rows = [phases[digest(s)] for s in load.matrix("bf16", order)]
        def trial(arm):
            launch = dict(synthetic=True, order=order, manifest="dry", arm=arm, marks=study.marks(arm),
                          sampled=False, grouped=False, profile=False,
                          measurements=[dict(spec=r["spec"], metrics=r["metrics"]) for r in rows])
            return deepcopy((launch, [r["proof"]["requests"] for r in rows]))
        control = trial("bf16")
        for arm in ARMS[1:]:
            candidate = trial(arm)
            candidate[1][0][0]["elapsed"] += 1
            result = study.paired(control, candidate)
            require(study.serial_application(*candidate)["requests"] == 24, "Missing serial applications")
            require(len(result) == 6 and result["application/1"]["pooled_ms_per_step"] == 1., "Invalid replay")
            pairs += 1
            for field in ("output", "steps", "marks", "order", "profile"):
                bad = deepcopy(candidate)
                if field == "output":
                    bad[1][0][0]["output"] = "bad"
                elif field == "steps":
                    bad[0]["measurements"][0]["metrics"]["steps"] += 1
                else:
                    bad[0][field] = "changed"
                try:
                    study.paired(control, bad)
                except ValueError:
                    rejected += 1
                else:
                    raise ValueError("Bad comparison accepted")
    data = dict(synthetic=True, dispatch=checks, pairs=pairs, rejected=rejected, phases=len(phases),
                profile_loads=len(work), scheduled_starts=starts)
    save(out/"summary.json", data)
    print(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest")
    cli.add_argument("inputs", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    rehearse(study.verify(args.manifest), read(args.inputs), args.out)
