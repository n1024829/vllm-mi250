"""Prepare a private CPU comparison or replay it on one explicitly selected device.

Six teacher-forced rows only. No engine, downloads, score decisions or MTP.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5.mistral5_probe import fingerprint
from vllm_cdna2.models.mistral5_nano import gdp_probe
from vllm_cdna2.models.mistral5_nano.guest_cpu import verify_files
from vllm_cdna2.models.mistral5_nano.layer0_probe import (
    PREFIX,
    capture,
    changes,
    compare_rows,
    fixed_stages,
    fixed_updates,
    read_stages,
    trace_matches,
)
from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require
from vllm_cdna2.models.mistral5_nano.nano_transfer import PLAN_SHA256, check_plan

CONTROL = "a8690fc8e571b73c90b2d8b31edf39d388ff8b1d684401e35cb1137c8887ffba"
PROMPT = CASES["json"][1]
PROJECTIONS = ("ordered", "precise")
HERE = Path(__file__).resolve().parent


def sources():
    files = [
        HERE / name
        for name in (
            "layer0_study.py",
            "layer0_probe.py",
            "gdp_probe.py",
            "ordered_mv.py",
            "parity.py",
            "model.py",
            "weights.py",
        )
    ]
    files.extend(
        HERE.parent / "mistral5" / f"mistral5_{name}.py" for name in ("cpu", "ops", "launch", "fast")
    )
    return {p.relative_to(HERE.parent).as_posix(): sha(p) for p in files}


def inputs(root, plan, ids, extra=()):
    path = root / "consolidated.safetensors.index.json"
    require(sha(path) == plan["files"][path.name]["sha256"], "Changed index")
    index = read(path)["weight_map"]
    keys = sorted(k for k in index if k.startswith(PREFIX))
    require(len(keys) == 17, "Unexpected layer-zero inventory")
    embedding = "tok_embeddings.weight"
    with ExitStack() as stack:
        files = {}
        for name in {index[k] for k in [*keys, embedding]}:
            p = root / name
            require(p.stat().st_size == plan["files"][name]["size"], "Wrong shard size")
            files[name] = stack.enter_context(safe_open(str(p), framework="pt", device="cpu"))
        raw = {k: files[index[k]].get_tensor(k) for k in keys}
        table = files[index[embedding]].get_slice(embedding)
        rows = torch.cat([table[i : i + 1] for i in [*ids, *extra]])
    return (
        raw,
        rows,
        dict(weights={k: fingerprint(v) for k, v in raw.items()}, embeddings=fingerprint(rows[: len(ids)])),
    )


def archive(path, projection, control):
    summary = read(path / "summary.json")
    file = path / "trace-json.json"
    require(
        summary["plan"] == PLAN_SHA256
        and summary["reference_cases"] == control["reference_cases"]
        and summary["prompts"] == digest(CASES)
        and summary["device_execution"]
        and summary["depth"] == 0
        and summary["trace"]
        and summary["serial_projections"]
        and summary["precise_bf16"] == (projection == "precise")
        and not summary["precise_gdp"]
        and summary.get("nano_math") == ("ordered" if projection == "ordered" else None)
        and summary["traces"]["json"] == sha(file),
        "Mismatched device trace",
    )
    observed = summary["passes"][0]["results"]["json"]["tokens"]
    require(observed[:2] == control["tokens"]["json"][:2], "Different input history")
    rows = read(file)[: 3 * 44]
    require(
        len(rows) == 132
        and [r["layer"] for r in rows] == [i for i, _, _ in layers()] * 3
        and [len(r["residual"]) for r in rows[::44]] == [len(PROMPT), 1, 1],
        "Incomplete trace",
    )
    return dict(trace=rows[::44], source=sha(file), summary=sha(path / "summary.json"))


def sensitivity(raw, embeddings, histories):
    """Same arithmetic everywhere, including non-JSON rows. No channel edits."""
    start = 0
    results = {}
    for name, ids in histories.items():
        streams = embeddings[start : start + len(ids), None, :].expand(-1, 3, -1)
        start += len(ids)
        modes = {
            m: read_stages(
                streams,
                raw[PREFIX + "attention_connection.reader.read_logit"],
                raw[PREFIX + "attention_norm.weight"],
                1.0e-5,
                m,
            )
            for m in ("native", "split", "direct")
        }
        case = {}
        for mode in ("split", "direct"):
            a, b = modes["native"], modes[mode]
            case[mode] = dict(
                factors=int((a["factor"] != b["factor"]).sum()),
                changed=[
                    dict(
                        position=i + 1,
                        token=ids[i],
                        channel=j,
                        native=float(a["x"][i, j]),
                        candidate=float(b["x"][i, j]),
                    )
                    for i, j in (a["x"] != b["x"]).nonzero().tolist()
                ],
            )
        results[name] = case
    return results


def prepare(args, plan):
    require(
        not torch.cuda.is_available() and sha(args.control / "summary.json") == CONTROL,
        "Expected pinned CPU control and hidden device",
    )
    c = read(args.control / "summary.json")
    file = args.control / "layer-00.json"
    require(
        c["torch"] == torch.__version__
        and c["plan"] == PLAN_SHA256
        and sha(file) == c["traces"]["0"]
        and (args.ntfs is None or sha(args.ntfs) == c["ntfs"]),
        "Changed control or runtime",
    )
    verify_files(args, plan)
    histories = {k: prompt + c["tokens"][k][:-1] for k, (_, prompt) in CASES.items()}
    ids = histories["json"][: len(PROMPT) + 2]
    raw, combined, hashes = inputs(args.model, plan, ids, sum(histories.values(), []))
    embeddings, all_rows = combined[: len(ids)], combined[len(ids) :]
    report = dict(
        diagnostic_only=True,
        device_execution=False,
        torch=torch.__version__,
        sources=sources(),
        plan=PLAN_SHA256,
        control=CONTROL,
        tokens=ids,
        inputs=hashes,
        projections={},
        input_rms=sensitivity(raw, all_rows, histories),
        fixture=gdp_probe.check(),
    )
    tensors = {}
    for projection in PROJECTIONS:
        archived = archive(getattr(args, projection), projection, c)
        rows, trace = capture(raw, embeddings, len(PROMPT), projection)
        if projection == "ordered":
            require(trace == read(file)["json"]["trace"][:3], "Failed to reproduce pinned CPU layer")
        for i, row in enumerate(rows):
            updates = fixed_updates(row, "cpu")
            require(
                torch.equal(row["memory"], updates["memory3"])
                and torch.equal(row["readout"], updates["readout"]),
                "Inconsistent step replay",
            )
            tensors.update({f"{projection}.{i}.{k}": v for k, v in {**row, **updates}.items()})
        record = dict(archive=archived, native=trace_matches(trace, archived["trace"]))
        for mode in ("direct", "split"):
            variant, other = capture(raw, embeddings, len(PROMPT), projection, mode)
            record[mode] = dict(
                matches=trace_matches(other, archived["trace"]), changes=compare_rows(rows, variant)
            )
            record[mode]["boundaries"] = [
                dict(
                    position=i + 1,
                    token=ids[i],
                    channel=j,
                    mean=float(a["mean"].item()),
                    denominator=float(a["denominator"].item()),
                    mixed=float(a["mixed"][j]),
                    weight=float(raw[PREFIX + "attention_norm.weight"][j]),
                    factors=[float(r["factor"].item()) for r in (a, b)],
                    before_cast=[float(r["before_cast"][j]) for r in (a, b)],
                    after_cast=[float(r["x"][j]) for r in (a, b)],
                )
                for i, (a, b) in enumerate(zip(rows, variant, strict=True))
                for j in (a["x"] != b["x"]).nonzero().flatten().tolist()
            ]
        report["projections"][projection] = record
    args.out.mkdir(parents=True)
    data = args.out / "control.safetensors"
    save_file(tensors, str(data))
    report["tensors"] = sha(data)
    save(args.out / "summary.json", report)
    print("Control SHA256", sha(args.out / "summary.json"))


def compare(args, plan):
    device = args.command == "device"
    path = args.control / "summary.json"
    data = args.control / "control.safetensors"
    require(sha(path) == args.sha256, "Wrong control digest")
    c = read(path)
    ids = c["tokens"]
    require(
        c["control"] == CONTROL
        and c["plan"] == PLAN_SHA256
        and c["sources"] == sources()
        and c["torch"] == torch.__version__
        and sha(data) == c["tensors"]
        and ids[:-2] == PROMPT
        and not c["device_execution"],
        "Incompatible probe inputs",
    )
    raw, embeddings, hashes = inputs(args.model, plan, ids)
    require(c["inputs"] == hashes, "Layer or embeddings changed")
    check = gdp_probe.check(device)
    report = dict(
        diagnostic_only=True,
        device_execution=device,
        control=args.sha256,
        fixture=check,
        tokens=ids,
        projections={},
        sources=c["sources"],
        inputs=hashes,
    )
    args.out.mkdir(parents=True)
    save(args.out / "fixture.json", check)
    require(
        not any(x["unequal"] for k, x in check.get("exact_fixture", {}).items() if k.startswith("memory")),
        "Exact state fixture failed",
    )
    tensors = load_file(str(data))
    target = "cuda" if device else "cpu"
    if device:
        raw = {k: v.to(target) for k, v in raw.items()}
        embeddings = embeddings.to(target)
    for projection in PROJECTIONS:
        baseline = c["projections"][projection]
        rows, isolated = [], []
        for i in range(len(ids)):
            prefix = f"{projection}.{i}."
            row = {k.removeprefix(prefix): t for k, t in tensors.items() if k.startswith(prefix)}
            result = fixed_updates(row, target)
            reference = {k: row[k] for k in result}
            isolated.append(changes(reference, result))
            rows.append({k: v for k, v in row.items() if k not in result or k == "readout"})
        record = dict(fixed_recurrence=isolated, fixed_stages=[fixed_stages(r, raw) for r in rows])
        if not device:
            require(not any(record["fixed_stages"]), "Fixed-input CPU stage drift")
        for mode in ("native", "split", "direct", "fixed_x"):
            fixed = mode == "fixed_x"
            actual, trace = capture(
                raw, embeddings, len(PROMPT), projection, "native" if fixed else mode, rows if fixed else None
            )
            diff = compare_rows(rows, actual)
            matches = trace_matches(trace, baseline["archive"]["trace"])
            record[mode] = dict(changes=diff, archive_matches=matches)
            if not device:
                expected = baseline["native"] if fixed or mode == "native" else baseline[mode]["matches"]
                expected_diff = [{} for _ in ids] if fixed or mode == "native" else baseline[mode]["changes"]
                require(
                    not any(isolated) and matches == expected and diff == expected_diff, "CPU rehearsal drift"
                )
        report["projections"][projection] = record
        save(args.out / f"{projection}.json", record)
    save(args.out / "summary.json", report)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for command in ("prepare", "rehearse", "device"):
        p = sub.add_parser(command)
        for key in ("model", "plan", "control", "out"):
            p.add_argument(key, type=Path)
        if command == "prepare":
            p.add_argument("--ntfs", type=Path)
            for key in PROJECTIONS:
                p.add_argument("--" + key, type=Path, required=True)
        else:
            p.add_argument("--sha256", required=True)
    args = cli.parse_args()
    require(not args.out.exists(), "Fresh output required")
    torch.set_num_threads(1)
    plan = check_plan(args.plan.read_bytes(), (args.model / "config.json").read_bytes())
    if args.command == "prepare":
        prepare(args, plan)
    else:
        compare(args, plan)


if __name__ == "__main__":
    main()
