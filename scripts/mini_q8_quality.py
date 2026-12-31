"""One-device checkpoint comparison for #366. No throughput measurements."""

import argparse
import hashlib
from pathlib import Path

from vllm_cdna2 import serve
from vllm_cdna2.catalog import MINI, checkpoint_check, model_shape, models
from vllm_cdna2.io import append, digest, rows, save, sha
from vllm_cdna2.runtime import build_identity, site_hash

READER = "0575df744dcda8b10b52af53efd2f12e4a56ad72e96995bbb1361cf757deaf46"
BASE = "5dc2602d8425b3df8fee5a46c6309e1000fbdd0232bd8d9b63435035bac5d5a8"
FENCE = list(range(2, 34))
TEACHERS = {
    "calibration": (128, "Track {i} is clear. The next train arrives in {j} minutes."),
    "prose": (384, "At dawn on day {i}, the tide left {j} shells on the bank. By dusk the sand was bare."),
    "code": (384, "def score_{i}(x):\n    return (x + {j}) % {i}\nassert score_{i}(0) == {j} % {i}"),
    "reasoning": (384, "Box {i} has {j} pieces. After taking {i} away, the remaining count is {d}."),
    "edit": (384, "Revision {i}. Replace 'part {j} was used' with 'we used part {j}'. Keep the title."),
    "turns": (384, "User: Add {i} to the running count {j}.\nAssistant: The count is now {s}."),
    "retrieval": (2048, "Parcel {i} used shelf {j}. A clerk scanned label {d} and closed the bin."),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stage(root, reader, *, direct=False, timing=False):
    """Only modify an unpacked git archive in the private wheel build."""
    root = root.resolve()
    module = root / "src/vllm_cdna2/models/inkling2_mini"
    target = module / "mini.py"
    staged = module / "q8_reader.py"
    require(not (root / ".git").exists() and target.resolve() == target, "Use a disposable archive")
    data = reader.read_bytes()
    require(
        sha(target) == BASE and hashlib.sha256(data).hexdigest() == READER, "Unexpected integration inputs"
    )
    marker = "        if directory:\n            import torch\n"
    text = target.read_text()
    require(text.count(marker) == 1, "Missing worker hook")
    module_name = "mini_native" if direct else "mini_q8_worker"
    if timing:
        require(not direct, "Select a single experiment")
        module_name = "mini_tp1_timing"
    new = marker + (
        f"            from scripts.{module_name} import install as install_quality\n"
        "            install_quality(self, vllm_config, Path(directory))\n"
    )
    # Archives since #349 already contain the reader. Never overwrite it.
    if staged.exists():
        require(
            staged.is_file() and not staged.is_symlink() and sha(staged) == READER, "Unexpected staged reader"
        )
    else:
        with staged.open("xb") as dest:
            dest.write(data)
    target.write_text(text.replace(marker, new))
    print("Integration", sha(target), sha(staged))


def prompts():
    for name, (length, template) in TEACHERS.items():
        lines = [
            template.format(i=i, j=i * 3 + 2, d=i * 2 + 2, s=4 * i + 2) for i in range(1, length // 10 + 1)
        ]
        tokens = serve.prompt_tokens("\n".join(lines))
        begin = end = []
        if name == "retrieval":
            begin = serve.prompt_tokens("The master key is R79W.\n")
            end = serve.prompt_tokens("\nWhich key opens the door? The master key is R79W.")
        ids = begin + tokens[: length - len(begin) - len(end)] + end
        require(len(ids) == length, "Short teacher input")
        yield name, ids


def verify(events, arm, steps, length, *, direct=False):
    """Require coverage of all four full layers, with three passes through the middle two."""
    calls = [e for e in events if "n" in e]
    require(
        [(e["n"], e["seq"]) for e in calls] == [s for s in steps for _ in range(8)],
        "Missing or unexpected attention calls",
    )
    for e in calls:
        require(e.get("direct", False) is direct, "Unexpected reader mode")
        expected = 2 * ((e["n"] + 7) // 8) if arm == "q8" else 0
        if direct:
            expected = 1 + int(e["n"] == 1) if arm == "q8" else 0
            require(
                len(e["binaries"]) == expected
                and all(len(pair) == 2 and all(len(h) == 64 for h in pair) for pair in e["binaries"]),
                "Missing kernel pair",
            )
        require(e["launches"] == expected and bool(e["binaries"]) == bool(expected), "Dispatch")
    scores = [e for e in events if "rows" in e]
    require(
        sum(e["rows"] for e in scores) == length and all(e["vocab"] == 200058 for e in scores),
        "Incomplete full vocabulary coverage",
    )
    return dict(
        calls=len(calls),
        launches=sum(e["launches"] for e in calls),
        peak_bytes=max((e["peak"] for e in calls), default=0),
        logits=digest(scores),
    )


def chunks(length):
    return [(min(512, length - i), min(length, i + 512)) for i in range(0, length, 512)]


def chat_steps(answer, events):
    """Match the entire single-request trace before changing the reader.

    At depth two, a natural stop below the cap leaves one decode in flight.
    Its output is discarded. The following one-token request cannot overlap
    execution on this worker or launch any continuation of its own.
    """
    start = answer["prompt_tokens"]
    count = answer["completion_tokens"]
    cap = answer["max_tokens"]
    finish = answer["finish_reason"]
    require(finish in ("stop", "length") and 0 < count <= cap, "Unexpected chat termination")
    require(finish == "stop" or count == cap, "Short capped response")
    ahead = int(count < cap)
    prefix = chunks(start)
    require(all(n > 1 for n, _ in prefix), "Ambiguous singleton chat prefill")
    steps = [(1, start + i) for i in range(1, count + ahead)]
    expected = [*prefix, *steps, (len(FENCE), len(FENCE))]
    require(
        [(e.get("prefill"), e.get("n"), e["seq"]) for e in events]
        == [(n if n > 1 else None, 1 if n == 1 else None, seq) for n, seq in expected for _ in range(8)],
        "Chat prefill, decode, lookahead or fence coverage",
    )
    return steps, ahead


def request(path, name, ids):
    if ids:
        scores, top = serve.teacher([ids], details=True)[0]
        require(len(scores) == len(top) == len(ids) - 1, "Forced token coverage")
        steps = chunks(len(ids))
        return (
            (scores, top),
            steps,
            dict(tokens=len(ids), prompt=digest(ids), near=sum(a[0][1] - a[1][1] <= 0.02 for a in top)),
        )
    if name == "greedy":
        from vllm_cdna2.models.inkling2_mini.parity_check import scores as bad_steps

        trace = serve.decode_consistency(path, list(range(2, 130)))
        require(not bad_steps(trace), "Mini strict teacher gap or winner")
        steps = [(1, i) for i in range(129, 144)] * 2
        return (
            (trace["generated"], trace["checks"], trace["stream"]["finish_reason"]),
            steps,
            dict(tokens=16, max_gap=trace["max_difference"]),
        )
    group, index = name.split("-")
    (answer,) = serve.application(group, only=int(index), max_tokens=128, effort="none")
    start = answer["prompt_tokens"]
    count = answer["completion_tokens"]
    require(
        answer["generated_sha256"] and answer["prompt_sha256"] and start > 1 and count >= 1,
        "Missing application output",
    )
    save(path / "response.json", answer)
    # A returned HTTP response alone does not drain the worker. Keep the
    # arm and evidence path stable until the next prefill has completed.
    (fence,) = serve.greedy_batch([FENCE], max_tokens=1)
    save(path / "fence.json", fence)
    steps, ahead = chat_steps(answer, rows(path / "events.jsonl"))
    return (
        answer,
        steps,
        dict(
            tokens=count,
            prompt_tokens=start,
            verdict=answer["verdict"],
            finish=answer["finish_reason"],
            lookahead=ahead,
            fence=digest(fence),
        ),
    )


def compare(root, name, ids, *, direct=False):
    control = root / "active.json"
    baseline = None
    arms = ("native", "repeat") if name == "calibration" else ("native", "q8", "restored")
    for arm in arms:
        path = root / f"{name}-{arm}"
        path.mkdir()
        save(control, dict(run=path.name, arm=arm, teacher=bool(ids), chat=not ids and name != "greedy"))
        try:
            result, steps, metrics = request(path, name, ids)
            if ids or name == "greedy":
                save(path / "response.json", result)
        finally:
            control.unlink()
        proof = verify(rows(path / "events.jsonl"), arm, steps, len(ids), direct=direct)
        fingerprint = digest([result, proof["logits"]])
        record = dict(case=name, arm=arm, **metrics, **proof, sha256=fingerprint)
        append(root / "results.jsonl", record)
        print(record, flush=True)
        if baseline is None:
            baseline = fingerprint, metrics.get("fence")
        require((fingerprint, metrics.get("fence")) == baseline, "Changed model or fence result")


def run(root, checkpoint, *, direct=False):
    from vllm_cdna2.models.inkling2.dspark import verify_draft

    root.mkdir()
    require(not checkpoint_check(checkpoint, hash_weights=True), "Checkpoint identity")
    verify_draft(checkpoint)
    trial = dict(
        runtime="plugin",
        tp=1,
        mode="eager",
        checkpoint=str(checkpoint),
        prefix_cache=False,
        max_seqs=1,
        chunk_budget=512,
        shape=model_shape(models()[MINI]),
        **build_identity(),
    )
    save(root / "trial.json", trial)
    print("Checkpoint verified", flush=True)
    with serve.serving(trial, root) as dispatch:
        require(
            dispatch["method"] == "none" and dispatch["workers"][0]["site_sha256"] == site_hash(),
            "Wrong target",
        )
        cases = dict(prompts())
        save(root / "prompts.json", cases)
        for name, ids in cases.items():
            compare(root, name, ids, direct=direct)
        compare(root, "greedy", [], direct=direct)
        for name in (
            "confirmation-0",
            "confirmation-1",
            "confirmation-2",
            "confirmation-3",
            "screening-4",
            "screening-6",
        ):
            compare(root, name, [], direct=direct)
    records = rows(root / "results.jsonl")
    require(any(r["launches"] for r in records if r.get("verdict")), "Missing chat decode")
    print("Q8v model comparison and rollback complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "run"))
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--direct", action="store_true", help="Native TP1 live merge and mass-only reset")
    parser.add_argument("--timing", action="store_true", help="Stage the separate TP1 timing hook")
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.root, args.source, direct=args.direct, timing=args.timing)
    else:
        require(not args.timing, "Use scripts.mini_tp1_timing for timing")
        run(args.root, args.source, direct=args.direct)
