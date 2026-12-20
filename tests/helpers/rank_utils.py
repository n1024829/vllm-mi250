"""Paired draft checks at identical greedy prefixes. No serving or timing."""

import argparse
from pathlib import Path

from cdna2 import dspark
from cdna2.io import read, save, sha
from cdna2.models import MINI, ROOT, checkpoint_check, models
from scripts.dspark_pair import require
from scripts.dspark_summary import audit
from scripts.mi210.native import inputs


def capture(checkpoint, native, history, output):
    """One causal Mini forward per saved trajectory, including the anchor predictions."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from cdna2 import hf_reference
    from cdna2.dflash_cpu import CPUProjection
    from cdna2.dspark_cpu import features

    manifest = ROOT / "configs/dspark-workloads.json"
    cases = inputs(native, manifest)
    output.mkdir(parents=True)
    require(not checkpoint_check(checkpoint, hash_weights=True), "Changed Mini checkpoint")
    hf_reference.check_rounding(torch, "cpu")
    shard, = [f["name"] for f in models()[MINI]["files"] if f["name"].startswith("model-")]
    with safe_open(str(checkpoint / shard), framework="pt", device="cpu") as weights:
        model, _, source = hf_reference.load(torch, checkpoint, weights, "cpu", cpu_projection=CPUProjection())
    results = {}
    for name, case in sorted(cases.items()):
        if case["held_out"]:
            continue
        path = history / "study" / f"{name}.json"
        check = audit(path, history / "greedy" / path.name, sha(manifest), case["category"])
        row = read(path)
        prompt = case["input_ids"]
        ids = row["decode"]["generated"]
        require(check.get("replayed") and not any(check["first"][k] for k in ("teacher", "greedy", "draft"))
                and row["input_ids"] == prompt and row["target_source"] == source
                and row["draft"]["sha256"] == dspark.assets()[dspark.WEIGHT]["sha256"]
                and 2 <= len(ids) and len(prompt) + len(ids) <= 128, "Unverified prefix")
        print("Replaying", name, flush=True)
        taps, greedy = features(model, prompt + ids[:-1])
        require(greedy[len(prompt)-1:] == ids and taps.isfinite().all(), "Target greedy replay changed")
        # Store only in the private run directory. Do not include these files in handoffs.
        dest = output / f"{name}.safetensors"
        save_file({"features": taps.contiguous(), "ids": torch.tensor(ids)}, dest)
        results[name] = dict(input_length=len(prompt), tokens=len(ids), history_sha256=sha(path),
                             features_sha256=sha(dest))
        save(output / "prefixes.json", dict(cases=results, target_source=source, inputs_sha256=sha(native)))
    require(len(results) == 10, "Incomplete development set")


def rank(logits, correct):
    """One-based rank with lower token ID winning an exact tie, as in argmax."""
    return 1 + int((logits > logits[correct]).sum()) + int((logits[:correct] == logits[correct]).sum())


def prefix_length(draft, expected):
    return next((j for j, token in enumerate(expected) if token != draft[j]), len(expected))


def compare(checkpoint, prefixes, native, site, original, intuit, output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from cdna2 import dspark_cpu, hf_reference
    from cdna2.dflash_cpu import CPUProjection
    from cdna2.runtime import verified_site

    cases = inputs(native, ROOT / "configs/dspark-workloads.json")
    data = read(prefixes / "prefixes.json")
    require(data["inputs_sha256"] == sha(native) and
            set(data["cases"]) == {k for k, v in cases.items() if not v["held_out"]}, "Wrong development set")
    require(not output.exists() and not checkpoint_check(checkpoint, hash_weights=True), "Output or target")
    shard, = [f["name"] for f in models()[MINI]["files"] if f["name"].startswith("model-")]
    with safe_open(str(checkpoint / shard), framework="pt", device="cpu") as weights:
        model, _, source = hf_reference.load(torch, checkpoint, weights, "cpu", cpu_projection=CPUProjection())
        head = weights.get_tensor("model.llm.unembed.weight")
    require(data["target_source"] == source, "Different reference implementation")
    embed = model.model.language_model.embed_tokens
    del model
    report = dict(diagnostic=True, device_execution=False, site=verified_site(site),
                  prefixes_sha256=sha(prefixes / "prefixes.json"), variants={})
    cfg = dspark.profile()
    for variant, path in (("original", original), ("intuit", intuit)):
        lock = dspark.verify_draft(path, variant)
        draft, w = dspark_cpu.load_draft(path, site, embed, head)
        results = {}
        for name, record in data["cases"].items():
            src = prefixes / f"{name}.safetensors"
            require(sha(src) == record["features_sha256"], "Changed features")
            tensors = load_file(src)
            ids, features = tensors["ids"].tolist(), tensors["features"]
            n = len(cases[name]["input_ids"])
            require(len(ids) == record["tokens"] and n == record["input_length"]
                    and features.shape == (n+len(ids)-1, 4, 2304), "Invalid trajectory")
            ranks, full, differences = [], [], []
            for i, anchor in enumerate(ids[:-1]):
                # Never expose states of the anchor itself or later tokens.
                taps = features[:n+i]
                guesses, trace = draft(taps, anchor, first_logits=True)
                reference, _ = dspark_cpu.reference(cfg, w, embed, head, taps, anchor)
                expected = ids[i+1:i+8]
                if guesses != reference:
                    positions = [j for j in range(7) if guesses[j] != reference[j]]
                    differences.append(dict(offset=i, positions=positions, known=len(expected),
                                            staged_prefix=prefix_length(guesses, expected),
                                            reference_prefix=prefix_length(reference, expected)))
                scores = trace["first_logits"]
                require(scores.isfinite().all() and guesses[0] == int(scores.argmax()), "Invalid first logits")
                ranks.append(rank(scores, ids[i+1]))
                if len(expected) == 7:
                    full.append(dspark_cpu.accepted_prefix(guesses, expected))
            results[name] = dict(first_ranks=ranks, full_window_matches=full, reference_differences=differences)
            print(variant, name, len(ranks), "prefixes", len(differences), "reference differences", flush=True)
        ranks = [v for row in results.values() for v in row["first_ranks"]]
        full = [v for row in results.values() for v in row["full_window_matches"]]
        report["variants"][variant] = dict(lock=lock, cases=results, prefixes=len(ranks),
            first_correct=ranks.count(1), second_choice=ranks.count(2), full_windows=len(full),
            matched=sum(full), reference_disagreements=sum(len(r["reference_differences"]) for r in results.values()))
        del draft, w
    save(output, report)
    require(all(d["staged_prefix"] == d["reference_prefix"] for arm in report["variants"].values()
                for case in arm["cases"].values() for d in case["reference_differences"]),
            "Draft arithmetic changed the accepted prefix. Inspect CPU evidence.")


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "native", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    actions = parser.add_subparsers(required=True)
    record = actions.add_parser("capture")
    record.set_defaults(fn=capture)
    record.add_argument("--history", type=Path, required=True)
    score = actions.add_parser("compare")
    score.set_defaults(fn=compare)
    for key in ("prefixes", "site", "original", "intuit"):
        score.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    fn = args.pop("fn")
    torch.set_num_threads(4)
    with torch.inference_mode():
        fn(**args)
