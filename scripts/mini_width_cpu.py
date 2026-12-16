"""Run both staged Mini proposal widths and an independent CPU reference on saved prefixes."""
import argparse
from collections import Counter
from pathlib import Path

from cdna2 import dspark
from cdna2.io import read, save, sha
from cdna2.models import ROOT, checkpoint_check
from cdna2.runtime import verified_site
from scripts.dspark_pair import require


def run(args):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from cdna2 import dspark_cpu, dspark_emulate
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    require(not args.output.exists(), "Use a new output")
    lock = dspark.verify_draft(args.draft)
    require(not checkpoint_check(args.checkpoint, hash_weights=True), "Unexpected Mini checkpoint")
    prefix_file = args.prefixes / "prefixes.json"
    data = read(prefix_file)["cases"]
    cases = read(ROOT / "configs/dspark-workloads.json")
    require(set(data) == {r["name"] for r in cases if not r.get("held_out")}, "Wrong development set")
    with safe_open(str(args.checkpoint / "model-00001-of-00001.safetensors"), framework="pt") as f:
        head = f.get_tensor("model.llm.unembed.weight")
        embedding = f.get_tensor("model.llm.embed.weight")
        scale = f.get_tensor("model.llm.embed_norm.weight")

    def embed(ids):
        return dspark_emulate.rms(embedding[ids], scale, 1e-6)

    embed.weight = embedding
    embed.embed_norm = lambda values: dspark_emulate.rms(values, scale, 1e-6)
    full, weights = dspark_cpu.load_draft(args.draft, args.site, embed, head)
    original = dspark.profile()
    direct = dict(original, block_size=5)
    # The reference augments the checkpoint with two derived Markov projections.
    raw = {key: weights[key] for key in dspark.shapes(original)}
    short = dspark_emulate.CpuDraft(args.site, direct, raw, embed, head)
    total, cases, differences = Counter(), {}, []
    for name, row in sorted(data.items()):
        path = args.prefixes / (name+".safetensors")
        require(sha(path) == row["features_sha256"], "Changed input features")
        tensors = load_file(path)
        ids, states = tensors["ids"].tolist(), tensors["features"]
        n = row["input_length"]
        require(len(ids) == row["tokens"] and states.shape == (n+len(ids)-1, 4, 2304), "Bad features")
        result = Counter()
        for i in range(len(ids)-4):
            taps, anchor = states[:n+i], ids[i]
            truth = ids[i+1:i+5]
            predictions = []
            for model, cfg in ((full, original), (short, direct)):
                proposed, trace = model(taps, anchor)
                expected, _ = dspark_cpu.reference(cfg, weights, embed, head, taps, anchor)
                require(len(proposed) == cfg["block_size"]-1 and trace["hidden"].isfinite().all(),
                        "Wrong draft geometry or nonfinite outputs")
                a, b = [dspark_cpu.accepted_prefix(v[:4], truth, width=4) for v in (proposed, expected)]
                if proposed != expected:
                    differences.append(dict(case=name, offset=i, draft=len(proposed), staged=a, reference=b,
                         positions=[j for j in range(len(proposed)) if proposed[j] != expected[j]]))
                predictions.append((proposed[:4], a, b))
            (kept, a, ref_a), (small, b, ref_b) = predictions
            result.update(dict(windows=1, differing=int(kept != small), trim4=a, direct4=b,
                               ref_trim4=ref_a, ref_direct4=ref_b))
        cases[name] = dict(result)
        total.update(result)
        print(name, cases[name], flush=True)
    report = dict(device_execution=False, site=verified_site(args.site), draft=lock,
                  prefixes_sha256=sha(prefix_file), cases=cases, totals=dict(total), differences=differences)
    save(args.output, report)
    print(dict(total), differences)
    require(all(x["staged"] == x["reference"] for x in differences), "CPU matching prefixes differ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "draft", "prefixes", "site", "output"):
        p.add_argument("--"+key, required=True, type=Path)
    run(p.parse_args())
