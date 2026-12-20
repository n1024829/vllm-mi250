"""Replay bundled Mini at both draft widths on every saved development prefix, CPU only."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from cdna2 import dspark, dspark_cpu, dspark_emulate
from cdna2.io import read, save, sha
from cdna2.models import MINI, ROOT, checkpoint_check, models
from cdna2.runtime import verified_site
from scripts.dspark_candidates import backbone, projected_context
from scripts.dspark_pair import require
from scripts.intuit_cpu import prefix_length
from scripts.mi210.native import inputs


def propose(engine, cache, taps, offsets, anchors):
    """Compute a single primary chain per anchor. No padding across draft widths."""
    m = engine.draft
    width = m.config.draft_block_size - 1
    hidden, contexts = backbone(engine, cache, taps, offsets, anchors)
    batch = len(anchors)
    base = m.compute_base_logits(hidden).view(batch, width, -1)
    state = hidden.new_zeros(batch, m.config.markov_rank)
    prev = anchors
    ids, probs = [], []
    for j, context in enumerate(contexts):
        state, bias = m.markov_step(state, prev, context)
        logits = m.markov_logits(base[:, j], bias).float()
        prev = logits.argmax(-1)
        ids.append(prev)
        probs.append(logits.softmax(-1).amax(-1))
    confidence = torch.stack(probs, 1)
    require(len(ids) == width and confidence.isfinite().all() and hidden.isfinite().all(),
            "Invalid proposal chain")
    return torch.stack(ids, 1).tolist(), confidence.tolist()


def score(engine, width, tensors, row, batch, reference):
    ids, taps = tensors["ids"].tolist(), tensors["features"]
    n = row["input_length"]
    require(len(ids) == row["tokens"] and taps.shape == (n+len(ids)-1, 4, 2304)
            and taps.isfinite().all(), "Bad saved features")
    cache = projected_context(engine, taps)
    points, checks = [], []
    for start in range(0, len(ids)-1, batch):
        stop = min(start + batch, len(ids)-1)
        guesses, confidence = propose(engine, cache, taps, torch.arange(start, stop)+n,
                                      torch.tensor(ids[start:stop]))
        for i, (chain, probs) in enumerate(zip(guesses, confidence, strict=True), start):
            truth = ids[i+1:i+1+width]
            count = prefix_length(chain, truth)
            if i in {0, (len(ids)-1)//2, len(ids)-2}:
                single, _ = engine(taps[:n+i], ids[i])
                expected, _ = reference(taps[:n+i], ids[i])
                checks.append(dict(offset=i, single=chain == single, reference=chain == expected,
                                   matches=count == prefix_length(expected, truth)))
                require(chain == single and checks[-1]["matches"], f"Width {width} check failed at {i}")
            points.append((chain, probs, count))
    require(len(points) == len(ids)-1, "Missing offsets")
    return points, checks


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    require(args.batch > 0 and not args.output.exists(), "Use a positive batch and fresh output")
    native = inputs(args.native, ROOT / "configs/dspark-workloads.json")
    dev = {k:v for k,v in native.items() if not v["held_out"]}
    meta = args.target / "trajectories.json"
    manifest = read(meta)
    require(manifest["config"]["inputs_sha256"] == sha(args.native)
            and set(manifest["cases"]) == set(dev), "Unexpected inputs or trajectory set")
    lock = dspark.verify_draft(args.draft)
    require(not checkpoint_check(args.checkpoint, hash_weights=True), "Changed checkpoint")
    site = verified_site(args.site)
    shard, = [f["name"] for f in models()[MINI]["files"] if f["name"].startswith("model-")]
    # Only these three tensors are needed. Avoid reserving a private mapping for all experts.
    with safe_open(str(args.checkpoint / shard), framework="pt", device="cpu", backend="pread") as f:
        head = f.get_tensor("model.llm.unembed.weight")
        embedding = f.get_tensor("model.llm.embed.weight")
        scale = f.get_tensor("model.llm.embed_norm.weight")

    def embed(indices):
        return dspark_emulate.rms(embedding[indices], scale, 1e-6)

    embed.weight = embedding
    embed.embed_norm = lambda x: dspark_emulate.rms(x, scale, 1e-6)
    full, weights = dspark_cpu.load_draft(args.draft, args.site, embed, head)
    original = dspark.profile()
    direct = dict(original, block_size=5)
    short = dspark_emulate.CpuDraft(args.site, direct, {k:weights[k] for k in dspark.shapes(original)}, embed, head)
    report = dict(cpu_only=True, schema_version=1, target_sha256=sha(meta), inputs_sha256=sha(args.native),
                  draft=lock, site=site, batch=args.batch, threads=args.threads, torch=torch.__version__,
                  cases={}, complete=False)
    for name, row in sorted(manifest["cases"].items(), key=lambda x:x[1]["tokens"]):
        path = args.target / (name+".safetensors")
        require(sha(path) == row["features_sha256"] and row["input_length"] == len(dev[name]["input_ids"])
                and 1 < row["tokens"] <= dev[name]["max_tokens"], "Trajectory mismatch")
        tensors = load_file(path)
        terminal = int(tensors["ids"][-1]) == dev[name]["eos"]
        require(row["finish"] == ("stop" if terminal else "length")
                and (terminal or row["tokens"] == dev[name]["max_tokens"])
                and not (tensors["ids"][:-1] == dev[name]["eos"]).any(), "Bad stop")
        trials, checks = {}, {}
        for width, engine, config in ((7, full, original), (4, short, direct)):
            def reference(taps, anchor, cfg=config):
                return dspark_cpu.reference(cfg, weights, embed, head, taps, anchor)
            trials[width], checks[str(width)] = score(engine, width, tensors, row, args.batch, reference)
        points = [dict(seven=a, direct=b, different=chain[:4] != short_chain, confidence=probs)
                  for (chain, probs, a), (short_chain, _, b) in zip(trials[7], trials[4], strict=True)]
        report["cases"][name] = dict(target=row, points=points, checks=checks)
        save(args.output, report)
        print(name, len(points), "offsets", sum(p["different"] for p in points), "changed chains", flush=True)
    report["complete"] = True
    save(args.output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "native", "target", "draft", "site", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=6)
    run(p.parse_args())
