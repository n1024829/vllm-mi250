"""Separate execution geometry from expert accumulation at a saved Mini divergence."""
import argparse
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from cdna2 import dspark
from cdna2.dflash_cpu import CPUProjection
from cdna2.io import read, save, sha
from cdna2.models import MINI, ROOT, models
from cdna2.numerics import visits
from scripts.dspark_pair import require
from scripts.dspark_trajectories import PackedCPU
from scripts.mi210.native import inputs
from scripts.mini_cpu_target import load_target


class Trace:
    """Join split forwards in causal token order for every visit and both projections."""

    def __init__(self):
        self.schedule = visits(models()[MINI]["config"]["text_config"])
        self.data = defaultdict(list)
        self.override = None

    def reference(self, key, target):
        rows = self.baseline[self.index, key][self.offset:self.offset+self.length]
        return rows.reshape_as(target).to(target.dtype)

    def attention(self, module, args):
        x = args[0]
        if self.override == "attention" or (self.override == "visit2" and self.index == 2):
            x = self.reference("attention_mix", x)
        self.add("attention_mix", x[0])
        return (x, *args[1:])

    def reduction(self, module, args, result):
        if self.override == "reverse":
            rows = self.data[self.index, "w2_weight"][-1].reshape(self.length, 8, -1)
            return rows.flip(1).float().sum(1).reshape_as(result).to(result.dtype)

    def before(self, layer, args):
        self.index += 1
        require(layer is self.text.layers[self.schedule[self.index][0]], "Visit order changed")
        self.add("residual", args[0][0])

    def router(self, module, args, result):
        if self.override == "router":
            result = (result[0], self.reference("route_weights", result[1]), self.reference("routes", result[2]))
        self.add("router_input", args[0])
        self.add("routes", result[2])
        self.add("route_weights", result[1])
        return result

    def observe_attention(self, layer):
        layer.self_attn.o_proj.register_forward_pre_hook(self.attention)
        layer.mlp.experts.register_forward_hook(self.reduction)
        for name, module in (("attention_out", layer.self_attn.o_proj),
                             ("attention_conv", layer.post_attention_convolution),
                             ("expert_conv", layer.post_mlp_convolution)):
            module.register_forward_hook(lambda m, args, result, label=name: self.add(label, result[0]))

    def add(self, label, tensor):
        self.data[self.index, label].append(tensor.detach().clone().reshape(self.length, -1))

    def __call__(self, tensors, name, ids, values, maximum, repetitions):
        self.add(name + "_input", values)
        if maximum is not None:
            self.add(name + "_maximum", maximum)
        result = self.project(tensors, name, ids, values, maximum, repetitions)
        self.add(name, result)
        return result

    def forward(self, ids, cache, cached):
        self.index, self.length = -1, len(ids)
        result = self.text(input_ids=torch.tensor([ids]), use_cache=cached, cache=cache)
        require(self.index == 47 and (not cached or result.cache is not None), "Incomplete Mini forward")
        self.add("final", result.last_hidden_state[0])
        return result.cache

    def collect(self, model, project, prompt, suffix, cached, *, chunk=1):
        self.project = project
        self.data.clear()
        self.offset = 0
        if cached:
            cache = self.forward(prompt, None, True)
            for i in range(0, len(suffix), chunk):
                self.offset = len(prompt)+i
                cache = self.forward(suffix[i:i+chunk], cache, True)
        else:
            self.forward(prompt+suffix, None, False)
        data = {k:torch.cat(v) for k,v in self.data.items()}
        self.data.clear()
        logits = model.logit_softcap(model.lm_head(data[47,"final"]).float())
        require(logits.isfinite().all(), "Nonfinite target")
        return data, logits


def compare(left, right, length):
    require(list(left) == list(right), "Different visit order")
    first, start, first_bf16, changed = None, None, None, 0
    for (visit, label), tensor in left.items():
        a, b = tensor[:length], right[visit,label][:length]
        require(a.shape == b.shape and len(a) == length and a.dtype == b.dtype, "Incompatible trace")
        diff = (a != b)
        if diff.any():
            changed += 1
            i = int(diff.any(1).long().argmax())
            entry = dict(visit=visit, stage=label, row=i, unequal=int(diff[i].sum()),
                         max_abs=float((a[i].float()-b[i].float()).abs().max()))
            if first is None:
                first = entry
            if first_bf16 is None and a.dtype == torch.bfloat16:
                first_bf16 = entry
            if start is None or i < start["row"]:
                start = entry
    return dict(first_stage=first, first_bf16=first_bf16, earliest_row=start, changed_stages=changed)


def measure(trace, logits, prompt_len, overlap, old, new):
    length = prompt_len + overlap
    match = logits[prompt_len-1:length].argmax(-1)
    top = logits[length-1].topk(2).values
    taps = torch.stack([*(trace[i,"residual"] for i in dspark.profile()["target_layer_ids"][:-1]),
                        trace[47,"final"]], 1)
    def details(record):
        d = taps[:length] != record["features"][:length]
        mismatches = (match != record["ids"][:overlap+1]).nonzero()
        return dict(first_output=int(mismatches[0,0])+1 if len(mismatches) else None,
                    unequal_features=int(d.sum()), unequal_prompt_features=int(d[:prompt_len].sum()))
    return dict(old=details(old), new=details(new), margin=float(top[0]-top[1]),
                old_minus_new=float(logits[length-1,old["ids"][overlap]]-logits[length-1,new["ids"][overlap]]))


@torch.inference_mode()
def run(args):
    require(not args.output.exists(), "Choose a fresh result")
    cases = inputs(args.native, ROOT / "configs/dspark-workloads.json")
    prompt = cases[args.case]
    require(not prompt["held_out"], "Development cases only")
    earlier = read(args.early / "prefixes.json")
    later = read(args.target / "trajectories.json")
    cfg = later["config"]
    require(sha(args.native) == earlier["inputs_sha256"] == cfg["inputs_sha256"]
            and cfg["early_sha256"] == sha(args.early / "prefixes.json")
            and cfg["accelerator"] == sha(args.library), "Unpaired sources")
    tokens = prompt["input_ids"]
    def saved(root, meta):
        path = root / (args.case + ".safetensors")
        row = meta["cases"][args.case]
        require(sha(path) == row["features_sha256"] and len(tokens) == row["input_length"], "Changed trajectory")
        return load_file(path)
    old, new = saved(args.early, earlier), saved(args.target, later)
    ids = old["ids"].tolist()
    overlap = next((i for i,(x,y) in enumerate(zip(ids, new["ids"].tolist())) if x != y), None)
    require(overlap is not None and overlap == later["cases"][args.case]["saved_prefix_match"],
            "Expected a divergent case")
    trace = Trace()
    model, banks, source = load_target(args.checkpoint, trace, cfg["threads"])
    require(source["transformers_source"] == cfg["target_source"] == earlier["target_source"], "Source drift")
    trace.text = model.model.language_model
    for layer in trace.text.layers:
        layer.register_forward_pre_hook(trace.before)
        layer.mlp.gate.register_forward_hook(trace.router)
        if args.partition:
            trace.observe_attention(layer)
    study = dict(cpu_only=True, case=args.case, prompt=len(tokens), divergence=overlap+1, source=source,
                 library=cfg["accelerator"], early=cfg["early_sha256"], target=sha(args.target/"trajectories.json"),
                 trials={}, contrasts={}, complete=False)
    previous = {}
    if args.partition:
        # Every path receives exactly the same prefix and has no lookahead tokens.
        # In particular, separate allocation of a cache from actual multi-call reuse.
        sequence = tokens + ids[:overlap]
        require(overlap > 1, "Need at least two suffix tokens")
        project = PackedCPU(args.library, cfg["threads"])
        for label, split, chunk, cached in (
            ("single", len(sequence), 1, False), ("allocate", len(sequence), 1, True),
            ("two_chunks", len(tokens), overlap, True), ("last_only", len(sequence)-1, 1, True),
            ("incremental", len(tokens), 1, True),
            *((name, len(tokens), 1, True) for name in ("router", "visit2", "attention", "reverse")),
        ):
            if label in ("router", "visit2", "attention", "reverse"):
                trace.baseline = previous["single"]
                trace.override = label
            data, logits = trace.collect(model, project, sequence[:split], sequence[split:], cached, chunk=chunk)
            trial = measure(data, logits, len(tokens), overlap, old, new)
            # Re-score only the two disputed rows in FP64 on the identical final hidden state.
            # This breaks BF16 head ties but cannot establish the global FP64 winner.
            pair = [ids[overlap], int(new["ids"][overlap])]
            raw = model.lm_head.weight[pair].double() @ data[47,"final"][-1].double()
            a,b = model.logit_softcap(raw).tolist()
            study["trials"][label] = dict(trial, split=split, chunk=chunk, cached=cached,
                                          fp64_old_minus_new=a-b, greedy=int(logits[-1].argmax()))
            for key, other in previous.items():
                study["contrasts"][key+" vs "+label] = compare(other, data, len(sequence))
            previous[label] = data
            print(label, trial, flush=True)
            save(args.output, study)
        study["complete"] = True
        save(args.output, study)
        return
    for name, project, threads in (("avx", PackedCPU(args.library, cfg["threads"]), cfg["threads"]),
                                   ("torch", CPUProjection(), 4)):
        torch.set_num_threads(threads)
        for geometry, suffix in (("cached", ids[:overlap]), ("prefix", ids[:overlap]), ("full", ids[:-1])):
            label = name + "/" + geometry
            print("Running", label, flush=True)
            data, logits = trace.collect(model, project, tokens, suffix, geometry == "cached")
            trial = measure(data, logits, len(tokens), overlap, old, new)
            study["trials"][label] = dict(trial, threads=threads)
            for key, other in previous.items():
                if key.split("/")[0] == name or key.split("/")[1] == geometry:
                    study["contrasts"][key+" vs "+label] = compare(other, data, len(tokens)+overlap)
            previous[label] = data
            print(label, trial, flush=True)
            save(args.output, study)
    # Check for a thread-count confound using the fast calculation at the slower arm's thread count.
    torch.set_num_threads(4)
    for geometry in ("cached", "prefix"):
        data, logits = trace.collect(model, PackedCPU(args.library, 4), tokens, ids[:overlap], geometry == "cached")
        label = "avx4/" + geometry
        study["trials"][label] = dict(measure(data, logits, len(tokens), overlap, old, new), threads=4)
        for name in ("avx", "torch"):
            key = name + "/" + geometry
            study["contrasts"][key+" vs "+label] = compare(previous[key], data, len(tokens)+overlap)
        print(label, study["trials"][label], flush=True)
        save(args.output, study)
    study["complete"] = True
    save(args.output, study)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "native", "early", "target", "library", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--case", default="edit")
    p.add_argument("--partition", action="store_true", help="Hold all input tokens fixed and vary cache splits")
    run(p.parse_args())
