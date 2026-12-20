"""Prepare a private, explicitly non-qualifying Mini trace for independent calibration."""
import argparse
import math
from pathlib import Path

import torch

from cdna2 import numerics, oracle, reference
from cdna2.dflash_cpu import CPUProjection
from cdna2.io import canonical, digest, read, save, sha
from cdna2.mini_frames import EOS
from cdna2.models import MINI, ROOT, models
from scripts.dspark_pair import require
from scripts.mini_cpu_target import load_target


def scalar_projection(tensors, name, expert, column, activation, outer, fmt):
    """Decode one complete output row, independently of the vectorised lookup tables."""
    weights = reference.decode(tensors[name][expert,column].tolist(), tensors[name+"_scale"][expert,column].tolist(),
                               n=1, k=len(activation), fmt=fmt)[0]
    if fmt == "nvfp4":
        outer *= float(tensors[name+"_amax"][expert])/float(tensors[name+"_outer_scale_denominator"])
    return math.fsum(a*b for a,b in zip(activation, weights, strict=True))*outer


class Audit(CPUProjection):
    """Sample every route of the last prompt token on each physical visit."""

    def __init__(self):
        super().__init__()
        self.schedule = numerics.visits(models()[MINI]["config"]["text_config"])
        self.samples = None

    def router(self, module, args, result):
        if self.samples is None:
            return
        index = len(self.samples)
        layer, loop = self.schedule[index]
        require(module is self.layers[layer].mlp.gate, "Unexpected router order")
        x = args[0][-1].double()
        scores = torch.mv(module.weight.double(), x).sigmoid()
        ids = result[2][-1]
        weights = scores[ids]
        weights = weights / weights.sum() * 8
        chosen = (scores + module.e_score_correction_bias.double()).topk(8).indices
        self.samples.append(dict(visit=index, layer=layer, loop=loop,
                                 routes_match=set(chosen.tolist()) == set(ids.tolist()),
                                 weight_gap=float((result[1][-1].double()-weights).abs().max())))
        self.row = -len(ids)
        self.routing = result[1][-1].double().tolist()
        self.activations = [x.tolist()]*len(ids)
        self.ids = ids.tolist()

    def __call__(self, tensors, name, ids, values, maximum, repetitions):
        result = super().__call__(tensors, name, ids, values, maximum, repetitions)
        if self.samples is None:
            return result
        if ids[self.row:].tolist() != self.ids:
            raise ValueError("Routed projection order changed")
        samples = []
        for j, expected in enumerate(self.activations):
            row = self.row + j
            samples.append(self.sample(tensors, name, ids, values, maximum, repetitions, result, row, expected))
            if name == "w13_weight":
                # Reconstruct the individual routed down-projection inputs.
                gate, up = result[row].double().reshape(-1, 2).T
                routed = 4*(gate/4).tanh()*gate.sigmoid()*25*(up/25).tanh()*self.routing[j]
                self.activations[j] = routed.tolist()
        self.samples[-1][name] = samples
        return result

    @staticmethod
    def sample(tensors, name, ids, values, maximum, repetitions, result, row, expected):
        fmt = "nvfp4" if maximum is not None else "mxfp8"
        quant, outer = numerics.activation(expected, fmt)
        observed = values[row].float().tolist()
        if fmt == "nvfp4":
            # W13 repeats each token maximum for all routes. W2 has one per routed row.
            require(float(maximum[row//repetitions]) == max(abs(numerics.bf16(v)) for v in expected),
                    "Wrong activation maximum")
        expert = int(ids[row])
        columns = [0, 1, result.shape[1]//2, result.shape[1]-1]
        exact = [scalar_projection(tensors, name, expert, j, observed, outer, fmt) for j in columns]
        output = result[row, columns].float().tolist()
        require(all(math.isfinite(v) for v in exact+output), "Nonfinite projection")
        return dict(fmt=fmt, inputs=len(quant), outputs=result.shape[1],
            activation_mismatches=sum(a != b for a,b in zip(quant, observed, strict=True)),
            scalar_dots=len(columns), bf16_mismatches=sum(numerics.bf16(a) != b for a,b in zip(exact,output)),
            max_abs_before_rounding=max(abs(a-b) for a,b in zip(exact,output)),
            max_abs_after_rounding=max(abs(numerics.bf16(a)-b) for a,b in zip(exact,output)))


def append_row(handle, case, position, prefix, logits):
    require(logits.shape == (oracle.vocab_size(),) and logits.isfinite().all(), "Wrong logits")
    handle.write(canonical(dict(id=case, position=position, prefix=prefix, logits=logits.tolist(),
                                independent=False, diagnostic=True))+"\n")
    best = logits.topk(2).values
    return float(best[0]-best[1])


@torch.inference_mode()
def prepare(checkpoint, output, limit):
    require(not output.exists() and 1 <= limit <= 128, "Choose a fresh directory and 1-128 greedy steps")
    config = ROOT / "configs/oracle.example.json"
    cases = read(config)["cases"]
    audit = Audit()
    model, banks, source = load_target(checkpoint, audit, 4)
    audit.layers = model.model.language_model.layers
    for layer in audit.layers:
        layer.mlp.gate.register_forward_hook(audit.router)
    source.update(script=sha(__file__), scalar=sha(numerics.__file__), decoder=sha(reference.__file__),
                  projection=sha(ROOT/"cdna2/dflash_cpu.py"), template=sha(config))
    output.mkdir(parents=True)
    teacher = output/"teacher.private.jsonl"
    greedy = output/"greedy.private.jsonl"
    sample = dict(cpu_only=True, diagnostic=True, independent=False, qualified=False, calibrated=False,
                  greedy_limit=limit, source=source, cases={})

    def forward(ids, audit_stages):
        for bank in banks:
            bank.visits = 0
        audit.samples = [] if audit_stages else None
        x = model.model.language_model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
        require([bank.visits for bank in banks] == [1]*6+[3]*12+[1]*6, "Incorrect loop dispatch")
        # Limit FP32 conversion scratch space without including padded vocabulary entries.
        logits = torch.cat([torch.nn.functional.linear(x.float(), w.float())
                            for w in model.lm_head.weight.split(8192)], dim=1)
        capped = model.logit_softcap(logits)
        require(capped.shape == (len(ids), oracle.vocab_size()) and capped.isfinite().all(), "Invalid head")
        gap = (capped.double()-30*(logits.double()/30).tanh()).abs().max()
        return capped, float(gap)

    results = []
    with teacher.open("x", encoding="utf-8", newline="\n") as teach, greedy.open("x", encoding="utf-8", newline="\n") as gen:
        for case in cases:
            label, ids = case["id"], case["token_ids"]
            print("Calibrating", label, flush=True)
            rows, cap_gap = forward(ids, True)
            stages = audit.samples
            require(len(stages) == 48 and all("w2_weight" in row and "w13_weight" in row for row in stages),
                    "Incomplete stage coverage")
            scores, tops, margins = [], [], []
            for pos, token in enumerate(ids[1:],1):
                logits = rows[pos-1]
                margins.append(append_row(teach, label, pos, ids[:pos], logits))
                score, top = oracle.score_logits(logits.tolist(), token)
                scores.append(score)
                tops.append(top)
            generated, greedy_margins = [], []
            for step in range(1,limit+1):
                prefix = ids+generated
                if step > 1:
                    rows, gap = forward(prefix, False)
                    cap_gap = max(cap_gap, gap)
                greedy_margins.append(append_row(gen, label, step, prefix, rows[-1]))
                generated.append(int(rows[-1].argmax()))
                if generated[-1] == EOS:
                    break
            results.append(dict(case, greedy_token_ids=generated, target_logprobs=scores, top=tops))
            sample["cases"][label] = dict(stages=stages, teacher_margins=margins, greedy_margins=greedy_margins,
                                           max_softcap_error=cap_gap, eos=generated[-1] == EOS)
            print(label, len(scores), "teacher rows", len(generated), "greedy rows", flush=True)
    scores = dict(oracle.recipe(), schema_version=1, implementation="Transformers local CPU arithmetic diagnostic",
                  independent=False, diagnostic=True, source_sha256=digest(source), cases=results,
                  logits_sha256=sha(teacher), greedy_logits_sha256=sha(greedy), greedy_sha256=oracle.greedy_hash(results))
    path = output/"scores.private.json"
    save(path, oracle.validate(scores, allow_diagnostic=True))
    save(output/"calibration.json", dict(sample, files={p.name:sha(p) for p in (path,teacher,greedy)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=2, help="Diagnostic length, stops sooner at EOS")
    args = parser.parse_args()
    prepare(args.checkpoint, args.output, args.limit)
