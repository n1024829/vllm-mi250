"""Native MTP prefix opportunities on real teacher-forced Nano target states."""
import argparse
from concurrent.futures import Future
from pathlib import Path

import torch
from safetensors.torch import load_file

from cdna2 import mistral5_draft as draft, mistral5_fast as fast, mistral5_store as store
from cdna2 import mistral5_vocab as vocab
from cdna2.io import digest, read, save, sha
from cdna2.mistral5_probe import sub
from cdna2_nano import model, sparse, weights
from replay import batch
from scripts.mi210.nano_full import CASES, PLAN_SHA256, compare, require


def counts(rows):
    return [dict(depth=i, opportunities=sum(len(x["expected"]) >= i for x in rows),
                 prefix_matches=sum(len(x["expected"]) >= i and x["draft"][:i] == x["expected"][:i]
                                    for x in rows)) for i in (1,2,3)]


@torch.inference_mode()
def run(args):
    require(not torch.cuda.is_available() and not args.out.exists(), "CPU and new output required")
    rec = read(args.source/"summary.json")
    ref = read(args.reference)
    require(rec["cpu_only"] and rec["teacher_forced"] and rec["stable_cpu"]
            and rec["reference_sha256"] == sha(args.reference) == args.sha256
            and rec["plan"] == ref["plan"] == PLAN_SHA256 and ref["prompts"] == digest(CASES)
            and rec["reference_cases"] == digest(ref["cases"])
            and sha(args.source/"hidden.safetensors") == rec["hidden_sha256"], "Mismatched target")
    compare(ref["cases"], ref["cases"])
    torch.set_num_threads(3)
    hidden = load_file(str(args.source/"hidden.safetensors"))
    cfg, tensors, _ = store.load(args.root, "nano")
    w = weights.Bank("cpu", 0, 1, True)
    w.load(tensors.items())
    ready = fast.prepare(tensors)
    matrix = tensors["output.weight"].float()
    rows, verified = [], 0
    for name, (_, prompt) in CASES.items():
        tokens = ref["cases"][name]["tokens"]
        # The target at position j is paired with the token at j+1. The
        # prediction from that pair is for j+2. No future token enters a branch.
        shifted = prompt[1:]+tokens
        states = hidden[name]
        require(states.shape == (len(shifted),3072) and states.dtype == torch.bfloat16
                and len(shifted) <= 16 and torch.isfinite(states).all(), "Bad target rows")
        pages = sparse.Paged(torch.zeros(2,16,1156,dtype=torch.uint8), True)
        history = None
        for j, token in enumerate(shifted[:-1]):
            expected = shifted[j+1:j+4] if j >= len(prompt)-1 else []
            h = states[j:j+1]
            step = draft.prepare(token, h, history, ready, cfg)
            future = Future()
            future.set_result(fast.routed(*step[3:], sub(ready,"mtp_layers.0."), cfg))
            _, control, history = draft.finish(step, ready, cfg, worker=future, head=lambda *_: None)
            proposals = []
            for pos in range(max(1,len(expected))):
                e = tensors["tok_embeddings.weight"][token:token+1]
                h, ids = model.draft_step(w, e, h, pages, batch(j+pos), lambda a:a)
                if not pos:
                    require(torch.equal(control,h) and torch.equal(ids, step[-1])
                            and torch.equal(pages.kv[1,:j+1].view(torch.bfloat16),history),
                            "MTP differs from independent committed history")
                    verified += 1
                if expected:
                    scores = vocab.logits(h, matrix)
                    token = int(scores.argmax())
                    proposals.append(token)
                    if token == 2:
                        break
            # The next real target overwrites the speculative suffix. Causal
            # lengths hide abandoned rows. Compare every committed KV above.
            if expected:
                rows.append(dict(case=name, anchor=j-len(prompt)+2, expected=expected, draft=proposals))
        print(name, counts(rows), flush=True)
    save(args.out, dict(cpu_only=True, teacher_forced=True, measured_acceptance=False, device_execution=False,
         source=sha(__file__), target=sha(args.source/"summary.json"), reference=args.sha256,
         torch=torch.__version__, committed_checks=verified, counts=counts(rows), rows=rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source","reference","out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--root", type=Path, default=Path("staging/mistral5/nano"))
    cli.add_argument("--sha256", required=True)
    run(cli.parse_args())
