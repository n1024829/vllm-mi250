"""Local calibration diagnostics only. Run in the isolated draft CPU environment."""
import argparse
import runpy
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from tokenizers import Tokenizer

from cdna2 import hf_reference, oracle
from cdna2.dflash_cpu import CPUProjection
from cdna2.io import digest, read, save, sha
from cdna2.models import DATA, MINI, checkpoint_check, models


def render(path, renderer):
    core = runpy.run_path(str(renderer))
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))

    class Adapter:
        def encode_text(self, text):
            return tok.encode(text, add_special_tokens=False).ids

        def encode_special(self, token):
            return next(tok.token_to_id(t) for t in core["SPECIAL_TOKEN_SPELLINGS"][token]
                        if tok.token_to_id(t) is not None)

    case = read(DATA / "prompts.json")["screening"][6]
    message = case["prompt"].replace("{context}", "blue pebble " * case["context_repetitions"])
    for effort, size in ((.2, 1710), (0., 1708)):
        ids = core["render_inkling2_messages"]([dict(role="user", content=message)], Adapter(),
                                               reasoning_effort=effort)
        if len(ids) != size:
            raise ValueError(f"Changed input length {len(ids)}")
        print(effort, size, digest(ids), ids[:16], ids[-10:], flush=True)


@torch.inference_mode()
def compare(path, output):
    if output.exists() or transformers.__version__ != "5.25.1" or checkpoint_check(path, hash_weights=True):
        raise ValueError("Use a new directory, Transformers 5.25.1 and the verified local Mini snapshot")
    torch.set_num_threads(4)
    hf_reference.check_rounding(torch, "cpu")
    shard, = [f["name"] for f in models()[MINI]["files"] if f["name"].startswith("model-")]
    with safe_open(str(path / shard), framework="pt", device="cpu") as weights:
        model, banks, source = hf_reference.load(torch, path, weights, "cpu", cpu_projection=CPUProjection())

    def logits(ids):
        for bank in banks:
            bank.visits = 0
        x = model.model.language_model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
        if [bank.visits for bank in banks] != [1]*6 + [3]*12 + [1]*6:
            raise ValueError("Loop dispatch changed")
        # Keep identical hidden states and BF16 checkpoint values for this single-variable control.
        a = model.lm_head(x).float()
        b = torch.nn.functional.linear(x.float(), model.lm_head.weight.float())
        if a.shape != (len(ids), 200058) or not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError("Unpadded logits required")
        return [model.logit_softcap(v) for v in (a, b)]

    for case in read("configs/oracle.example.json")["cases"]:
        ids = case["token_ids"]
        scores = logits(ids)
        next_scores = {}
        for arm, name in enumerate(("bf16", "fp32")):
            first = int(scores[arm][-1].argmax())
            greedy = [first]
            if first != 200006:
                if first not in next_scores:
                    next_scores[first] = logits(ids + [first])
                greedy.append(int(next_scores[first][arm][-1].argmax()))
            pairs = [oracle.score_logits(row.tolist(), t) for row, t in zip(scores[arm][:-1], ids[1:], strict=True)]
            row = dict(**case, diagnostic=True, independent=False, head=name, source=source,
                       target_logprobs=[p[0] for p in pairs], top=[p[1] for p in pairs], greedy_token_ids=greedy,
                       final_top=oracle.score_logits(scores[arm][-1].tolist(), first)[1])
            save(output / (case["id"] + "-" + name + ".json"), row)
            print(case["id"], name, row["target_logprobs"], greedy, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--renderer", type=Path, required=True)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if sha(args.checkpoint / "tokenizer.json") != oracle.recipe()["tokenizer_sha256"]:
        raise ValueError("Wrong tokenizer")
    render(args.checkpoint, args.renderer)
    if args.output:
        compare(args.checkpoint, args.output)
