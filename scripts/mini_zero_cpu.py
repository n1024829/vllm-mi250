"""Offline greedy Mini test for zero thinking budgets. Export counts and hashes only."""
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from cdna2 import serve
from cdna2.dflash_cpu import CPUProjection
from cdna2.io import digest, read, save, sha
from cdna2.mini_frames import END, EOS, MODEL, THINK
from inkling_helpers import mini_probe
from scripts.dspark_pair import require
from scripts.dspark_trajectories import PackedCPU
from scripts.mi210.held_out import correct
from scripts.mi210.long_cache import answer
from scripts.mini_cpu_target import load_target
from scripts.mini_reasoning import LEVEL, reference

ARMS = ("baseline", "direct", "no-reopen")


def generate(model, prompt, cap, arm):
    """Simulate native zero-budget END forcing and two possible THINK masks."""
    require(arm in ARMS, "Unknown mask")
    cache = None
    output, interventions = [], []
    while len(output) < cap:
        inputs = output[-1:] if output else prompt
        step = model.model.language_model(input_ids=torch.tensor([inputs]), cache=cache, use_cache=True)
        cache = step.cache
        scores = model.logit_softcap(model.lm_head(step.last_hidden_state[0, -1]).float())
        require(cache is not None and scores.ndim == 1 and scores.isfinite().all(), "Bad CPU step")
        if output[-1:] == [THINK]:
            token = END
        else:
            if arm == "direct" or (arm == "no-reopen" and THINK in output):
                if int(scores.argmax()) == THINK:
                    interventions.append(len(output))
                scores[THINK] = -torch.inf
            token = int(scores.argmax())
        output.append(token)
        if token == EOS:
            break
        if len(output) % 32 == 0:
            print(len(output), "tokens", flush=True)
    return output, interventions


def measure(tokenizer, key, body, prompt, arm, ids, interventions, expected):
    require(0 < len(ids) <= body["max_tokens"] and (ids[-1] == EOS or len(ids) == body["max_tokens"]),
            "Unexpected stop")
    choice = dict(token_ids=ids, finish_reason="stop" if ids[-1] == EOS else "length")
    text, frame = answer(tokenizer, choice)
    complete = bool(text) and frame["reasoning_count"] == 0
    return dict(case=key, arm=arm, request_sha256=digest(body), prompt_sha256=digest(prompt),
                max_tokens=body["max_tokens"], generated=len(ids), generated_sha256=digest(ids),
                finish=choice["finish_reason"], mask_changes=interventions,
                empty_loop=ids == ([MODEL, THINK, END] * ((len(ids)+2)//3))[:len(ids)],
                thinking_blocks=frame["thinking_blocks"], reasoning_tokens=frame["reasoning_count"],
                first_text=frame["first_text"], finished_text_chars=len(text), raw_calls=frame["raw_calls"],
                malformed=frame["malformed"], complete=complete,
                content_match=correct(text, expected) if complete else None)


@torch.inference_mode()
def run(args):
    require(not args.output.exists() and 1 <= args.threads <= 16, "Choose a fresh output and 1-16 threads")
    torch.set_num_threads(args.threads)
    projection = PackedCPU(args.library, args.threads) if args.library else CPUProjection()
    model, _, config = load_target(args.checkpoint, projection, args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    require(tokenizer.eos_token_id == EOS, "Wrong tokenizer")
    config.update(library=sha(args.library) if args.library else None, script=sha(__file__))
    report = dict(diagnostic=True, source="cpu", config=config, arms=args.arms, rows=[])
    expected = read(serve.DATA / "prompts.json")["screening"][5]["json"]
    for arm in args.arms:
        for key, body in mini_probe.budget_requests():
            if body["thinking_token_budget"] != 0:
                continue
            lock = mini_probe.LOCKS[key + "/original"]
            prompt = reference(tokenizer, body, LEVEL[body["reasoning_effort"]])
            original = {k: v for k, v in body.items() if k != "thinking_token_budget"}
            require(digest(original) == lock["request"] and digest(prompt) == lock["prompt"] and len(prompt) == lock["count"]
                    and body["max_tokens"] == lock["budget"], "Locked prompt changed")
            print(key, arm, flush=True)
            ids, changes = generate(model, prompt, body["max_tokens"], arm)
            row = measure(tokenizer, key, body, prompt, arm, ids, changes,
                          "He" if key == "tool/none" else expected)
            report["rows"].append(row)
            save(args.output, report)
            print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
