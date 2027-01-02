"""Offline five-shot Nano GSM8K control. Keep dataset and token receipts private."""

import argparse
import ast
import json
import os
import re
from importlib.metadata import version
from math import sqrt
from pathlib import Path

from vllm_cdna2.io import digest, read, rows, save, sha
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano.nano_full import require

TRAIN = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
TEST = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
COUNT = 1319
CONTEXT = 4096
UPSTREAM = 16384
CAP = 3072
SAMPLING = dict(max_tokens=CAP, temperature=1.0, top_p=0.95, seed=42, ignore_eos=False)


INVENTORY = "0536ceafe24d0d409805163bf861f1ed41beda9473578caa62173fcb77332428"
HIGH = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3]


CHECKPOINT = "734979ee6f2e51b194a223139ce58b00f7a6dde2"


def extract(text):
    """Match vLLM GSM8K's last digit run, including its sign and decimal limitations."""
    runs = re.findall(r"\d+", text.replace(",", ""))
    if runs:
        try:
            return ast.literal_eval(runs[-1])
        except SyntaxError:
            pass
    return None


def questions(data):
    require(sha(data / "train.jsonl") == TRAIN and sha(data / "test.jsonl") == TEST, "Changed dataset")
    train, test = rows(data / "train.jsonl"), rows(data / "test.jsonl")
    require((len(train), len(test)) == (7473, COUNT), "Incomplete dataset")
    shots = "".join(f"Question: {x['question']}\nAnswer: {x['answer']}\n\n" for x in train[:5])
    for row in test:
        label = extract(row["answer"])
        require(label is not None, "Missing reference")
        yield shots + f"Question: {row['question']}\nAnswer:", label


def protocol():
    return dict(inventory=INVENTORY, target="ordered-4k", sampling=SAMPLING, script=sha(__file__))


def render(tokenizer, text):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, reasoning_effort="high"
    )
    require(ids[: len(HIGH)] == HIGH and ids[-1] == 4, "Missing high-effort frame")
    require(len(ids) + CAP <= CONTEXT, "Local budget exceeded")
    return ids


def inventory(data, tokenizer):
    q.check_tokenizer(tokenizer)
    cases = [(render(tokenizer, text), label) for text, label in questions(data)]
    require(len(cases) == COUNT and digest(cases) == INVENTORY, "Changed prompt or label inventory")
    lengths = [len(ids) for ids, _ in cases]
    return cases, dict(
        inventory=digest(cases),
        count=len(cases),
        shortest=min(lengths),
        longest=max(lengths),
        prompt_tokens=sum(lengths),
        upstream_over_budget=sum(n + UPSTREAM > CONTEXT for n in lengths),
        local_over_budget=sum(n + CAP > CONTEXT for n in lengths),
    )


def validate(tokens, finish):
    require(
        isinstance(tokens, list)
        and 0 < len(tokens) <= CAP
        and all(type(t) is int and 0 <= t < 262144 for t in tokens)
        and 2 not in tokens[:-1],
        "Invalid completion",
    )
    if tokens[-1] == 2:
        require(finish == "stop", "Missing natural stop")
    else:
        require(finish == "length" and len(tokens) == CAP, "Unexplained stop")


def answers(tokenizer, tokens, finish):
    """Truncation is always a miss. Never promote reasoning digits to a visible answer."""
    validate(tokens, finish)
    if finish == "length":
        return None, None
    body = tokens[:-1]
    markers = [t for t in body if t < 1000]
    if not markers and body:
        value = extract(tokenizer.decode(body, skip_special_tokens=False))
        return value, value
    if markers == [34, 35] and body[0] == 34 and 1 < body.index(35) < len(body) - 1:
        body = body[body.index(35) + 1 :]
        return None, extract(tokenizer.decode(body, skip_special_tokens=False))
    return None, None


def interval(correct, total):
    """Wilson 95% score interval for the observed proportion."""
    z = 1.959963984540054
    centre = correct + z * z / 2
    delta = z * sqrt(correct * (1 - correct / total) + z * z / 4)
    return [max(0.0, (centre - delta) / (total + z * z)), min(1.0, (centre + delta) / (total + z * z))]


def checked_rows(cases, batch):
    require(batch["protocol"] == protocol() and batch["rows"], "Wrong protocol or empty batch")
    require(
        isinstance(batch["job"], str)
        and re.fullmatch(r"[1-9][0-9]*", batch["job"])
        and batch["checkpoint"] == CHECKPOINT
        and type(batch["peak_bytes"]) is int
        and batch["peak_bytes"] > 0
        and len(batch["controls"]) == 2
        and all(type(gap) in (float, int) and 0 <= gap <= nf.ATOL for gap in batch["controls"])
        and digest(batch["rows"]) == batch["rows_sha256"],
        "Invalid target receipt",
    )
    for row in batch["rows"]:
        i = row["index"]
        require(type(i) is int and 0 <= i < len(cases), "Unknown index")
        require(row["prompt"] == digest(cases[i][0]), "Changed prompt")
        yield row


def verify_range(cases, batch, start, end, job):
    """Check a single capture without decoding or grading any answer."""
    require(0 <= start < end <= len(cases) == COUNT, "Invalid range")
    require(batch["job"] == job, "Wrong job")
    require(len(batch["rows"]) == end - start, "Incomplete range")
    for i, row in enumerate(checked_rows(cases, batch), start):
        require(row["index"] == i, "Wrong question order")
        validate(row["tokens"], row["finish"])
    return dict(job=job, start=start, end=end, rows_sha256=batch["rows_sha256"])


def summarize(tokenizer, cases, batches):
    seen = set()
    correct = [0, 0]
    invalid = [0, 0]
    truncated = 0
    for batch in batches:
        for row in checked_rows(cases, batch):
            i = row["index"]
            require(i not in seen, "Duplicate index")
            seen.add(i)
            _, label = cases[i]
            values = answers(tokenizer, row["tokens"], row["finish"])
            if row["finish"] == "length":
                truncated += 1
            else:
                for j, value in enumerate(values):
                    correct[j] += value == label
                    invalid[j] += value is None
    total = len(cases)
    require(total == COUNT and len(seen) == total, "Incomplete coverage")
    result = dict(total=total, truncated=truncated, natural=total - truncated, over_budget=0)
    for j, view in enumerate(("raw", "visible")):
        result[view] = dict(
            correct=correct[j],
            invalid=invalid[j],
            accuracy=correct[j] / total,
            wilson95=interval(correct[j], total),
        )
    return result


def capture(data, model, kit, start, end):
    """Run a contiguous range in a fresh installed, single-process qualification worker."""
    require(0 <= start < end <= COUNT, "Invalid range")
    job = os.environ["SLURM_JOB_ID"]
    require(job.isdecimal() and os.environ["SLURM_JOB_PARTITION"] == "MI210", "Expected MI210 job")

    import torch
    from vllm import LLM, SamplingParams
    from vllm.plugins import load_general_plugins

    from vllm_cdna2.models.mistral5_nano import qualification_worker as worker
    from vllm_cdna2.models.mistral5_nano.integration import CDNA2NanoForCausalLM

    worker.check_environment(torch)
    q.check_mount(model)
    baseline, _, identity = q.inputs(kit, model, verify=True)
    load_general_plugins()
    llm = LLM(**q.settings(model, 0))
    engine = llm.llm_engine
    (target,) = llm.apply_model(lambda m: m)
    require(
        isinstance(target, CDNA2NanoForCausalLM)
        and target.model.ordered is not None
        and target.model.serial_projections
        and target.tp == 1
        and engine.vllm_config.speculative_config is None,
        "Expected ordered TP1 target only",
    )
    cases, _ = inventory(data, llm.get_tokenizer())

    def reset():
        require(nf.clear_state(engine, target) == 72, "Unexpected cache count")

    def control(tag):
        reset()
        check = nf.generate(engine, nf.CASES["english"][1], tag, worker.sampling(nf.CAP))
        return nf.compare_case("english", check, baseline["english"])

    before = control("before")
    records = []
    for index in range(start, end):
        reset()
        prompt, _ = cases[index]
        (response,) = llm.generate(
            [{"prompt_token_ids": prompt.copy()}],
            SamplingParams(**SAMPLING, detokenize=False, stop_token_ids=[2]),
            use_tqdm=False,
        )
        require(response.finished and list(response.prompt_token_ids) == prompt, "Changed input")
        (out,) = response.outputs
        tokens = list(out.token_ids)
        validate(tokens, out.finish_reason)
        records.append(dict(index=index, prompt=digest(prompt), tokens=tokens, finish=out.finish_reason))
    after = control("after")
    q.worker_inputs(kit, model, identity)
    return dict(
        protocol=protocol(),
        job=job,
        checkpoint=identity["revision"],
        controls=[before, after],
        peak_bytes=torch.cuda.max_memory_allocated(),
        rows=records,
        rows_sha256=digest(records),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("inventory")
    run = actions.add_parser("capture")
    run.add_argument("model", type=Path)
    run.add_argument("kit", type=Path)
    run.add_argument("start", type=int)
    run.add_argument("end", type=int)
    run.add_argument("output", type=Path)
    verify = actions.add_parser("verify")
    verify.add_argument("job")
    verify.add_argument("start", type=int)
    verify.add_argument("end", type=int)
    verify.add_argument("receipt", type=Path)
    actions.add_parser("score").add_argument("batches", nargs="+", type=Path)
    args = parser.parse_args()
    require(
        version("vllm") == "0.35.0+rocm101"
        and version("transformers") == "5.25.1"
        and version("mistral-common") == "1.13.0",
        "Unexpected tokenizer runtime",
    )
    require(
        sha(q.TOKENIZER / "tekken.json") == "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
        and sha(q.TOKENIZER / "config.json")
        == "22a2a0baf3b99b9c8b0ef4f7f1e60e59a252b39f43e404a2883cc43eb745a3ba",
        "Wrong Nano tokenizer files",
    )
    if args.action == "capture":
        require(not args.output.exists(), "Existing receipt")
        batch = capture(args.data, args.model, args.kit, args.start, args.end)
        save(args.output, batch)
        print(sha(args.output))
        return

    import torch  # noqa: F401
    from vllm.tokenizers.mistral import MistralTokenizer

    tokenizer = MistralTokenizer.from_pretrained(str(q.TOKENIZER))
    cases, report = inventory(args.data, tokenizer)
    if args.action == "verify":
        report["verified"] = verify_range(cases, read(args.receipt), args.start, args.end, args.job)
    elif args.action == "score":
        report["target"] = summarize(tokenizer, cases, (read(path) for path in args.batches))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
