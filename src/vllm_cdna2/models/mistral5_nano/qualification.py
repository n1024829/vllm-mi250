"""Offline admission checks and paired reporting for the Nano 4K run."""

import math
from pathlib import Path
from statistics import median

from vllm_cdna2.io import digest, read, sha
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import reference_4k
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require
from vllm_cdna2.models.mistral5_nano.nano_transfer import PLAN_SHA256, check_plan
from vllm_cdna2.models.mistral5_nano.reference_4k import DECISIONS, ORIGINAL, original, prefix

# Fresh process for each arm. No fallback to an unverified speculator.
ARMS = ("target-1", "mtp-1", "mtp-2", "target-2")
WORK_SECONDS = 85 * 60
TIMED = ("english", "code")
REPEATS = 3
TOKENIZER = Path("/nano-tokenizer")


def settings(model, depth):
    require(type(depth) is int and depth in (0, 1), "Only target or depth one")
    opts = dict(
        model=str(model),
        config_format="hf",
        load_format="mistral",
        tokenizer=str(TOKENIZER),
        tokenizer_mode="mistral",
        skip_tokenizer_init=False,
        trust_remote_code=False,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        enforce_eager=True,
        distributed_executor_backend="uni",
        dtype="bfloat16",
        max_num_seqs=2,
        max_model_len=4096,
        max_num_batched_tokens=512,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.94,
        disable_log_stats=False,
        seed=121818,
        generation_config="vllm",
    )
    if depth:
        opts["speculative_config"] = dict(method="cdna2_nano_mtp", num_speculative_tokens=1)
    return opts


def check_tokenizer(tokenizer):
    require(
        (tokenizer.vocab_size, tokenizer.bos_token_id, tokenizer.eos_token_id) == (262144, 1, 2),
        "Unexpected tokenizer",
    )
    for name, (text, ids) in CASES.items():
        require(tokenizer.encode(text) == ids, "Changed Tekken IDs: " + name)
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2+2?"}], add_generation_prompt=True
    )
    require(
        isinstance(template, list) and template and all(type(t) is int and 0 <= t < 262144 for t in template),
        "Invalid chat tokens",
    )
    return digest(template)


def check_mount(model, folder=TOKENIZER):
    # vLLM re-detects params.json even with model config_format="hf". Only
    # expose the two already verified files in the tokenizer namespace.
    names = {"config.json", "tekken.json"}
    require(
        {p.name for p in folder.iterdir()} == names
        and all((folder / name).samefile(model / name) for name in names),
        "Wrong tokenizer mount",
    )


def check_renderers(model):
    """Exercise vLLM's loader and chat renderer without constructing an engine."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.exceptions import VLLMValidationError
    from vllm.renderers import renderer_from_config
    from vllm.renderers.params import ChatParams

    from vllm_cdna2.models.mistral5_nano import register

    register()
    for depth in (0, 1):
        config = EngineArgs(**settings(model, depth)).create_engine_config()
        require(
            config.num_speculative_tokens == depth and config.model_config.max_model_len == 4096,
            "Changed engine configuration",
        )
        renderer = renderer_from_config(config)
        template = check_tokenizer(renderer.get_tokenizer())
        _, (chat,) = renderer.render_chat(
            [[{"role": "user", "content": "What is 2+2?"}]],
            ChatParams(chat_template_kwargs={"add_generation_prompt": True}),
        )
        require(digest(list(chat["prompt_token_ids"])) == template, "Chat template drift")
        prompts = renderer.render_cmpl([{"prompt": text} for text, _ in CASES.values()])
        require(
            [list(p["prompt_token_ids"]) for p in prompts] == [ids for _, ids in CASES.values()],
            "Completion renderer drift",
        )
        prompt = boundaries()
        params = CompletionRequest(
            model="nano-4k", prompt=prompt, add_special_tokens=False, max_tokens=8, ignore_eos=True
        ).build_tok_params(config.model_config)
        (rendered,) = renderer.render_cmpl([{"prompt_token_ids": prompt.copy()}], params)
        require(list(rendered["prompt_token_ids"]) == prompt, "4K prompt altered")
        try:
            renderer.render_cmpl([{"prompt_token_ids": prompt + [1] * 9}], params)
        except VLLMValidationError as exc:
            require("4096" in str(exc), "Unexpected context limit")
        else:
            raise ValueError("Renderer accepted over-length prompt")


def boundaries():
    # Cross both the sparse selection transition and the 4K request limit.
    ids = CASES["english"][1][1:] + CASES["code"][1][1:] + CASES["french"][1][1:]
    return [1] + (ids * 256)[:4087]


def check_reference(baseline, data, plan):
    require(
        data["plan"] == PLAN_SHA256
        and data["prompts"] == digest(CASES)
        and data["revision"] == plan["revision"]
        and data["original"] == ORIGINAL
        and data["device_execution"] is False
        and data["cap"] == DECISIONS
        and data["source"] == sha(reference_4k.__file__)
        and data["torch"] == "2.13.0+rocm10.1.0",
        "Unexpected extended oracle",
    )
    expected = data["cases"]
    nf.compare(expected, expected, cap=DECISIONS)
    require(
        all(len(expected[name]["tokens"]) == DECISIONS for name in TIMED),
        "Need two complete 64-decision timing references",
    )
    errors = nf.compare({k: prefix(v) for k, v in expected.items()}, baseline)
    require(errors == data["prefix_errors"], "Changed prefix errors")
    return expected


def inputs(kit, model, *, verify):
    plan = check_plan((kit / "nano-plan.json").read_bytes(), (model / "config.json").read_bytes())
    baseline = original(kit / "original.json", plan)
    extended = read(kit / "reference.json")
    expected = check_reference(baseline, extended, plan)
    files = nf.inventory(model, plan, verify=verify)
    return (
        baseline,
        expected,
        dict(
            files=files,
            reference=sha(kit / "reference.json"),
            revision=plan["revision"],
            plan=PLAN_SHA256,
            prompts=digest(CASES),
        ),
    )


def worker_inputs(kit, model, identity):
    """A changed checkpoint or reference invalidates the session, including any retry."""
    try:
        baseline, expected, now = inputs(kit, model, verify=False)
    except ValueError as exc:
        raise RuntimeError("Invalid qualification inputs") from exc
    if now != identity:
        raise RuntimeError("Changed qualification inputs")
    return baseline, expected


def archive_comparison(archive, cases):
    require(archive["plan"] == PLAN_SHA256 and archive["prompts"] == digest(CASES), "Wrong archive")
    matches = {}
    for name in TIMED:
        row = cases[name]
        for mode in ("eager", "graph"):
            trials = [r for r in archive["diagnostic_64"][mode] if r["case"] == name]
            require(
                len(trials) == REPEATS and {r["trial"] for r in trials} == set(range(REPEATS)),
                "Missing archived repeats",
            )
            matches[f"{mode}-{name}"] = all(
                (r["digest"], r["tokens"], r["finish"])
                == (digest(row["tokens"]), len(row["tokens"]), row["finish"])
                for r in trials
            )
    return matches


def first_difference(row, reference):
    for index, (actual, wanted) in enumerate(zip(row["tokens"], reference["tokens"]), 1):
        if actual != wanted:
            return dict(decision=index, field="id", actual=actual, expected=wanted)
        x, y = row["scores"][index - 1], reference["scores"][index - 1]
        if not abs(x - y) <= nf.ATOL:
            return dict(decision=index, field="score", actual=x, expected=y)
    if len(row["tokens"]) != len(reference["tokens"]) or row["finish"] != reference["finish"]:
        return dict(decision=min(len(row["tokens"]), len(reference["tokens"])) + 1, field="stop")
    return None


def check_pair(row, reference):
    require(
        row["tokens"] == reference["tokens"] and row["finish"] == reference["finish"], "Different completion"
    )
    require(
        len(row["scores"]) == len(reference["scores"]) == len(row["tokens"]) > 0
        and all(abs(a - b) <= nf.ATOL for a, b in zip(row["scores"], reference["scores"], strict=True)),
        "Different scores",
    )


def distribution(values):
    require(len(values) == REPEATS and all(math.isfinite(v) and v > 0 for v in values), "Invalid timing")
    return dict(median=median(values), minimum=min(values), maximum=max(values))


def paired(reports):
    require(list(reports) == list(ARMS), "Incomplete launch orders")
    orders = []
    for left, right in (ARMS[:2], ARMS[2:]):
        result = {"order": [left, right], "cases": {}}
        for name in TIMED:
            samples = {}
            signatures = set()
            for arm in (left, right):
                rows = reports[arm]["trials"][name]
                signatures.update((r["digest"], r["finish"], r["length"]) for r in rows)
                samples[arm] = {
                    k: distribution([r[k] for r in rows]) for k in ("ttft", "decode_tps", "elapsed")
                }
            require(len(signatures) == 1, "Unmatched timed work")
            result["cases"][name] = samples
        orders.append(result)
    faster = all(
        next(v for k, v in pair.items() if k.startswith("mtp"))["elapsed"]["median"]
        < next(v for k, v in pair.items() if k.startswith("target"))["elapsed"]["median"]
        for order in orders
        for pair in order["cases"].values()
    )
    return dict(orders=orders, mtp_faster_in_both_orders=faster)


def rollback_gate(windows, *, after=0):
    live = []
    resumes = 0
    for rows in windows.values():
        committed = 1  # prefill decision
        for w in rows:
            # A final partial window can be truncated by the output cap.
            if w["width"] == 2 and (w["committed"] == 2 or w["resumed_after_rejection"]):
                live.append(w)
                if committed >= after and w["resumed_after_rejection"]:
                    resumes += 1
            committed += w["committed"]
    accepted = sum(w["committed"] == 2 for w in live)
    require(
        set(windows) == set(CASES) and accepted and resumes,
        f"Need acceptance and a resumed rejection after {after} decisions",
    )
    return dict(
        accepted=accepted, proposed=len(live), acceptance=accepted / len(live), resumed=resumes, after=after
    )
