"""Explicit offline CPU capture and depth-one replay of the locked Nano histories."""

import argparse
from pathlib import Path

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano import reference_4k
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, compare, require
from vllm_cdna2.models.mistral5_nano.nano_transfer import PLAN_SHA256
from vllm_cdna2.models.mistral5_nano.qualification import check_reference

EXTENDED = "da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317"


def locked(kit):
    plan = kit / "nano-plan.json"
    reference = kit / "reference.json"
    require(sha(plan) == PLAN_SHA256 and sha(reference) == EXTENDED, "Changed replay inputs")
    spec = read(plan)
    original = reference_4k.original(kit / "original.json", spec)
    return spec["revision"], check_reference(original, read(reference), spec)


def capture(model, kit, out):
    """Run in a dedicated process. Keep the source-hashed oracle byte-for-byte intact."""
    from unittest.mock import patch

    import torch
    from safetensors.torch import save_file

    from vllm_cdna2.models.mistral5 import mistral5_target as target

    revision, cases = locked(kit)
    traces = {}

    class RecordingTarget(target.TextTarget):
        def step(self, token):
            row = super().step(token)
            traces.setdefault(self, []).append((token, row.clone()))
            return row

    args = argparse.Namespace(
        model=model,
        plan=kit / "nano-plan.json",
        reference=kit / "original.json",
        out=out,
        workers=5,
        ntfs=None,
    )
    # Each worker gets its own shallow copy of the shared engine.
    with patch.object(target, "TextTarget", RecordingTarget):
        reference_4k.generate(args)
    observed = read(out / "reference.json")["cases"]
    errors = compare(observed, cases, cap=reference_4k.DECISIONS)
    states = {}
    for trace in traces.values():
        ids, rows = zip(*trace, strict=True)
        (name,) = [k for k, (_, prompt) in CASES.items() if list(ids) == prompt + cases[k]["tokens"][:-1]]
        states[name] = torch.cat(rows)
    require(len(traces) == len(states) == len(CASES), "Incomplete input histories")
    path = out / "hidden.safetensors"
    save_file(states, str(path))
    save(
        out / "capture.json",
        dict(
            plan=PLAN_SHA256,
            revision=revision,
            reference=EXTENDED,
            cases=digest(cases),
            hidden=sha(path),
            errors=errors,
            cpu_only=True,
        ),
    )


def summarize(result, prompt_length, continuation):
    """Account only for visited full windows, excluding seed and terminal singleton."""
    events = result["events"]
    emitted = [continuation[0]]
    accepted = 0
    for event in events:
        pos = len(emitted)
        target = continuation[pos : pos + 2]
        require(
            event["position"] == prompt_length + pos - 1
            and len(event["proposed"]) == 1
            and len(target) == 2
            and event["target"] == target,
            "Misaligned depth-one window",
        )
        hit = event["proposed"][0] == target[0]
        require(
            event["accepted"] == hit
            and event["bonus"] == hit
            and list(event["emitted"]) == target[: 1 + hit],
            "Bad verification decision",
        )
        emitted.extend(event["emitted"])
        accepted += hit
    tail = continuation[len(emitted) :]
    require(
        events and len(tail) <= 1 and emitted + tail == result["emitted"] == continuation,
        "Incomplete greedy reconstruction",
    )
    rounds = len(events)
    return dict(
        proposed=rounds,
        accepted=accepted,
        corrections=rounds - accepted,
        bonuses=accepted,
        seed=1,
        tail=len(tail),
        emitted=len(emitted) - 1,
        emitted_per_round=(len(emitted) - 1) / rounds,
        break_even=1 + accepted / rounds,
    )


def score_rows(states, prompt_length, count, matrix):
    import torch

    from vllm_cdna2.models.mistral5.mistral5_vocab import logits

    require(
        states.shape == (prompt_length + count - 1, matrix.size(1))
        and states.dtype == torch.bfloat16
        and torch.isfinite(states).all(),
        "Invalid hidden rows",
    )
    tokens, scores = [], []
    for h in states[prompt_length - 1 :].split(1):
        values = logits(h, matrix).flatten()
        token = int(values.argmax())
        tokens.append(token)
        scores.append(float(values.log_softmax(0)[token]))
    return dict(tokens=tokens, scores=scores, finish="stop" if tokens[-1] == 2 else "length")


def audit_native(tokens, states, events, bank, ready, cfg):
    """Rebuild the contiguous control from target pairs and check the paged native draft."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from vllm_cdna2.models.mistral5 import mistral5_draft as draft
    from vllm_cdna2.models.mistral5.mistral5_vocab import greedy
    from vllm_cdna2.models.mistral5_nano import model, sparse

    # One private page. Poison all unused storage, including the row after a miss.
    size = (len(states) + 15) // 16 * 16
    pages = sparse.Paged(torch.full((2, size, sparse.page_bytes(True)), 255, dtype=torch.uint8), True)
    positions = {e["position"]: e for e in events}
    history = None
    checked = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        for j, token in enumerate(tokens[1:-1]):
            # Target h[j] and token[j+1] predict token[j+2]. No draft state is committed.
            h = states[j : j + 1]
            step, (_, control, history) = draft.optimized_step(
                (token, h, history), ready, cfg, pool, head=lambda *_: None
            )
            batch = sparse.Batch(
                torch.tensor([[1]], dtype=torch.int32),
                torch.tensor([size + j]),
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([j + 1], dtype=torch.int32),
                j + 1,
            )
            embedding = ready["tok_embeddings.weight"][token : token + 1]
            native, routes = model.draft_step(bank, embedding, h, pages, batch, lambda x: x)
            require(
                torch.equal(native, control)
                and torch.equal(routes, step[-1])
                and torch.equal(pages.kv[1, : j + 1].view(torch.bfloat16), history),
                f"Native draft state mismatch at {j}",
            )
            event = positions.get(j + 1)
            if event is not None:
                require(
                    [greedy(native, ready["output.weight"])] == event["proposed"],
                    f"Native proposal mismatch at {j}",
                )
                checked += 1
    require(checked == len(events), "Missing native proposals")
    return len(tokens) - 2


def run(root, kit, source, out):
    import torch
    from safetensors.torch import load_file

    from vllm_cdna2.models.mistral5 import mistral5_fast as fast
    from vllm_cdna2.models.mistral5 import mistral5_spec as spec
    from vllm_cdna2.models.mistral5 import mistral5_store as store
    from vllm_cdna2.models.mistral5_nano.weights import Bank

    require(
        not out.exists()
        and not torch.cuda.is_available()
        and torch.__version__ == "2.13.0+rocm10.1.0"
        and torch.backends.cpu.get_cpu_capability() == "AVX2"
        and "BLAS_INFO=open," in torch.__config__.show(),
        "Expected fresh output and pinned CPU",
    )
    torch.set_num_threads(2)
    revision, cases = locked(kit)
    receipt = read(source / "capture.json")
    path = source / "hidden.safetensors"
    require(
        receipt["hidden"] == sha(path)
        and receipt["cpu_only"] is True
        and receipt["plan"] == PLAN_SHA256
        and receipt["revision"] == revision
        and receipt["reference"] == EXTENDED
        and receipt["cases"] == digest(cases),
        "Changed trace",
    )
    hidden = load_file(str(path))
    require(set(hidden) == set(CASES), "Missing target rows")
    with torch.inference_mode():
        cfg, tensors, manifest = store.load(root, "nano")
        require(manifest["revision"] == revision, "Different draft revision")
        bank = Bank("cpu", 0, 1, True)
        bank.load(tensors.items())
        ready = fast.prepare(tensors)
        matrix = ready["output.weight"] = tensors["output.weight"].float()
        require(matrix.shape == (262144, 3072), "Incomplete vocabulary")
        print("Verified draft", flush=True)
        observed = {
            k: score_rows(hidden[k], len(p), len(cases[k]["tokens"]), matrix) for k, (_, p) in CASES.items()
        }
        errors = compare(observed, cases, cap=reference_4k.DECISIONS)
        print("Aligned target", errors, flush=True)
        results = {}
        for name, (_, prompt) in CASES.items():
            continuation = cases[name]["tokens"]
            tokens = prompt + continuation
            result = spec.replay(tokens, hidden[name], len(prompt), ready, cfg, depth=1)
            counts = summarize(result, len(prompt), continuation)
            pairs = audit_native(tokens, hidden[name], result["events"], bank, ready, cfg)
            results[name] = dict(counts=counts, pairs=pairs, replay=result)
            print(name, pairs, counts, flush=True)
    save(
        out,
        dict(
            cpu_only=True,
            device_execution=False,
            depth=1,
            source=sha(__file__),
            capture=receipt,
            draft=digest(manifest),
            torch=torch.__version__,
            errors=errors,
            results=results,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    for func, keys in ((capture, ("model", "kit", "out")), (run, ("root", "kit", "source", "out"))):
        parser = modes.add_parser(func.__name__)
        parser.set_defaults(func=func)
        for key in keys:
            parser.add_argument(key, type=Path)
    args = vars(cli.parse_args())
    args.pop("func")(**args)
