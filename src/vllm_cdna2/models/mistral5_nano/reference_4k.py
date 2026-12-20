"""Generate independent 64-decision TP1 reference cases on the pinned CPU runtime."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from pathlib import Path
from threading import Lock

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, compare, require
from vllm_cdna2.models.mistral5_nano.nano_transfer import PLAN_SHA256, check_plan

ORIGINAL = "eca24800b63b0af3372cf8626158bb222d90caf23e4f44354ab56a6fc11e5239"
DECISIONS = 64


def original(path, plan):
    require(sha(path) == ORIGINAL, "Expected sealed eight-decision reference")
    data = read(path)
    require(
        data["plan"] == PLAN_SHA256
        and data["prompts"] == digest(CASES)
        and data["revision"] == plan["revision"]
        and not data["device_execution"]
        and data["status"] == "complete",
        "Wrong CPU reference",
    )
    compare(data["cases"], data["cases"])
    return data["cases"]


def prefix(row):
    return dict(
        tokens=row["tokens"][:8],
        scores=row["scores"][:8],
        finish="stop" if 2 in row["tokens"][:8] else "length",
    )


def generate(args):
    import torch
    from safetensors import safe_open

    from vllm_cdna2.models.mistral5 import mistral5_target as target
    from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
    from vllm_cdna2.models.mistral5.mistral5_probe import sub
    from vllm_cdna2.models.mistral5_nano import layout
    from vllm_cdna2.models.mistral5_nano.guest_cpu import verify_files

    require(
        not torch.cuda.is_available()
        and torch.__version__ == "2.13.0+rocm10.1.0"
        and "BLAS_INFO=open," in torch.__config__.show()
        and torch.backends.cpu.get_cpu_capability() == "AVX2",
        "Expected isolated pinned AVX2 CPU",
    )
    torch.set_num_threads(1 if args.workers > 1 else 4)
    source = sha(__file__)
    lock = Lock()
    model = args.model
    plan = check_plan(args.plan.read_bytes(), (model / "config.json").read_bytes())
    baseline = original(args.reference, plan)
    stamps = verify_files(args, plan)
    index = read(model / "consolidated.safetensors.index.json")["weight_map"]
    require(len(set(index.values())) == 4 and set(index.values()) <= set(plan["files"]), "Bad index")
    core, experts = target.text_plan(index)
    cfg = layout.config()
    args.out.mkdir(parents=True)
    print("Verified checkpoint and original", flush=True)

    class Bank:
        def get(self, *groups):
            with lock:
                return {k: files[index[k]].get_tensor(k) for group in groups for k in group}

        def selected(self, layer, ids):
            return sub(self.get(*(experts[layer, i] for i in sorted(set(ids)))), f"layers.{layer}.")

    with ExitStack() as stack, torch.inference_mode():
        files = {
            f: stack.enter_context(safe_open(str(model / f), framework="pt", device="cpu", backend="mmap"))
            for f in set(index.values())
        }
        bank = Bank()
        bank.core = core
        weights = bank.get(["tok_embeddings.weight", "output.weight"])
        require(len(core) + sum(map(len, experts.values())) + len(weights) == 58504, "Incomplete target")
        capacity = max(len(ids) for _, ids in CASES.values()) + DECISIONS
        shared = target.TextTarget(cfg, weights, bank, capacity)
        if args.workers > 1:
            # Cache the same immutable FP32 projection tiles as the serial CPU differential.
            from vllm_cdna2.models.mistral5 import mistral5_fast as fast
            from vllm_cdna2.models.mistral5_nano.parity import Decoded

            for _, _, _, values, _ in shared.layers:
                for key, w in values.items():
                    if isinstance(w, fast.MXLinear):
                        cached = Decoded(w.raw, w.codes, w.variant)
                        object.__setattr__(cached, "cached", tuple(w.tiles()))
                        values[key] = cached
        print("Prepared independent target", flush=True)

        @torch.inference_mode()
        def complete(name):
            engine = copy(shared)
            engine.layers = [layer.copy() for layer in shared.layers]
            for layer in engine.layers:
                layer[4] = target.SparseHistory(capacity, cfg["dsa"]) if layer[1] == "*" else None
            for token in CASES[name][1]:
                hidden = engine.step(token)
            print(name, "prefill complete", flush=True)
            tokens, scores = [], []
            for i in range(DECISIONS):
                logits = vocab.logits(hidden, weights["output.weight"]).float().flatten()
                require(len(logits) == 262144 and torch.isfinite(logits).all(), "Invalid CPU logits")
                token = int(logits.argmax())
                tokens.append(token)
                scores.append(float(logits.log_softmax(0)[token]))
                if len(tokens) % 8 == 0 or token == 2:
                    print(name, len(tokens), digest(tokens), flush=True)
                if token == 2 or i + 1 == DECISIONS:
                    break
                hidden = engine.step(token)
            row = dict(tokens=tokens, scores=scores, finish="stop" if token == 2 else "length")
            save(args.out / f"{name}.json", row)
            return name, row

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = dict(pool.map(complete, ("english", "code", "json", "french", "maths")))
    errors = compare({k: prefix(v) for k, v in rows.items()}, baseline)
    from vllm_cdna2.models.mistral5_nano.nano_full import inventory

    require(stamps == inventory(model, plan, verify=False), "Changed checkpoint")
    save(
        args.out / "reference.json",
        dict(
            original=ORIGINAL,
            plan=PLAN_SHA256,
            prompts=digest(CASES),
            revision=plan["revision"],
            cases=rows,
            prefix_errors=errors,
            cap=DECISIONS,
            device_execution=False,
            torch=torch.__version__,
            source=source,
            workers=args.workers,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "plan", "reference", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--ntfs", type=Path, help="Local guest_cpu checkpoint identity receipt")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    generate(parser.parse_args())
