"""Separate changes to routing arithmetic from changes to the residual feeding it."""

import argparse
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors import safe_open

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5.mistral5_probe import fingerprint
from vllm_cdna2.models.mistral5_nano import layout, model, stable, weights
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require
from vllm_cdna2.models.mistral5_nano.nano_transfer import check_plan
from vllm_cdna2.models.mistral5_nano.parity import ExpertRows, pools, prepared


def evaluate(x, w, bias):
    require(x.shape[0] == 1, "One request row required")
    logits = F.linear(x.float(), w.float())
    wide = F.linear(x.double(), w.double()).float()
    native_keys = logits.sigmoid() + bias.float()
    wide_keys = wide.double().sigmoid().float() + bias.float()
    normal_gains, normal_ids = model.route(logits, bias)
    wide_gains, wide_ids = stable.route(x, w, bias)
    ranks = []
    for keys, ids in ((native_keys, normal_ids), (wide_keys, wide_ids)):
        order = keys[0].argsort(descending=True, stable=True)
        require(torch.equal(order[:10], ids[0]), "Invalid routing arithmetic")
        ranks.append(
            dict(
                ids=ids[0].tolist(), runner=int(order[10]), gap=float(keys[0, order[9]] - keys[0, order[10]])
            )
        )
    return dict(
        native=ranks[0],
        wide=ranks[1],
        max_key_delta=float((native_keys - wide_keys).abs().max()),
        max_gain_delta=float((normal_gains - wide_gains).abs().max())
        if torch.equal(normal_ids, wide_ids)
        else None,
    )


@torch.inference_mode()
def run(args):
    require(not torch.cuda.is_available() and not args.out.exists(), "Fresh CPU audit required")
    torch.set_num_threads(1)
    root = args.model
    plan = check_plan(args.plan.read_bytes(), (root / "config.json").read_bytes())
    path = root / "consolidated.safetensors.index.json"
    require(
        sha(path) == plan["files"][path.name]["sha256"] and sha(args.reference) == args.sha256, "Wrong inputs"
    )
    index = read(path)["weight_map"]
    core, experts = target.text_plan(index)
    expected = read(args.reference)["cases"]
    original = model.routed
    results = {}
    with ExitStack() as stack:
        files = {
            f: stack.enter_context(safe_open(str(root / f), framework="pt", device="cpu", backend="mmap"))
            for f in set(index.values())
        }

        @lru_cache(maxsize=2048)
        def fetch(k):
            return files[index[k]].get_tensor(k)

        streams = {}
        for name, decision in (("maths", 4), ("json", 8)):
            ids = CASES[name][1] + expected[name]["tokens"][: decision - 1]
            x = fetch("tok_embeddings.weight")[ids][:, None, :].repeat(1, 3, 1)
            streams[name] = dict(native=x, wide=x)
        for i, kind, moe in layout.layers():
            if i > 9:
                break
            fetch.cache_clear()
            prefix = f"layers.{i}."
            values = prepared({k: fetch(k) for k in core if k.startswith(prefix)})
            if moe:
                for k in experts[i, 0]:
                    key, _ = weights.unpack_key(k)
                    values[key] = ExpertRows(fetch, key)
            controls = {
                label: read(path / f"layer-{i:02}.json")
                for label, path in (("native", args.native), ("wide", args.wide))
            }
            for name, modes in streams.items():
                captured = {}
                for mode, x in modes.items():
                    recorded = controls[mode][name]["trace"]
                    hashes = [h for step in recorded for h in step["residual"]]
                    routes = [r for step in recorded for r in step["routes"]]

                    def record(bank, p, shortcut, reduce):
                        output, ids = original(bank, p, shortcut, reduce)
                        require(ids[0].tolist() == routes[len(captured[mode])], "Different expert IDs")
                        captured[mode].append(shortcut)
                        return output, ids

                    captured[mode] = []
                    bank = weights.Bank("cpu", 0, 1, False)
                    bank.values = values
                    bank.serial_projections = True
                    bank.stable_cpu = bank.precise_bf16 = mode == "wide"
                    cache, outputs = None, []
                    with patch.object(model, "routed", record):
                        for j, row in enumerate(x.split(1)):
                            cache, meta = pools(kind, j, j + 1, cache)
                            y = model.block(bank, prefix, kind, moe, row, cache, meta, lambda v: v)
                            require(
                                fingerprint(y[0]) == hashes[j], f"Different {mode} residual {name}/{i}/{j}"
                            )
                            outputs.append(y)
                    modes[mode] = torch.cat(outputs)
                if moe:
                    rows = []
                    for a, b in zip(captured["native"], captured["wide"], strict=True):
                        args_route = values[prefix + "gate.weight"], values[prefix + "router_biases"]
                        rows.append(
                            dict(
                                input_words=int((a != b).sum()),
                                native_input=evaluate(a, *args_route),
                                wide_input=evaluate(b, *args_route),
                            )
                        )
                    results.setdefault(str(i), {})[name] = rows
            print(i, flush=True)
    save(
        args.out,
        dict(
            cpu_only=True,
            torch=torch.__version__,
            source=sha(__file__),
            reference=args.sha256,
            layers=results,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "plan", "reference", "native", "wide", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--sha256", required=True)
    run(cli.parse_args())
