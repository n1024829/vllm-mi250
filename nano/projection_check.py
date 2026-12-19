"""Check the real Nano BOS key projection and first recurrent block on CPU."""
import argparse
from contextlib import ExitStack
import math
from pathlib import Path

from safetensors import safe_open
import torch

from cdna2 import mistral5_cpu as cpu, mistral5_target as target
from cdna2.io import read, save, sha
from cdna2.mistral5_probe import fingerprint
from cdna2_nano import layout, model, weights
from parity import pools, prepared
from scripts.mi210.nano_full import require
from scripts.mi210.nano_transfer import check_plan


def run(root, plan, out):
    require(not torch.cuda.is_available() and not out.exists(), "CPU and fresh output required")
    torch.set_num_threads(4)
    manifest = check_plan(plan.read_bytes(), (root/"config.json").read_bytes())
    path = root/"consolidated.safetensors.index.json"
    require(sha(path) == manifest["files"][path.name]["sha256"], "Changed index")
    index = read(path)["weight_map"]
    core, _ = target.text_plan(index)
    with ExitStack() as stack, torch.inference_mode():
        # Input shards must come from the previously verified full checkpoint.
        files = {}
        def get(k):
            name = index[k]
            require(name in manifest["files"] and (root/name).stat().st_size == manifest["files"][name]["size"],
                    "Wrong shard")
            if name not in files:
                files[name] = stack.enter_context(safe_open(str(root/name), framework="pt", device="cpu",
                                                            backend="pread"))
            if k == "tok_embeddings.weight":
                return files[name].get_slice(k)[1:2]
            return files[name].get_tensor(k)
        bank = weights.Bank("cpu", 0, 1, False)
        bank.serial_projections = True
        prefix = "layers.0."
        bank.values = prepared({k:get(k) for k in core if k.startswith(prefix)})
        streams = get("tok_embeddings.weight").view(1,1,-1).repeat(1,3,1)
        x = cpu.wide_read(streams, bank[prefix+"attention_connection.reader.read_logit"],
                          bank[prefix+"attention_norm.weight"], layout.config()["norm_eps"])
        key = prefix+"attention.wk"
        matrix = get(key+".weight")
        # Each product of two finite BF16 numbers in this row fits in FP32.
        exact = math.fsum((matrix[8635].float()*x[0].float()).tolist())
        rounded = float(torch.tensor(exact, dtype=cpu.BF))
        result = dict(torch=torch.__version__, cpu=torch.backends.cpu.get_cpu_capability(), source=sha(__file__),
                      device_execution=False, input=fingerprint(x), row=8635, exact=exact, rounded=rounded)
        for label in ("default", "precise"):
            bank.precise_bf16 = label == "precise"
            value = bank.linear(x, key)
            cache, meta = pools("M", 0, 1, None)
            y = model.block(bank, prefix, "M", False, streams, cache, meta, lambda a: a)
            result[label] = dict(key_row=float(value[0,8635]), keys=fingerprint(value), residual=fingerprint(y[0]))
        save(out, result)
        require(result["precise"]["key_row"] == rounded, "Changed BF16 rounding")
        print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "plan", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
