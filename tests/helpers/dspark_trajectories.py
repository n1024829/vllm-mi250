"""CPU-only greedy Mini trajectories for paired draft experiments."""
import argparse
import ctypes
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from cdna2 import dspark, hf_reference
from cdna2.dflash_cpu import CPUProjection
from cdna2.io import read, save, sha
from cdna2.models import MINI, ROOT, checkpoint_check, models
from cdna2.numerics import visits
from scripts.dspark_pair import require
from scripts.mi210.native import inputs


class PackedCPU(CPUProjection):
    """Optional AVX2 row kernels. Keep the reference's rounding and outer scales."""

    def __init__(self, library, threads):
        super().__init__()
        self.pool = ThreadPoolExecutor(max_workers=threads)
        self.threads = threads
        self.half_scale = torch.arange(256).byte().view(torch.float8_e4m3fn).float() * 0.5
        self.fn = ctypes.CDLL(str(library.resolve(strict=True))).projection
        self.fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5
        self.fn.restype = None
        self.parity = {}

    def __call__(self, tensors, name, ids, values, maximum, repetitions):
        raw, scale = tensors[name], tensors[name + "_scale"]
        nv = maximum is not None
        values = values.float().contiguous()
        ids = ids.contiguous()
        table = self.half_scale if nv else self.mx
        experts, rows, cols = raw.shape
        n = values.shape[1]
        out = torch.empty(len(ids), rows, dtype=torch.float32)
        require(n % 32 == 0 and cols == n // (2 if nv else 1)
                and scale.shape == (experts, rows, n // (16 if nv else 32))
                and values.shape == (len(ids), n) and ids.ndim == 1 and ids.dtype == torch.int64
                and raw.element_size() == scale.element_size() == 1
                and 0 <= int(ids.min()) <= int(ids.max()) < experts, "Invalid packed rows")
        arrays = (raw, scale, ids, values, table, out)
        require(all(a.is_contiguous() and a.device.type == "cpu" for a in arrays), "Expected dense CPU arrays")
        args = [a.data_ptr() for a in arrays] + [rows, n, int(nv)]
        size = out.numel()
        jobs = [self.pool.submit(self.fn, *args, i*size//self.threads, (i+1)*size//self.threads)
                for i in range(self.threads)]
        for job in jobs:
            job.result()
        if nv:
            factor = maximum.repeat_interleave(repetitions, dim=0) * tensors[name + "_amax"][ids, None]
            out *= factor * (1536 * tensors[name + "_outer_scale_denominator"]).reciprocal()
        result = out.bfloat16()
        key = ("nv-" if nv else "mx-") + name
        if key not in self.parity:
            # Check two actual routed rows for each format and matrix orientation.
            ref = super().__call__(tensors, name, ids[:2], values[:2],
                                   maximum.repeat_interleave(repetitions, dim=0)[:2] if nv else None, 1)
            torch.testing.assert_close(result[:2], ref, atol=1e-3, rtol=0.01)
            self.parity[key] = dict(elements=ref.numel(), unequal=int((result[:2] != ref).sum()))
        return result


class Greedy:
    """Capture the same pre-layer residuals as dspark_cpu.features with a per-response cache."""

    def __init__(self, target):
        self.model = target
        self.text = target.model.language_model
        self.schedule = visits(models()[MINI]["config"]["text_config"])
        self.capture = dspark.profile()["target_layer_ids"]
        self.hooks = [layer.register_forward_pre_hook(self.observe) for layer in self.text.layers]

    def observe(self, layer, args):
        if layer is not self.text.layers[self.schedule[self.index][0]]:
            raise ValueError("Unexpected target visit")
        if self.index in self.capture[:-1]:
            self.taps.append(args[0][0].clone())
        self.index += 1

    def forward(self, ids, cache=None):
        self.taps, self.index = [], 0
        output = self.text(input_ids=torch.tensor([ids]), cache=cache, use_cache=True)
        final = output.last_hidden_state[0]
        require(self.index == self.capture[-1] and len(self.taps) == 3, "Wrong Mini visits")
        logits = self.model.logit_softcap(self.model.lm_head(final).float())
        taps = torch.stack([*self.taps, final], 1)
        require(logits.isfinite().all() and taps.isfinite().all() and output.cache is not None,
                "Invalid target output")
        return taps, logits.argmax(-1).tolist(), output.cache

    def generate(self, name, case, saved):
        start = time.monotonic()
        prompt, cap, eos = case["input_ids"], case["max_tokens"], case["eos"]
        taps, first, cache = self.forward(prompt)
        states, tokens = [taps], [first[-1]]
        print(name, "prefill", round(time.monotonic()-start, 2), "s", flush=True)
        while tokens[-1] != eos and len(tokens) < cap:
            taps, new, cache = self.forward(tokens[-1:], cache)
            tokens.extend(new)
            states.append(taps)
            if len(tokens) % 16 == 0:
                print(name, len(tokens), round(time.monotonic()-start, 2), "s", flush=True)
        states = torch.cat(states)
        require(states.shape == (len(prompt)+len(tokens)-1, 4, 2304), "Off-by-one taps")
        overlap = next((i for i, (a,b) in enumerate(zip(tokens, saved)) if a != b),
                       min(len(tokens), len(saved)))
        return dict(features=states, ids=torch.tensor(tokens)), dict(
            input_length=len(prompt), tokens=len(tokens), saved_prefix_match=overlap,
            saved_prefix_tokens=len(saved), finish="stop" if tokens[-1] == eos else "length")


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    cases = inputs(args.native, ROOT / "configs/dspark-workloads.json")
    dev = {k: v for k,v in cases.items() if not v["held_out"]}
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    early = read(args.early / "prefixes.json")
    require(early["inputs_sha256"] == sha(args.native) and set(early["cases"]) == set(dev),
            "Unexpected archived cases")
    require(not checkpoint_check(args.checkpoint, hash_weights=True), "Target changed")
    hf_reference.check_rounding(torch, "cpu")
    projection = PackedCPU(args.library, args.threads) if args.library else CPUProjection()
    shard, = [f["name"] for f in models()[MINI]["files"] if f["name"].startswith("model-")]
    with safe_open(str(args.checkpoint / shard), framework="pt", device="cpu") as weights:
        model, _, source = hf_reference.load(torch, args.checkpoint, weights, "cpu", cpu_projection=projection)
    require(source == early["target_source"], "Reference source changed")
    target = Greedy(model)
    record = root / "trajectories.json"
    config = dict(target_source=source, inputs_sha256=sha(args.native), threads=args.threads,
                  accelerator=sha(args.library) if args.library else None, torch=torch.__version__,
                  early_sha256=sha(args.early / "prefixes.json"))
    data = read(record) if record.exists() else dict(config=config, cases={})
    require(data["config"] == config and set(data["cases"]) <= dev.keys(), "Resume configuration mismatch")
    for name in sorted(dev, key=lambda k: (dev[k]["max_tokens"], k)):
        path = root / (name + ".safetensors")
        if name in data["cases"]:
            require(sha(path) == data["cases"][name]["features_sha256"], "Saved trajectory changed")
            continue
        prior = args.early / path.name
        require(sha(prior) == early["cases"][name]["features_sha256"], "Invalid earlier prefix")
        saved = load_file(prior)["ids"].tolist()
        tensors, summary = target.generate(name, dev[name], saved)
        save_file(tensors, path)
        data["cases"][name] = dict(summary, features_sha256=sha(path))
        data["projection_checks"] = getattr(projection, "parity", {})
        save(record, data)
        print(name, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "native", "early", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--threads", type=int, default=7)
    run(parser.parse_args())
