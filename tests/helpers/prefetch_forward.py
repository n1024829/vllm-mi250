"""Check AVX2 reuse through real Mini CPU forwards and all 48 router calls."""

import argparse
import hashlib
import math
import time
from itertools import chain, cycle, islice
from pathlib import Path

import torch

from cdna2.io import read, save, sha
from cdna2 import hf_reference
from cdna2.models import ROOT, checkpoint_check
from scripts.dspark_pair import require
from scripts.mi210.native import inputs
from scripts.mini_cpu_target import FrozenWeights
from scripts.prefetch_avx import ARMS, WIDTHS, ReuseCPU, apply


class MappedCheckpoint(FrozenWeights):
    """Read the verified shard without allocating a private full-file mapping on Windows."""

    def keys(self):
        return self.header.keys() - {"__metadata__"}

    def get_tensor(self, name):
        spec = self.header[name]
        dtype = {
            "U8": torch.uint8,
            "F8_E4M3": torch.float8_e4m3fn,
            "BF16": torch.bfloat16,
            "F32": torch.float32,
        }[spec["dtype"]]
        begin, end = spec["data_offsets"]
        size = math.prod(spec["shape"])
        require(
            0 <= begin < end <= len(self.data) - self.start and end - begin == size * dtype.itemsize,
            "Invalid checkpoint span",
        )
        view = torch.frombuffer(self.data, dtype=dtype, count=size, offset=self.start + begin).view(
            spec["shape"]
        )
        return view if ".mlp.experts." in name else view.clone()


@torch.inference_mode()
def run(native, checkpoint, routes, library, threads, output, sweep, pairs, steps):
    study = read(sweep)
    require(study["complete"] and study["library"] == sha(library)
            and study["routes_sha256"] == sha(routes) and study["threads"] == threads
            and pairs >= 2 and not pairs % 2 and steps > 0, "Unpaired CPU policy")
    torch.manual_seed(12162026)
    data = read(routes)
    require(not output.exists() and data["config"]["inputs"] == sha(native), "Check inputs or destination")
    cases = inputs(native, ROOT / "configs/dspark-workloads.json")
    dev = [cases[k]["input_ids"] for k in sorted(cases) if not cases[k]["held_out"]]
    tokens = list(islice(cycle(chain.from_iterable(dev)), 512))
    projector = ReuseCPU(library, threads)

    class Switch:
        calls = 0
        mode = 'control'

        def __call__(self, *args, **kwargs):
            self.calls += 1
            return apply(projector, self.mode, study["policy"], *args, **kwargs)

    switch = Switch()
    try:
        torch.set_num_threads(threads)
        require(not checkpoint_check(checkpoint, hash_weights=True), "Wrong checkpoint")
        hf_reference.check_rounding(torch, "cpu")
        (path,) = checkpoint.glob("model-*.safetensors")
        weights = MappedCheckpoint(path, None)
        model, banks, source = hf_reference.load(torch, checkpoint, weights, "cpu", cpu_projection=switch)
        require(source == data["config"]["source"]["transformers_source"], "Wrong target")
        observed = []

        def collect(module, args, result):
            observed.append(result[2].clone())

        for layer in model.model.language_model.layers:
            layer.mlp.gate.register_forward_hook(collect)

        def forward(ids, cache):
            switch.calls = 0
            observed.clear()
            start = time.perf_counter()
            result = model.model.language_model(input_ids=torch.tensor([ids]), cache=cache, use_cache=True)
            hidden = result.last_hidden_state
            logits = model.logit_softcap(model.lm_head(hidden[:, -1]).float())
            token = int(logits.argmax(-1).item())
            elapsed = time.perf_counter() - start
            require(len(observed) == 48 and switch.calls == 96 and hidden.isfinite().all()
                    and logits.isfinite().all() and result.cache is not None, "Incomplete forward")
            def fingerprint(tensor):
                return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()
            return result.cache, elapsed, token, [fingerprint(hidden), fingerprint(torch.stack(observed)), token]

        def trial(n, mode):
            switch.mode = mode
            cache, prompt, token, proof = forward(tokens[:n], None)
            checks, generation = [proof], []
            for _ in range(steps):
                cache, elapsed, token, proof = forward([token], cache)
                generation.append(elapsed)
                checks.append(proof)
            return dict(mode=mode, prompt=prompt, generation=generation), checks

        report = dict(cpu_only=True, complete=False, seed=12162026, threads=threads, steps=steps,
                      library=sha(library), sweep=sha(sweep), routes_sha256=sha(routes),
                      policy=study["policy"], source=source, pairs=pairs, warmup_width=8, comparisons=[])
        for mode in ARMS:
            trial(8, mode)
        for n in WIDTHS:
            record = dict(tokens=n, samples=[])
            report["comparisons"].append(record)
            expected = None
            for pair in range(pairs):
                for mode in ARMS[::(-1 if pair%2 else 1)]:
                    sample, checks = trial(n, mode)
                    if expected is None:
                        expected = record["hidden_routes_ids"] = checks
                    require(checks == expected, f"Hidden states, routes or greedy IDs changed at {n}/{mode}")
                    record["samples"].append(sample)
                    print(n, pair, mode, round(sample["prompt"], 3), round(sum(sample["generation"]), 3),
                          flush=True)
                    save(output, report)
        report["complete"] = True
        save(output, report)
    finally:
        projector.pool.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "checkpoint", "routes", "library", "output", "sweep"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=5)
    cli.add_argument("--pairs", type=int, default=2)
    cli.add_argument("--steps", type=int, default=2)
    run(**vars(cli.parse_args()))
