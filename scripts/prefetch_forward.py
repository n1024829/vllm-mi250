"""Check AVX2 reuse through real Mini CPU forwards and all 48 router calls."""

import argparse
import math
import time
from itertools import chain, cycle, islice
from pathlib import Path

import torch

from cdna2.io import read, save, sha
from cdna2 import hf_reference
from cdna2.models import ROOT, checkpoint_check
from scripts.dspark_pair import require
from scripts.dspark_trajectories import PackedCPU
from scripts.mi210.native import inputs
from scripts.mini_cpu_target import FrozenWeights
from scripts.prefetch_avx import ReuseCPU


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
def run(native, checkpoint, routes, library, threads, output):
    data = read(routes)
    require(not output.exists() and data["config"]["inputs"] == sha(native), "Check inputs or destination")
    cases = inputs(native, ROOT / "configs/dspark-workloads.json")
    dev = [cases[k]["input_ids"] for k in sorted(cases) if not cases[k]["held_out"]]
    tokens = list(islice(cycle(chain.from_iterable(dev)), 256))
    projector = ReuseCPU(library, threads)

    class Switch:
        calls = 0
        reuse = False

        def __call__(self, *args, **kwargs):
            self.calls += 1
            if self.reuse:
                return projector(*args, **kwargs)
            return PackedCPU.__call__(projector, *args, **kwargs)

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

        def forward(n, reuse):
            switch.calls = 0
            switch.reuse = reuse
            observed.clear()
            start = time.perf_counter()
            hidden = model.model.language_model(
                input_ids=torch.tensor([tokens[:n]]), use_cache=False
            ).last_hidden_state
            elapsed = time.perf_counter() - start
            require(
                len(observed) == 48 and switch.calls == 96 and hidden.isfinite().all(),
                "Incomplete projection run",
            )
            return hidden, torch.stack(observed), elapsed

        report = dict(
            cpu_only=True,
            complete=False,
            threads=threads,
            library=sha(library),
            routes_sha256=sha(routes),
            comparisons=[],
        )
        for n in (8, 32, 256):
            a, ids, control = forward(n, False)
            b, actual, reuse = forward(n, True)
            require(
                torch.equal(a.view(torch.uint8), b.view(torch.uint8)) and torch.equal(ids, actual),
                "Different final hidden states or router choices",
            )
            if n == 256:
                require(
                    torch.equal(ids, torch.tensor(data["cases"]["chunk256"]["routes"])),
                    "Different captured routes",
                )
            report["comparisons"].append(
                dict(
                    tokens=n,
                    words=a.numel(),
                    route_ids=ids.numel(),
                    unequal=0,
                    control_seconds=control,
                    reuse_seconds=reuse,
                )
            )
            print("Identical", n, a.numel(), ids.numel(), flush=True)
            save(output, report)
        report["complete"] = True
        save(output, report)
    finally:
        projector.pool.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "checkpoint", "routes", "library", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=5)
    run(**vars(cli.parse_args()))
