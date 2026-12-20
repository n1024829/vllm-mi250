"""Verified CPU-only Mini model for local arithmetic and calibration diagnostics."""
import json
import math
import mmap
from pathlib import Path

import torch
from safetensors import safe_open

from cdna2 import hf_reference
from cdna2.io import sha
from cdna2.models import MINI, checkpoint_check, models
from scripts.dspark_pair import require


class FrozenWeights:
    """Keep the packed, read-only expert banks out of Windows' private commit charge."""

    def __init__(self, path, reader):
        self.reader = reader
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            self.header = json.loads(f.read(size))
            self.start = 8 + size
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def keys(self):
        return self.reader.keys()

    def get_tensor(self, name):
        if ".mlp.experts." not in name:
            return self.reader.get_tensor(name)
        # These tensors are only indexed by the two CPU projection routines.
        spec = self.header[name]
        dtype = {"U8":torch.uint8, "F8_E4M3":torch.float8_e4m3fn, "F32":torch.float32,
                 "BF16":torch.bfloat16}[spec["dtype"]]
        start, end = spec["data_offsets"]
        count = math.prod(spec["shape"])
        require(end-start == count*dtype.itemsize and end+self.start <= len(self.data)
                and self.reader.get_slice(name).get_shape() == spec["shape"], "Invalid packed tensor")
        return torch.frombuffer(self.data, dtype=dtype, count=count, offset=self.start+start).view(spec["shape"])


def load_target(checkpoint, projection, threads):
    torch.set_num_threads(threads)
    require(not checkpoint_check(checkpoint, hash_weights=True), "Mini checkpoint mismatch")
    hf_reference.check_rounding(torch, "cpu")
    shard, = [f for f in models()[MINI]["files"] if f["name"].startswith("model-")]
    path = checkpoint / shard["name"]
    with safe_open(str(path), framework="pt", device="cpu", backend="pread") as reader:
        model, banks, source = hf_reference.load(torch, checkpoint, FrozenWeights(path, reader),
                                                 "cpu", cpu_projection=projection)
    provenance = dict(torch=torch.__version__, threads=threads, model_sha256=shard["sha256"],
                      transformers_source=source, adapter=sha(hf_reference.__file__), loader=sha(Path(__file__)))
    return model, banks, provenance
