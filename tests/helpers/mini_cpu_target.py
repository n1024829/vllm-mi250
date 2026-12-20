import json
import math
import mmap

import torch

from tests.helpers.dspark_pair import require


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
        dtype = {
            "U8": torch.uint8,
            "F8_E4M3": torch.float8_e4m3fn,
            "F32": torch.float32,
            "BF16": torch.bfloat16,
        }[spec["dtype"]]
        start, end = spec["data_offsets"]
        count = math.prod(spec["shape"])
        require(
            end - start == count * dtype.itemsize
            and end + self.start <= len(self.data)
            and self.reader.get_slice(name).get_shape() == spec["shape"],
            "Invalid packed tensor",
        )
        return torch.frombuffer(self.data, dtype=dtype, count=count, offset=self.start + start).view(
            spec["shape"]
        )
