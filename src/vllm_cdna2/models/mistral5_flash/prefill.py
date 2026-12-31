"""Offline short Flash prefill components. One request per bucket, two independent slots."""

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_flash.expert_graph import EXPERTS, LATENT, SLOTS, WIDTH, bank
from vllm_cdna2.models.mistral5_nano import sparse

PAGE = 16
BUCKET = 8
HEADS = 5  # One logical TP8 slice of the 40 recurrent heads.


FIELDS = {
    "q": (cpu.BF, HEADS, 128),
    "k": (cpu.BF, HEADS, 3, 128),
    "v": (cpu.BF, HEADS, 3, 64),
    "beta": (torch.float32, HEADS, 3),
    "decay": (torch.float32, HEADS),
    "query": (cpu.BF, 32, 256),
    "key": (cpu.BF, 128),
    "kv": (cpu.BF, 512),
    "ids": (torch.int32, SLOTS),
    "latent": (cpu.BF, LATENT),
}


def validate(inputs, device):
    if inputs.keys() != FIELDS.keys():
        raise ValueError("Incomplete Flash bucket")
    for name, (dtype, *shape) in FIELDS.items():
        t = inputs[name]
        if t.dtype != dtype or t.shape != (BUCKET, *shape) or t.device != device or not t.is_contiguous():
            raise ValueError(f"Invalid Flash bucket field {name}")


def batch(slot, start, count, device):
    """Build a fixed-width prefix. Exclude padding from writes and causal reads."""
    if (
        any(type(v) is not int for v in (slot, start, count))
        or slot not in (0, 1)
        or not 1 <= count <= BUCKET
        or not 0 <= start <= PAGE - count
    ):
        raise ValueError("Invalid Flash prefill interval")
    row = torch.arange(BUCKET, device=device, dtype=torch.int32)
    pad = row >= count
    return sparse.Batch(
        torch.arange(2, device=device, dtype=torch.int32)[:, None],
        (slot * PAGE + start + row.long()).masked_fill(pad, -1),
        torch.full_like(row, slot).masked_fill(pad, -1),
        (row + start + 1).masked_fill(pad, 0),
        PAGE,
    )


def grouped(ids, live, *, compact=False):
    """Compact stable global slots on device. Distinct top-ten IDs imply at most eight rows per expert."""
    if (
        ids.shape != (BUCKET, SLOTS)
        or ids.dtype != torch.int32
        or live.shape != (BUCKET,)
        or live.dtype != torch.bool
    ):
        raise ValueError("Expected fixed Flash route and mask buffers")
    ordered = ids.sort(1).values
    legal = (ordered[:, 0] >= 0) & (ordered[:, -1] < EXPERTS) & (ordered.diff(dim=1) > 0).all(1)
    valid = (legal | ~live).all()
    if ids.is_cuda:
        torch._assert_async(valid, "Invalid Flash route")
    elif not valid:
        raise ValueError("Invalid Flash route")
    flat = ids.masked_fill(~live[:, None], EXPERTS).flatten()
    if compact:
        size = len(flat)
        keys, perm = flat.sort(stable=True)
        index = torch.arange(size, device=ids.device)
        first = (keys != keys.roll(1)) & (keys < EXPERTS)
        group = first.cumsum(0)
        # Send non-heads to disjoint scratch positions, including all masked rows.
        dst = torch.where(first, group - 1, size + index)
        starts = index.new_zeros(2 * size).scatter_(0, dst, index)[:size]
        owners = keys[starts].masked_fill(index >= group[-1], -1)
        offset = starts[:, None] + torch.arange(16, device=ids.device)
        take = offset.clamp_max(size - 1)
        valid = (offset < size) & (keys[take] == owners[:, None])
        slots = torch.where(valid, perm[take], size)
        return slots.int().flatten(), owners, group[-1:].int() * 16
    keys = flat.sort().values
    first = torch.cat((keys[:1] < EXPERTS, keys[1:] != keys[:-1]))
    owners = keys.masked_fill(~first, EXPERTS).sort().values
    end = (owners < EXPERTS).sum(dtype=torch.int32).reshape(1) * 16
    owners = owners.masked_fill(owners == EXPERTS, -1)
    index = torch.arange(len(flat), dtype=torch.int32, device=ids.device)
    slots = torch.where(owners[:, None] == flat, index, len(flat)).sort(1).values[:, :16]
    return slots.contiguous().flatten(), owners, end


def recurrent(memory, live, q, k, v, beta, decay):
    """Post-convolution GDP. Only the last valid snapshot can advance the state."""
    if q.is_cuda:
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        outputs = q.new_empty((BUCKET, HEADS, 64))
        states = memory.new_empty((BUCKET, *memory.shape))
        for i in (0, 4):
            rows = slice(i, i + 4)
            launch.recurrent(
                q[rows],
                k[rows],
                v[rows],
                beta[rows],
                decay[rows],
                memory if not i else states[i - 1],
                states[rows],
                outputs[rows],
            )
        last = live.long().sum().reshape(1) - 1
        return outputs.masked_fill(~live[:, None, None], 0), states.index_select(0, last)[0]
    outputs = q.new_zeros((BUCKET, HEADS, 64))
    for i in range(BUCKET):
        if live[i]:
            outputs[i], memory = cpu.gdp_step(memory, q[i], k[i], v[i], beta[i], decay[i])
    return outputs, memory


def attention(pages, meta, q, key, kv):
    """Write FP8 once and read both Flash query groups at the causal end of each row."""
    pages.write(meta, key, kv)
    if q.is_cuda:
        from vllm_cdna2.models.mistral5.mistral5_launch import OPTIONS
        from vllm_cdna2.models.mistral5_nano.ops import attend

        ids = torch.arange(PAGE, dtype=torch.int32, device=q.device).repeat(BUCKET, 1)
        parts = []
        for group in q.chunk(2, dim=1):
            out = torch.empty_like(group, memory_format=torch.contiguous_format)
            attend[(BUCKET, 16)](
                pages.cache,
                group.contiguous(),
                meta.table,
                meta.requests,
                meta.ends,
                ids,
                out,
                pages.cache.stride(0),
                meta.table.stride(0),
                P=PAGE,
                DRAFT=False,
                TOP=PAGE,
                B=8,
                **OPTIONS,
            )
            parts.append(out)
        return torch.cat(parts, 1)
    out = torch.zeros_like(q)
    for i, end in enumerate(meta.ends.tolist()):
        if end:
            page = meta.table[meta.requests[i], 0]
            keys, values = cpu.unpack_rows(pages.kv[page, :end]).chunk(2, -1)
            out[i] = ((q[i].float() @ keys.T / 16).softmax(-1) @ values).bfloat16()
    return out


class State:
    def __init__(self, device):
        self.pages = sparse.Paged(
            torch.zeros((2, PAGE, sparse.page_bytes(False)), device=device, dtype=torch.uint8), False
        )
        self.memory = torch.zeros((2, HEADS, 64, 128), device=device, dtype=torch.float32)
        self.lengths = [0, 0]

    def reset(self, slot):
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError("Invalid Flash slot")
        self.memory[slot].zero_()
        self.pages.cache[slot].zero_()
        self.lengths[slot] = 0

    def append(self, slot, count, inputs):
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError("Invalid Flash slot")
        validate(inputs, self.memory.device)
        meta = batch(slot, self.lengths[slot], count, self.memory.device)
        live = meta.ends > 0
        groups = grouped(inputs["ids"], live)
        y, final = recurrent(self.memory[slot], live, *(inputs[k] for k in ("q", "k", "v", "beta", "decay")))
        attn = attention(self.pages, meta, *(inputs[k] for k in ("query", "key", "kv")))
        self.memory[slot].copy_(final)
        self.lengths[slot] += count
        return y, attn, groups


class BucketGraphs(State):
    """Separate captures allow component timing on identical post-projection inputs."""

    def __init__(self, examples, weights, rank, *, compact=False):
        self.compact = compact
        super().__init__("cuda")
        self.inputs = {k: v.cuda().contiguous() for k, v in examples.items()}
        validate(self.inputs, self.memory.device)
        self.meta = batch(0, 0, 1, self.memory.device)
        self.up = bank(weights, "mtp_layers.0.", rank, 1, "cuda")
        self.pool_bytes = {}
        self.prepared = torch.empty_like(self.inputs["latent"])
        self.projected = self.prepared.new_empty((BUCKET * SLOTS, WIDTH))
        self.graphs = {}
        self.outputs = {}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for name, run in (
                ("gdp", self._gdp),
                ("attention", self._attention),
                ("routes", self._routes),
                ("w1", self._project),
            ):
                for _ in range(3):
                    run()
                stream.synchronize()
                before = torch.cuda.memory_allocated()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.outputs[name] = run()
                self.graphs[name] = graph
                self.pool_bytes[name] = torch.cuda.memory_allocated() - before
                graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        self.reset(0)
        self.replays = 0

    def _gdp(self):
        slot = self.meta.requests[:1].long()
        memory = self.memory.index_select(0, slot)[0]
        y, final = recurrent(
            memory, self.meta.ends > 0, *(self.inputs[k] for k in ("q", "k", "v", "beta", "decay"))
        )
        self.memory.index_copy_(0, slot, final[None])
        return y

    def _attention(self):
        return attention(self.pages, self.meta, *(self.inputs[k] for k in ("query", "key", "kv")))

    def _project(self):
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        launch.prepare(self.inputs["latent"], self.prepared, self.prepared)
        self.projected.zero_()
        launch.project(
            self.prepared,
            *self.up,
            self.inputs["ids"],
            self.projected,
            "packed",
            repeat=SLOTS,
            routing=self.outputs["routes"],
        )
        return self.projected

    def _routes(self):
        return grouped(self.inputs["ids"], self.meta.ends > 0, compact=self.compact)

    def append(self, slot, count, inputs):
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError("Invalid Flash slot")
        validate(inputs, self.memory.device)
        meta = batch(slot, self.lengths[slot], count, self.memory.device)
        for key, tensor in inputs.items():
            self.inputs[key].copy_(tensor)
        for key in ("slots", "requests", "ends"):
            getattr(self.meta, key).copy_(getattr(meta, key))
        for graph in self.graphs.values():
            graph.replay()
        self.replays += 1
        self.lengths[slot] += count
        return self.outputs["gdp"], self.outputs["attention"], self.outputs["routes"]
