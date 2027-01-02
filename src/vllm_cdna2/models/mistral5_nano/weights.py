"""Streaming, strict Nano text loader. Only routed intermediate channels are split."""

from dataclasses import dataclass

import torch
from torch import nn

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5_nano import stable
from vllm_cdna2.models.mistral5_nano.layout import VISION, schema, shard

DTYPES = {"U8": torch.uint8, "BF16": cpu.BF, "F32": torch.float32}


@dataclass
class MX:
    raw: torch.Tensor
    codes: torch.Tensor
    variant: str


def precise_bf16(x, matrix):
    """Accumulate real BF16 products in FP64 before one FP32 to BF16 rounding.

    Diagnostic only. Tile the output dimension to bound temporary memory,
    preserving the full inner dimension on both CPU and ROCm.
    """
    if (
        x.ndim != 2
        or len(x) != 1
        or matrix.ndim != 2
        or matrix.shape[1] != x.shape[1]
        or x.dtype != cpu.BF
        or matrix.dtype not in (cpu.BF, torch.float32)
    ):
        raise ValueError("Expected a single unscaled BF16 projection")
    vector = x[0].double()
    result = [torch.mv(tile.double(), vector).float().to(cpu.BF) for tile in matrix.split(1024)]
    return torch.cat(result)[None]


def unpack_key(name):
    if ".experts." not in name:
        return name, None
    prefix, suffix = name.split(".experts.")
    expert, param = suffix.split(".", 1)
    return prefix + ".experts." + param, int(expert)


def tile_expert(piece, width, *, scales):
    """View a single W1/W2 matrix as [output tile, K group, lane, optional 16 bytes]."""
    n, cols = piece.shape
    size = 1 if scales else 16
    if piece.dtype != torch.uint8 or width not in (8, 16, 32) or n % width or cols % size:
        raise ValueError("Expected complete MXFP4 expert tiles")
    shape = (n // width, width, cols // size)
    return piece.reshape(shape if scales else (*shape, size)).transpose(1, 2)


def stream(weights, specs, device, rank=0, tp=1, *, count=512, draft=False, tiles=(0, 0)):
    """Pair scaled projections in either order. A failed load publishes no bank."""
    expected = dict(specs)
    pending, result, seen = {}, {}, set()
    device = torch.device(device)
    shard((4096,), 0, rank, tp)
    if len(tiles) != 2 or any(b not in (0, 8, 16, 32) for b in tiles) or (any(tiles) and (tp != 1 or draft)):
        raise ValueError("Expected W1 and W2 tile widths for a TP1 target")
    for name, tensor in weights:
        if name.startswith(VISION) or name.startswith("mtp_") != draft:
            continue
        if name not in expected or name in seen:
            raise ValueError(f"Unexpected or duplicate Nano tensor {name}")
        kind, shape, axis = expected[name]
        if tensor.dtype != DTYPES[kind] or tuple(tensor.shape) != shape:
            raise ValueError(f"Wrong shape or dtype for {name}")
        seen.add(name)
        key, expert = unpack_key(name)
        if expert is not None:
            if not 0 <= expert < count or axis not in (0, 1):
                raise ValueError("Bad routed expert")
            start, length = shard(shape, axis, rank, tp)
            piece = tensor.narrow(axis, start, length)
            scales = key.endswith(".weight_scale")
            if scales and (piece == 255).any():
                raise ValueError("Reserved E8M0 code")
            # W2 normally splits columns, or rows for ordered TP2. Copy one expert
            # at a time into its final contiguous storage, including on CPU.
            if width := tiles[axis]:
                piece = tile_expert(piece, width, scales=scales)
            if key not in result:
                result[key] = torch.empty((count, *piece.shape), dtype=torch.uint8, device=device)
            result[key][expert].copy_(piece)
            continue
        base = key.rsplit(".", 1)[0]
        if base + ".qscale_weight" in expected:
            if base not in pending:
                pending[base] = tensor.cpu()
                continue
            first = pending.pop(base)
            w, s = (tensor.cpu(), first) if key.endswith(".weight") else (first, tensor.cpu())
            with torch.device("cpu"):
                packed = fast.MXLinear.pack(w, s)
            result[base + ".weight"] = (
                packed
                if device.type == "cpu"
                else MX(packed.raw.to(device), packed.codes.to(device), packed.variant)
            )
        else:
            result[key] = tensor.to(device).contiguous()
    if pending or len(seen) != len(expected):
        raise ValueError(f"Missing Nano weights including {next(iter(expected.keys() - seen), 'scale')}")
    return result


class Bank(nn.Module):
    """Keep the device tensors visible to nn.Module without trainable parameters."""

    def __init__(self, device, rank, tp, draft, tiles=(0, 0)):
        super().__init__()
        self.device, self.rank, self.tp, self.draft = device, rank, tp, draft
        self.tiles = tiles
        # Explicit parity runs only. The normal prefill path stays batched.
        self.serial_projections = False
        self.mtp_panels = None
        self.row_w2 = False
        self.ordered = None
        self.precise_bf16 = False
        self.precise_gdp = False
        self.stable_cpu = False
        self.observer = None
        self.values = {}
        self.register_buffer("clamp", fast.activation_table(routed=True, device="cpu").to(device))
        self.register_buffer("shared", fast.activation_table(routed=False, device="cpu").to(device))

    def load(self, weights):
        if self.values:
            raise RuntimeError("Recreate the experimental model before reloading weights")
        specs = schema(self.draft)
        if self.row_w2:
            specs = ((k, (dtype, shape, 0 if axis == 1 else axis)) for k, (dtype, shape, axis) in specs)
        data = stream(weights, specs, self.device, self.rank, self.tp, draft=self.draft, tiles=self.tiles)
        for i, item in enumerate(data.values()):
            if isinstance(item, (fast.MXLinear, MX)):
                self.register_buffer(f"w{i}", item.raw)
                self.register_buffer(f"s{i}", item.codes)
            else:
                self.register_buffer(f"w{i}", item)
        self.values = data

    def __getitem__(self, key):
        return self.values[key]

    def linear(self, x, name, activate=False):
        panels = getattr(self, "mtp_panels", None)
        paired = panels is not None and name in panels.names
        if paired:
            if len(x) != 2 or activate or not x.is_cuda:
                raise RuntimeError("Expected two Nano verification rows")
        elif self.serial_projections and len(x) > 1 and not (self.ordered and len(x) > 16):
            # Keep the same reduction as decode, including at the 4/5-row
            # GEMV/MFMA boundary and before quantising the shared activation.
            return torch.cat([self.linear(row, name, activate) for row in x.split(1)])
        w = self[name + ".weight"]
        if self.ordered is not None and isinstance(w, torch.Tensor):
            from vllm_cdna2.models.mistral5_nano.ordered_mv import project

            inputs = cpu.activate(x, 16.0, routed=False) if activate else x
            if len(x) > 16 and getattr(self.ordered, "mv_tile", 1) > 1:
                from vllm_cdna2.models.mistral5_nano.candidate import WIDE_EXPERT_KERNELS

                # Small output grids lost parallelism in the MI210 shape screen.
                kernel = self.ordered.prefill_kernel
                if len(w) < 128 and (kernel == "wide16" or kernel in WIDE_EXPERT_KERNELS):
                    return project(inputs, w)
                if kernel == "wide16_expert128_qkv" and name.endswith(
                    (".attention.wq", ".attention.wk", ".attention.wv")
                ):
                    return project(inputs, w, tile_tokens=16, qkv=True)
                return project(inputs, w, tile_tokens=self.ordered.mv_tile)
            return project(inputs, w)
        if self.stable_cpu:
            if x.is_cuda or len(x) != 1 or self.tp != 1 or not self.precise_bf16:
                raise ValueError("Expected precise serial TP1 CPU mode")
            if activate:
                x = stable.activate(x, False)
                activate = False
            if isinstance(w, fast.MXLinear):
                return stable.mx_linear(x, w)
        if self.precise_bf16 and isinstance(w, (torch.Tensor, fast.BFLinear)):
            if activate:
                x = cpu.activate(x, 16.0, routed=False)
            return precise_bf16(x, w.weight if isinstance(w, fast.BFLinear) else w)
        if not x.is_cuda:
            if activate:
                x = cpu.activate(x, 16.0, routed=False)
            return cpu.linear(x, self.values, name)
        from vllm_cdna2.models.mistral5.mistral5_launch import linear

        if isinstance(w, MX):
            raw, codes, mode = w.raw, w.codes, w.variant
        else:
            raw, codes, mode = w, self.clamp.view(torch.uint8), "bf16"
        projector = self.ordered.project if self.ordered else None
        short = getattr(self.ordered, "short_graph", None)
        if paired:
            projector = panels.projector(name, raw)
        elif short is not None:
            projector = short.projector(name, raw, projector)
        out = x.new_empty((len(x), len(raw)))
        linear(
            x.contiguous(),
            raw,
            codes,
            out,
            mode,
            scratch=torch.empty_like(x.contiguous()),
            activation=self.shared if activate else None,
            projector=projector,
        )
        return out

    def expert_routing(self, ids):
        # Ordered TP2 still uses the standard sharded W1/W2 projections.
        # Their prefill requires aligned blocks, not the TP1 permutation.
        if self.tp == 1 and self.ordered is not None:
            return self.ordered.expert_routes(ids)
        if len(ids) <= 4:
            return None
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

        return moe_align_block_size(ids, 32 if len(ids) >= 256 else 16, 512, pad_sorted_ids=True)

    def partial(self, x, ids, gains, prefix):
        def pair(key):
            return (
                self[prefix + "experts." + key + ".weight"],
                self[prefix + "experts." + key + ".weight_scale"],
            )

        up, down = pair("w1"), pair("w2")
        if any(self.tiles) and (not x.is_cuda or self.stable_cpu or self.ordered is None):
            raise ValueError("Tiled experts require the ordered TP1 device projector")
        if self.stable_cpu:
            return stable.experts(x, ids, gains, up, down)
        if not x.is_cuda:
            rows = []
            for a, route in zip(cpu.mx_input(x), ids.tolist()):
                parts = []
                for e in route:
                    h = fast._expert_dot(a[None], up[0][e], up[1][e])
                    b = cpu.mx_input(cpu.activate(h, 16.0, routed=True))
                    if self.tp == 1:
                        parts.append(fast._expert_dot(b, down[0][e], down[1][e])[0])
                    else:
                        parts.append(
                            torch.cat(
                                [
                                    fast._decode_pairs(r, s).float() @ b[0].float()
                                    for r, s in zip(down[0][e].split(256), down[1][e].split(256))
                                ]
                            )
                        )
                rows.append(torch.stack(parts))
            if self.tp == 2:
                return torch.stack(rows)
            return (torch.stack(rows).float() * gains[..., None]).sum(1)
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        n = len(x)
        y1 = x.new_zeros((n * 10, launch.expert_width(up[0])))
        hidden = torch.empty_like(y1)
        routing = None if self.row_w2 else self.expert_routing(ids)
        a = torch.empty_like(x)
        if self.tp == 1:
            y2 = x.new_zeros((n * 10, x.size(1)))
            mixed = torch.empty_like(x)
            projector = self.ordered.project if self.ordered else None
            short = getattr(self.ordered, "short_graph", None)
            if short is not None and short.active and short.experts:
                projector = short.expert_projector(prefix, x, ids, gains, routing)
            launch.expert_block(
                x,
                ids,
                gains,
                up,
                down,
                self.clamp,
                (a, y1, hidden, y2),
                mixed,
                routing=routing,
                projector=projector,
            )
            return mixed
        # Reduce each W2 slot before BF16 conversion or applying the gain.
        from vllm_cdna2.models.mistral5_nano.ops import partial_w2

        launch.prepare(x, self.clamp, a)
        # Splitting W1 output channels leaves each dot product intact.
        # Use the same ordered projector as TP1 for ungrouped verification.
        run = self.ordered.project if self.ordered is not None and routing is None else launch.project
        run(a, *up, ids, y1, "packed", repeat=10, routing=routing)
        launch.prepare(y1, self.clamp, hidden, activate=True)
        y2 = x.new_zeros((n, 10, x.size(1)), dtype=torch.float32)
        if self.row_w2:
            # Gather activations only. Each rank computes disjoint output
            # rows with the entire K dimension in the TP1 summation order.
            from vllm.distributed import tensor_model_parallel_all_gather

            full = tensor_model_parallel_all_gather(hidden, dim=-1).contiguous()
            width = down[0].shape[1]
            local = x.new_empty((n * 10, width))
            self.ordered.project(full, *down, ids, local, "packed")
            y2.narrow(2, self.rank * width, width).copy_(local.view(n, 10, width))
            return y2
        slots, owners, end = routing or (ids, ids, ids)
        bm = (32 if n >= 256 else 16) if routing else 1
        partial_w2[(len(owners) if routing else n * 10, 768 // (32 if routing else 8))](
            hidden, *down, slots, owners, end, y2, n * 10, BM=bm, **launch.OPTIONS
        )
        return y2
