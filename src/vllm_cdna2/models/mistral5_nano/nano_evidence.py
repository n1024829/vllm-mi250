"""Bounded parity-only route/state observation for Nano graph decode.

The timed graph arms never allocate or capture these buffers. A dedicated
fresh-graph diagnostic phase enables them after timing, records fixed device
copies inside capture, and hashes them on the host only between diagnostic
requests. No host synchronisation or Python callback is added to timed replays.
"""

import hashlib
import struct

ROUTE_LAYERS = 28
RECURRENT_LAYERS = 32
RESIDUAL_KEYS = 72
TOP = 10
CONV_SHAPE = (3, 16896)
MEMORY_SHAPE = (24, 64, 128)
RESIDUAL_SHAPE = (1, 3, 3072)
SLOT_COUNT = 32


def routes_digest(routes):
    digest = hashlib.sha256()
    for step in routes:
        if not isinstance(step, list) or len(step) != ROUTE_LAYERS:
            raise ValueError("Invalid route step")
        digest.update(b"step")
        for row in step:
            if not isinstance(row, list) or len(row) != TOP:
                raise ValueError("Invalid route row")
            values = []
            for value in row:
                if type(value) is not int or not 0 <= value < 512:
                    raise ValueError("Invalid route id")
                values.append(value)
            digest.update(struct.pack(f"<{TOP}i", *values))
    return digest.hexdigest()


def _tensor_digest(digest, tensor):
    import torch

    cpu = tensor.detach().cpu().contiguous()
    digest.update(f"{cpu.dtype}:{tuple(cpu.shape)}:".encode())
    digest.update(cpu.view(torch.uint8).numpy().tobytes())


class EvidenceRecorder:
    """Fixed device buffers copied during a dedicated diagnostic graph."""

    def __init__(self, device, *, residual_keys, route_prefixes, recurrent_prefixes):
        import torch

        if (
            len(residual_keys) != RESIDUAL_KEYS
            or len(set(residual_keys)) != RESIDUAL_KEYS
            or len(route_prefixes) != ROUTE_LAYERS
            or len(set(route_prefixes)) != ROUTE_LAYERS
            or len(recurrent_prefixes) != RECURRENT_LAYERS
            or len(set(recurrent_prefixes)) != RECURRENT_LAYERS
        ):
            raise ValueError("Unexpected Nano evidence inventory")
        self.device = torch.device(device)
        self.residual_index = {key: index for index, key in enumerate(sorted(residual_keys))}
        self.route_index = {prefix: index for index, prefix in enumerate(sorted(route_prefixes))}
        self.recurrent_index = {prefix: index for index, prefix in enumerate(sorted(recurrent_prefixes))}
        self.residuals = torch.zeros(
            (RESIDUAL_KEYS, *RESIDUAL_SHAPE[1:]), dtype=torch.bfloat16, device=self.device
        )
        self.route_rows = torch.zeros((ROUTE_LAYERS, TOP), dtype=torch.int32, device=self.device)
        self.slots = torch.zeros((RECURRENT_LAYERS,), dtype=torch.int64, device=self.device)
        self.conv = torch.zeros((RECURRENT_LAYERS, *CONV_SHAPE), dtype=torch.bfloat16, device=self.device)
        self.memory = torch.zeros((RECURRENT_LAYERS, *MEMORY_SHAPE), dtype=torch.float32, device=self.device)
        self.current = None
        self.seen_slots = set()

    def record_residual(self, key, result):
        if result.shape != RESIDUAL_SHAPE:
            return
        index = self.residual_index.get(key)
        if index is None:
            raise ValueError(f"Unknown residual evidence key: {key}")
        self.residuals[index : index + 1].copy_(result)

    def record_route(self, prefix, ids):
        if ids.shape != (1, TOP):
            return
        index = self.route_index.get(prefix)
        if index is None:
            raise ValueError(f"Unknown route evidence layer: {prefix}")
        self.route_rows[index : index + 1].copy_(ids)

    def record_recurrent(self, prefix, conv_state, memory_state, slot):
        if conv_state.shape != CONV_SHAPE or memory_state.shape != MEMORY_SHAPE:
            return
        index = self.recurrent_index.get(prefix)
        if index is None:
            raise ValueError(f"Unknown recurrent evidence layer: {prefix}")
        if slot.numel() != 1:
            raise ValueError("Expected one recurrent slot")
        if slot.shape == ():
            slot = slot.view(1)
        elif slot.shape != (1,):
            raise ValueError("Unexpected recurrent slot shape")
        self.conv[index].copy_(conv_state)
        self.memory[index].copy_(memory_state)
        self.slots[index : index + 1].copy_(slot)

    def begin_request(self):
        if self.current is not None:
            raise ValueError("Evidence request already active")
        self.current = {"routes": [], "steps": 0, "first": None, "last_slots": None, "all_slots": []}

    def _snapshot(self, slots):
        residual = hashlib.sha256()
        _tensor_digest(residual, self.residuals)
        recurrent = hashlib.sha256()
        _tensor_digest(recurrent, self.conv)
        _tensor_digest(recurrent, self.memory)
        return {
            "residual": residual.hexdigest(),
            "recurrent": recurrent.hexdigest(),
            "slots": list(slots),
        }

    def after_step(self):
        if self.current is None:
            raise ValueError("Evidence step without an active request")
        routes = self.route_rows.detach().cpu()
        slots = [int(value) for value in self.slots.detach().cpu().tolist()]
        step = [[int(value) for value in row] for row in routes.tolist()]
        self.current["routes"].append(step)
        self.current["all_slots"].append(slots)
        if self.current["steps"] == 0:
            self.current["first"] = self._snapshot(slots)
        self.current["steps"] += 1
        self.current["last_slots"] = slots

    def finish_request(self):
        if self.current is None:
            raise ValueError("No active evidence request")
        current = self.current
        self.current = None
        if current["steps"] < 1 or current["first"] is None or current["last_slots"] is None:
            raise ValueError("Incomplete evidence request")
        slots = [int(value) for value in self.slots.detach().cpu().tolist()]
        final = self._snapshot(slots)
        all_slots = {value for step in current["all_slots"] for value in step}
        all_slots.update(slots)
        reused = sorted(all_slots & self.seen_slots)
        self.seen_slots.update(all_slots)
        return {
            "steps": current["steps"],
            "routes": current["routes"],
            "route_digest": routes_digest(current["routes"]),
            "first": current["first"],
            "final": final,
            "used_slots": sorted(all_slots),
            "reused_slots": reused,
        }
