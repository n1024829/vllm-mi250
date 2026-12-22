"""Two rotating, private CPU checkpoints. Resume only a trusted local run."""

import re

import torch
from safetensors.torch import load_file, save_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5.mistral5_context import SparseHistory
from vllm_cdna2.models.mistral5.mistral5_cpu import GDPState
from vllm_cdna2.models.mistral5.mistral5_probe import fingerprint


class Journal:
    """Keep the last complete token boundary until the next has been published."""

    def __init__(self, folder, identity):
        folder.mkdir(parents=True, exist_ok=True)
        self.pointer = folder / "progress.json"
        self.identity = digest(identity)

    def save(self, model, tokens, hidden, rows):
        n = len(rows)
        data = {"hidden": torch.cat(hidden)}
        for i, (active, control) in model.states.items():
            if isinstance(active, SparseHistory):
                if len(active) != n or len(control) != n:
                    raise ValueError("Incomplete sparse state")
                data[f"{i}.index"] = active.index[:n]
                data[f"{i}.kv"] = active.kv[:n]
                data[f"{i}.reference"] = torch.cat(control)
            elif isinstance(active, GDPState):
                for side, state in enumerate((active, control)):
                    data[f"{i}.{side}.conv"] = state.conv.contiguous()
                    data[f"{i}.{side}.memory"] = state.memory.contiguous()
        dest = self.pointer.with_name(f"state-{n % 2}.safetensors")
        save_file(data, str(dest))
        payload = dict(
            identity=self.identity,
            rows=rows,
            tokens=tokens,
            state=sha(dest),
            ranges={p.name: h for p, h in model.bank.verified.items()},
        )
        save(self.pointer, dict(payload=payload, checksum=digest(payload)))

    def restore(self, model, seed):
        if not self.pointer.exists():
            return list(seed), [], []
        record = read(self.pointer)
        payload = record["payload"]
        if digest(payload) != record["checksum"] or payload["identity"] != self.identity:
            raise ValueError("Changed Flash checkpoint or generation settings")
        rows, tokens = payload["rows"], payload["tokens"]
        n = len(rows)
        dest = self.pointer.with_name(f"state-{n % 2}.safetensors")
        if not n or tokens[: len(seed)] != seed or sha(dest) != payload["state"]:
            raise ValueError("Changed Flash continuation")
        for name, checksum in payload["ranges"].items():
            if not re.fullmatch(r"consolidated-[0-9]{5}-[0-9]+-[0-9]+\.bin", name):
                raise ValueError("Unexpected Flash range name")
            path = model.bank.root / name
            meta = read(path.with_suffix(".json"))
            if (
                sha(path) != checksum
                or meta["sha256"] != checksum
                or path.stat().st_size != meta["length"]
                or name != f"{meta['file'][:18]}-{meta['offset']}-{meta['length']}.bin"
            ):
                raise ValueError("Changed checkpoint range")
        # Detach from the mapped slot before rotating over it on Windows.
        data = {k: v.clone() for k, v in load_file(str(dest), device="cpu").items()}
        hidden = list(data.pop("hidden").split(1))
        if len(hidden) != n or any(
            r["hidden"] != fingerprint(h) or r["position"] != i or r["input_id"] != tokens[i]
            for i, (r, h) in enumerate(zip(rows, hidden, strict=True))
        ):
            raise ValueError("Changed Flash prefix")
        for pos in range(len(seed) - 1, n):
            if rows[pos]["next_position"] != pos + 1 or rows[pos]["token"] != tokens[pos + 1]:
                raise ValueError("Changed Flash next-token position")
        for i, (active, control) in model.states.items():
            if isinstance(active, SparseHistory):
                active.index[:n].copy_(data.pop(f"{i}.index"))
                active.kv[:n].copy_(data.pop(f"{i}.kv"))
                active.end = n
                control.extend(data.pop(f"{i}.reference").split(1))
            elif model.cfg["hybrid_layer_pattern"][i] == "M":
                model.states[i] = tuple(
                    GDPState(data.pop(f"{i}.{s}.conv"), data.pop(f"{i}.{s}.memory")) for s in (0, 1)
                )
        if data:
            raise ValueError("Unused checkpoint state")
        model.position = n
        model.bank.verified.update({model.bank.root / k: v for k, v in payload["ranges"].items()})
        return tokens, hidden, rows
