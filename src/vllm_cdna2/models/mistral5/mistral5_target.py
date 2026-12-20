"""Experimental CPU text target and greedy MTP trace. No network unless explicitly budgeted."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.mistral5 import mistral5 as m5
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5.mistral5_context import SparseHistory
from vllm_cdna2.models.mistral5.mistral5_probe import compare, fingerprint, load, sub
from vllm_cdna2.models.mistral5.mistral5_spec import replay


def layer_plan(cfg):
    pattern = cfg["hybrid_layer_pattern"]
    if len(pattern) != cfg["n_layers"]:
        raise ValueError("Layer count mismatch")
    for i, kind in enumerate(pattern):
        if kind == "E":
            if not i or pattern[i - 1] not in "M*":
                raise ValueError("MoE requires a preceding mixer")
            continue
        if kind not in "M*-":
            raise ValueError("Unsupported mixer")
        yield i, kind, pattern[i + 1 : i + 2] == "E"


def text_plan(entries):
    core, experts = {}, {}
    for key, t in entries.items():
        if key in ("norm.weight", "wide_residual_readout.read_logit") or key.startswith("layers."):
            if ".experts." in key:
                parts = key.split(".")
                experts.setdefault((int(parts[1]), int(parts[3])), {})[key] = t
            else:
                core[key] = t
    return core, experts


def footprint(entries):
    core, experts = text_plan(entries)
    sizes = [sum(t["length"] for t in parts.values()) for parts in experts.values()]
    if not sizes or min(sizes) != max(sizes):
        raise ValueError("Irregular expert bank")
    return dict(
        shared_bytes=sum(t["length"] for t in core.values()),
        expert_bytes=sum(sizes),
        one_expert_bytes=sizes[0],
        expert_count=len(sizes),
    )


def ranges(parts):
    blocks = []
    for key, meta in sorted(parts.items(), key=lambda item: (item[1]["file"], item[1]["offset"])):
        file, off, size = meta["file"], meta["offset"], meta["length"]
        if not blocks or blocks[-1][0] != file or blocks[-1][1] + blocks[-1][2] != off:
            blocks.append([file, off, 0, {}])
        blocks[-1][3][key] = meta
        blocks[-1][2] += size
    return blocks


class TargetBank:
    """Memory-map the shared layers and only the experts actually selected."""

    def __init__(self, root, name, cap=0):
        _, self.lock, self.entries = store.inventory(root, name)
        self.core, self.experts = text_plan(self.entries)
        self.root = root / "target" / self.lock["revision"]
        self.cap, self.fetched = cap, 0
        self.verified = {}
        _, sample = m5.fixture(name)
        existing = load(root, sample)
        self.local = {
            k: v for k, v in existing.items() if v.numel() * v.element_size() == self.entries[k]["length"]
        }

    def _block(self, spec):
        file, offset, length, parts = spec
        total = self.lock["shards"][file]["size"]
        path = self.root / f"{file[:18]}-{offset}-{length}.bin"
        record = path.with_suffix(".json")
        if path not in self.verified:
            if not record.exists():
                if not self.cap:
                    raise FileNotFoundError(f"Missing target range at {file} {offset}")
                self.root.mkdir(parents=True, exist_ok=True)
                url = f"https://huggingface.co/{self.lock['id']}/resolve/{self.lock['revision']}/{file}"
                checksum = hashlib.sha256()
                temp = path.with_suffix(".partial")
                with temp.open("wb") as handle:
                    for start in range(offset, offset + length, store.CHUNK):
                        data = store.download(url, start, min(store.CHUNK, offset + length - start), total)
                        checksum.update(data)
                        handle.write(data)
                temp.replace(path)
                save(record, dict(sha256=checksum.hexdigest(), file=file, offset=offset, length=length))
            meta = read(record)
            if (
                meta["file"] != file
                or meta["offset"] != offset
                or meta["length"] != length
                or path.stat().st_size != length
                or sha(path) != meta["sha256"]
            ):
                raise ValueError("Invalid target cache")
            self.verified[path] = meta["sha256"]
        data = torch.from_file(str(path), dtype=torch.uint8, size=length)
        result = {}
        for key, t in parts.items():
            start = t["offset"] - offset
            raw = data[start : start + t["length"]]
            if start % m5.SIZES[t["dtype"]]:
                raw = raw.clone()
            kind = {"BF16": cpu.BF, "F32": torch.float32, "U8": torch.uint8}[t["dtype"]]
            result[key] = raw.view(kind).view(t["shape"])
        return result

    def get(self, *groups):
        result, jobs = {}, []
        for group in groups:
            missing = {}
            for k, v in group.items():
                if k in self.local:
                    result[k] = self.local[k]
                else:
                    missing[k] = v
            jobs.extend(ranges(missing))
        need = sum(n for f, o, n, _ in jobs if not (self.root / f"{f[:18]}-{o}-{n}.json").exists())
        if need and not self.cap:
            raise FileNotFoundError(f"Target offline, request needs {need} new bytes")
        if self.fetched + need > self.cap:
            raise ValueError(f"Target download cap reached before fetching {need} more bytes")
        self.fetched += need
        if jobs:
            with ThreadPoolExecutor(max_workers=8) as pool:
                for tensors in pool.map(self._block, jobs):
                    result.update(tensors)
        return result

    def selected(self, layer, ids):
        return sub(self.get(*(self.experts[layer, e] for e in sorted(set(ids)))), f"layers.{layer}.")


def block(streams, t, cfg, kind, moe, state, selected=None):
    """Run one checkpoint layer. E is part of its preceding M or * layer."""
    discount = cfg["residual"]["wide_residual"]["retention"]["max_forget"]
    eps, limit = cfg["norm_eps"], cfg["squared_relu_tanh_clamp_scale"]

    def reader(connection, norm):
        return cpu.wide_read(streams, t[connection + ".read_logit"], t[norm + ".weight"], eps)

    if moe:
        shortcut = reader("shortcut_moe_reader", "shortcut_moe_pre_norm")
        gains, ids = cpu.route(
            F.linear(shortcut.float(), t["gate.weight"].float()), t["router_biases"], cfg["moe"]
        )
    if kind != "-":
        x = reader("attention_connection.reader", "attention_norm")
        a = sub(t, "attention.")
        if kind == "M":
            update, snapshots = cpu.gdp(x, a, cfg, state)
            state = snapshots[-1]
        elif kind == "*":
            q = cpu.linear(x, a, "wq").view(cfg["n_heads"], cfg["head_dim"])
            kv = torch.cat([cpu.linear(x, a, k) for k in ("wk", "wv")], -1)
            update = cpu.linear(state.attend(x, a, q, kv).view(1, -1), a, "wo")
        else:
            raise ValueError("Unknown mixer")
        streams = cpu.wide_write(streams, update, t, "attention_connection", discount)
    if moe or kind == "-":
        x = reader("ffn_connection.reader", "ffn_norm")
        base = "shared_experts" if moe else "ffn.ffn"
        hidden = cpu.activate(cpu.linear(x, t, base + ".w1"), limit, routed=False)
        update = cpu.linear(hidden, t, base + ".w2")
        if moe:
            local = selected(ids[0].tolist())
            routed, _ = fast.routed(shortcut, gains, ids, {**t, **local}, cfg)
            update = update.float() + routed.float()
        streams = cpu.wide_write(streams, update, t, "ffn_connection", discount)
    return streams, state


class TextTarget:
    def __init__(self, cfg, w, bank, capacity):
        self.cfg, self.bank, self.w = cfg, bank, w
        raw = bank.get(bank.core)
        self.norm = raw["norm.weight"]
        self.readout = raw["wide_residual_readout.read_logit"]
        self.layers = []
        for i, kind, moe in layer_plan(cfg):
            layer = fast.prepare(sub(raw, f"layers.{i}."))
            if not layer or ("gate.weight" in layer) != moe:
                raise ValueError(f"Wrong layer layout {i}")
            state = SparseHistory(capacity, cfg["dsa"]) if kind == "*" else None
            self.layers.append([i, kind, moe, layer, state])

    def step(self, token):
        streams = self.w["tok_embeddings.weight"][token].view(1, 1, -1).repeat(1, 3, 1)
        for layer in self.layers:
            i, kind, moe, t, state = layer
            streams, layer[4] = block(
                streams, t, self.cfg, kind, moe, state, lambda ids: self.bank.selected(i, ids)
            )
        return cpu.wide_read(streams, self.readout, self.norm, self.cfg["norm_eps"])


def generate(target, prompt, count):
    if not prompt or count < 3:
        raise ValueError("Need at least three generated tokens and a prompt")
    tokens, states = list(prompt), []
    for i in range(len(prompt) + count - 1):
        h = target.step(tokens[i])
        states.append(h)
        if i + 1 >= len(prompt):
            tokens.append(vocab.greedy(h, target.w["output.weight"]))
            print("generated", len(tokens) - len(prompt), tokens[-1], flush=True)
            if tokens[-1] == 2:
                break
    return tokens, torch.cat(states)


def smoke(root, name):
    """Two staged target layers tested independently. Never label this an acceptance trace."""
    model, lock = m5.fixture(name)
    cfg = model["config"]
    bank = TargetBank(root, name)
    streams = torch.randn(1, 3, cfg["dim"], generator=torch.Generator().manual_seed(512)).to(cpu.BF)
    result = {}
    for i, kind, moe in ((0, "M", False), (5, "*", True)):
        t = sub(bank.local, f"layers.{i}.")
        core = {k: v for k, v in t.items() if not k.startswith("experts.")}

        def selected(ids):
            if ids != lock["experts"]:
                raise ValueError("Changed known route")
            return bank.selected(5, ids)

        def run(weights):
            state = SparseHistory(1, cfg["dsa"]) if moe else None
            return block(streams, weights, cfg, kind, moe, state, selected)[0]

        expected = run(core)
        compare(run(fast.prepare(core)), expected)
        result[str(i)] = fingerprint(expected)
    return dict(
        model=name,
        layers=result,
        acceptance_measured=False,
        footprint=footprint(bank.entries),
        physical_layers=len(list(layer_plan(cfg))),
        fetched=bank.fetched,
    )


def run(root, name, prompt, count, cap):
    cfg, w, manifest = store.load(root, name)
    enc = vocab.tokenizer(root.parent / "tekken.json")
    seed = [1] + enc.encode_ordinary(prompt)
    bank = TargetBank(root, name, cap)
    start = perf_counter()
    target = TextTarget(cfg, w, bank, len(seed) + count)
    tokens, hidden = generate(target, seed, count)
    elapsed = perf_counter() - start
    del target
    ready = fast.prepare(w)
    trials = {str(depth): replay(tokens, hidden, len(seed), ready, cfg, depth=depth) for depth in (1, 2, 3)}
    trials["adaptive"] = replay(tokens, hidden, len(seed), ready, cfg, margin=1.0)
    return dict(
        model=name,
        revision=manifest["revision"],
        prompt=prompt,
        tokens=tokens,
        prompt_ids=seed,
        greedy_text=enc.decode(tokens[len(seed) :]),
        hidden_sha256=fingerprint(hidden),
        target_seconds=elapsed,
        downloaded=bank.fetched,
        verification=trials,
        acceptance_measured=all(t["summary"] is not None for t in trials.values()),
        range_sha256={p.name: h for p, h in bank.verified.items()},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("nano", "flash"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--prompt", default="1, 2,")
    cli.add_argument("--count", type=int, default=6)
    cli.add_argument("--fetch-target-bytes", type=int, default=0)
    args = cli.parse_args()
    if not __debug__ or args.output.exists() or args.fetch_target_bytes < 0:
        cli.error("Use assertions, a fresh report and a nonnegative byte budget")
    torch.set_num_threads(2)
    root = Path("staging/mistral5") / args.name
    with torch.inference_mode():
        report = (
            smoke(root, args.name)
            if args.smoke
            else run(root, args.name, args.prompt, args.count, args.fetch_target_bytes)
        )
        save(args.output, report)
