"""Private, offline CPU study of Flash router margins, rounding and TP8 reductions."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from vllm_cdna2.io import digest, save, sha
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5_flash import history, stream, tp8
from vllm_cdna2.models.mistral5_nano import ordered_fp32


def margins(keys, ids, alternate):
    """Report within-top-k and cutoff gaps separately. Stable ties favor lower IDs."""
    k = len(ids)
    if (
        keys.ndim != 1
        or not 1 < k < len(keys)
        or alternate.shape != keys.shape
        or not torch.isfinite(keys).all()
        or not torch.isfinite(alternate).all()
    ):
        raise ValueError("Invalid router keys")
    order = keys.argsort(descending=True, stable=True)
    if not torch.equal(order[:k], ids):
        raise ValueError("Changed router ranking")
    scores = keys[order[: k + 1]]
    gaps = scores[:-1] - scores[1:]
    other = alternate.argsort(descending=True, stable=True)[:k]
    return dict(
        internal=float(gaps[:-1].min()),
        cutoff=float(gaps[-1]),
        order_changed=not torch.equal(other, ids),
        set_changed=not torch.equal(other.sort().values, ids.sort().values),
    )


class Probe:
    """Observe one CPU execution. All trial values are discarded before the next operation."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.metrics = {}
        self.gates = {}
        self.label = None
        self.split = False
        self.cache = None

    def compare(self, key, ref, trial):
        if (
            ref.shape != trial.shape
            or ref.dtype != trial.dtype
            or not torch.isfinite(trial).all()
            or not torch.isfinite(ref).all()
        ):
            raise ValueError(f"Bad {key} comparison")
        delta = (trial.float() - ref.float()).abs()
        stats = self.metrics.setdefault(key, dict(calls=0, changed=0, total=0, max_abs=0, max_l2=0))
        stats["calls"] += 1
        stats["changed"] += int(torch.count_nonzero(delta))
        stats["total"] += ref.numel()
        stats["max_abs"] = max(stats["max_abs"], float(delta.max()))
        l2 = float(delta.norm() / ref.float().norm().clamp_min(1e-12))
        stats["max_l2"] = max(stats["max_l2"], l2)

    @contextmanager
    def observe(self):
        # Scope these substitutions to this single-threaded Python driver.
        rms, activate, step = cpu.rms, cpu.activate, cpu.gdp_step

        def norm(x, w, eps):
            result = rms(x, w, eps)
            y = x.double()
            alt = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * w.double()
            self.compare("rms", result, alt.to(cpu.BF))
            return result

        def clamp(x, limit, *, routed):
            result = activate(x, limit, routed=routed)
            y = limit * torch.tanh(x.double() / limit)
            alt = (y.to(cpu.BF) if routed else y).relu().square().to(cpu.BF)
            self.compare("routed" if routed else "dense", result, alt)
            return result

        def recurrent(*args):
            y, state = step(*args)
            other, memory = ordered_fp32.recurrent(*args)
            self.compare("gdp_output", y, other)
            self.compare("gdp_state", state, memory)
            return y, state

        with (
            patch.object(cpu, "rms", norm),
            patch.object(cpu, "activate", clamp),
            patch.object(cpu, "gdp_step", recurrent),
        ):
            yield

    def gate(self, x, t, moe):
        w, b = t["gate.weight"], t["router_biases"].float()
        logits = x.float() @ w.float().T
        gains, ids = cpu.route(logits, b, moe)
        if moe["router_bias_space"] != "logit":
            raise ValueError("Expected Flash logit-space bias")
        keys = logits[0] + b
        alt = x[0].double() @ w.double().T + b.double()
        self.gates[self.label] = dict(
            fp64=margins(keys, ids[0], alt), bf16=margins(keys, ids[0], logits[0].to(cpu.BF).float() + b)
        )
        return gains, ids

    def collective(self, name, outputs):
        full, serial, tree = outputs
        for order, partial in (("serial", serial), ("tree", tree)):
            self.compare(name + "_" + order, full, partial)
            self.compare(name + "_" + order + "_bf16", full.to(cpu.BF), partial.to(cpu.BF))

    def linear(self, x, t, key):
        y = cpu.linear(x, t, key)
        if self.split and key.startswith(("ffn.ffn.", "shared_experts.")):
            out = tp8.projection(x, key, t[key + ".weight"])
            if not torch.equal(out[0].to(cpu.BF), y):
                raise ValueError("Changed reference FFN")
            if key.endswith(".w2"):
                self.collective("ffn", out)
        if self.cache is not None:
            op = key.removeprefix("attention.")
            if op == "wq":
                self.query = y.view(self.cfg["n_heads"], -1)
            elif op == "wk":
                self.key = y
            elif op == "wv" and key.startswith("attention."):
                self.cache.append(torch.cat((self.key, y), dim=-1))
            elif op == "wo":
                rows = torch.cat(self.cache)
                if rows.dtype == torch.uint8:
                    rows = cpu.unpack_rows(rows)
                k, v = rows.double().chunk(2, -1)
                scores = self.query.double() @ k.T / self.cfg["head_dim"] ** 0.5
                trial = (scores.softmax(-1) @ v).to(cpu.BF).reshape_as(x)
                self.compare("mtp_attention" if key.startswith("attention.") else "attention", x, trial)
        return y

    def expert_slots(self, x, ids, experts, up, down, limit):
        out = cpu.expert_slots(x, ids, experts, up, down, limit)
        if self.split:
            for j, e in enumerate(experts):
                result = tp8.expert(x, e, (up[0][j], up[1][j]), (down[0][j], down[1][j]), limit)
                self.collective("expert", result)
                self.compare("expert_vs_eager", out[:, j], result[0].to(cpu.BF))
        return out


def run_target(data, reference):
    cfg, weights, bank, trace, hidden = data
    probe = Probe(cfg)
    core = history.Core(bank)
    routes = [{} for _ in trace["rows"]]
    inputs = [
        weights["tok_embeddings.weight"][r["input_id"]].view(1, 1, -1).repeat(1, 3, 1) for r in trace["rows"]
    ]
    checked = 0
    with probe.observe():
        for i, kind, moe in target.layer_plan(cfg):
            t = core.layer(i)
            state = [] if kind == "*" else None
            for pos, x in enumerate(inputs):
                label = f"{pos}.{i}"
                probe.label = label
                probe.cache = state if kind == "*" else None
                probe.split = pos == 0

                def select(ids, layer=i, p=pos, key=label):
                    if ids != reference[key + ".ids"].tolist():
                        raise ValueError(f"Changed route at {key}")
                    routes[p][str(layer)] = ids
                    return ids, bank.selected(layer, ids)

                y, state = history._control(x, t, cfg, kind, moe, state, select, ops=probe)
                if not torch.equal(y, reference[label]):
                    raise ValueError(f"Changed residual at {label}")
                inputs[pos] = y
                checked += 1
            del t
            print("Checked layer", i, flush=True)
    for pos, x in enumerate(inputs):
        y = cpu.wide_read(
            x, core.get("wide_residual_readout.read_logit"), core.get("norm.weight"), cfg["norm_eps"]
        )
        if digest(routes[pos]) != trace["rows"][pos]["routes"] or not torch.equal(y, hidden[pos : pos + 1]):
            raise ValueError("Changed Flash readout")
        head = weights["output.weight"]
        scores = vocab.logits(y, head, tp=tp8.RANKS)
        if not torch.equal(scores, vocab.logits(y, head)) or vocab.distributed_topk(scores[0], 1, tp8.RANKS)[
            1
        ].item() != int(scores.argmax()):
            raise ValueError("Changed TP8 vocabulary scores")
    stream.check_ranges(bank, trace)
    return dict(layers=checked, metrics=probe.metrics, gates=probe.gates)


def run_draft(root):
    cfg, weights, _ = store.load(root, "flash")
    probe = Probe(cfg)
    probe.cache = []
    probe.split = True
    control = draft.inputs(cfg)
    with probe.observe():
        for pos in range(cfg["mtp"]["depth"]):
            probe.label = str(pos)
            prepared = draft.prepare(*control, weights, cfg, ops=probe)
            control = draft.finish(prepared, weights, cfg, ops=probe)
            if not torch.equal(torch.cat(probe.cache), control[-1]):
                raise ValueError("Changed draft cache")
    return dict(metrics=probe.metrics, gates=probe.gates)


@torch.inference_mode()
def run(root, folder, manifest, reference, checksum):
    if sha(reference) != checksum:
        raise ValueError("Changed layer checkpoint")
    with safe_open(str(reference), framework="pt", device="cpu") as f:
        if f.metadata() != {"manifest": manifest}:
            raise ValueError("Unbound layer checkpoint")
        values = {k: f.get_tensor(k) for k in f.keys()}
    layout = tp8.plan(root)
    draft_result = run_draft(root)
    print("Checked draft", flush=True)
    data = stream.inputs(root, folder, manifest)
    return dict(
        manifest=manifest,
        reference=checksum,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        layout=layout,
        draft=draft_result,
        target=run_target(data, values),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("history", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--manifest", required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh private output")
    save(args.output, run(args.root, args.history, args.manifest, args.reference, args.sha256))
