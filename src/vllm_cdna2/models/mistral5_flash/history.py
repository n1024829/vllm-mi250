"""Generate bounded Flash CPU target histories for later speculative replay."""

import argparse
import time
from pathlib import Path

import torch

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5.mistral5_context import SparseHistory
from vllm_cdna2.models.mistral5.mistral5_probe import fingerprint, sub
from vllm_cdna2.models.mistral5_flash.ranges import stage_core

MAX_POSITIONS = 64
SCORE_TOLERANCE = 1e-4


class Core:
    """Keep only one large shared range mapped between layers, including on Windows."""

    def __init__(self, bank, wait=0):
        self.bank = bank
        self.deadline = time.monotonic() + wait
        if not wait:
            stage_core(bank)
        specs = target.ranges({k: v for k, v in bank.core.items() if k not in bank.local})
        self.locations = {k: s for s in specs for k in s[3]}
        self.current = self.tensors = None

    def get(self, key):
        if key in self.bank.local:
            return self.bank.local[key]
        spec = self.locations[key]
        if self.current is not spec:
            self.tensors = self.current = None
            file, offset, length, _ = spec
            # Wait only for an independent stager's atomic sidecar, never map a partial range.
            while not (self.bank.root / f"{file[:18]}-{offset}-{length}.json").exists():
                if time.monotonic() >= self.deadline:
                    raise FileNotFoundError(f"Missing verified core range at {file} {offset}")
                time.sleep(1)
            self.tensors = self.bank._block(spec)
            self.current = spec
        return self.tensors[key]

    def layer(self, i):
        prefix = f"layers.{i}."
        return {k[len(prefix) :]: self.get(k) for k in self.bank.core if k.startswith(prefix)}


def _control(streams, t, cfg, kind, moe, state, route, *, ops=cpu):
    """Eager BF16 layers with independent, chronological attention and packed experts."""
    arithmetic = getattr(ops, "arithmetic", cpu)
    eps = cfg["norm_eps"]
    retention = cfg["residual"]["wide_residual"]["retention"]["max_forget"]
    limit = cfg["squared_relu_tanh_clamp_scale"]

    def reader(key, norm):
        return arithmetic.wide_read(streams, t[key + ".read_logit"], t[norm + ".weight"], eps)

    if moe:
        x = reader("shortcut_moe_reader", "shortcut_moe_pre_norm")
        if ops is cpu:
            weights, ids = cpu.route(x.float() @ t["gate.weight"].float().T, t["router_biases"], cfg["moe"])
        else:
            weights, ids = ops.gate(x, t, cfg["moe"])
        experts, local = route(ids[0].tolist()) if callable(route) else route
        if ids[0].tolist() != experts:
            raise ValueError("Changed expert order")
        latent = ops.linear(x, t, "routed_expert_down_proj")
        up, down = (cpu.bank(local, experts, p) for p in (1, 2))
        words = ops.expert_slots(latent, ids, experts, up, down, limit)
        mixed = (
            (words.float() * weights[..., None]).sum(1).to(cpu.BF)
            if arithmetic is cpu
            else arithmetic.mix(words, weights)
        )
        normed = arithmetic.rms(mixed, t["routed_expert_norm.weight"], eps)
        routed = ops.linear(normed, t, "routed_expert_up_proj")
    if kind != "-":
        qx = reader("attention_connection.reader", "attention_norm")
        a = sub(t, "attention.")
        if kind == "M":
            update, snapshots = arithmetic.gdp(qx, a, cfg, state, project=ops.linear)
            state = snapshots[-1]
        else:
            q = ops.linear(qx, a, "wq").view(cfg["n_heads"], cfg["head_dim"]).float()
            row = torch.cat((ops.linear(qx, a, "wk"), ops.linear(qx, a, "wv")), dim=1)
            state.append(cpu.fp8_rows(row))
            keys, values = cpu.unpack_rows(torch.cat(state)).chunk(2, dim=1)
            if arithmetic is cpu:
                probs = (q @ keys.T / cfg["head_dim"] ** 0.5).softmax(-1)
                attended = (probs @ values).to(cpu.BF)
            else:
                attended = arithmetic.attention(q, keys, values)
            update = ops.linear(attended.reshape(1, -1), a, "wo")
        streams = arithmetic.wide_write(streams, update, t, "attention_connection", retention)
    if kind == "-" or moe:
        x = reader("ffn_connection.reader", "ffn_norm")
        key = "shared_experts" if moe else "ffn.ffn"
        inner = arithmetic.activate(ops.linear(x, t, key + ".w1"), limit, routed=False)
        y = ops.linear(inner, t, key + ".w2")
        if moe:
            y = y.float() + routed.float()
        streams = arithmetic.wide_write(streams, y, t, "ffn_connection", retention)
    return streams, state


class Flash:
    def __init__(self, bank, cfg, embedding, wait=0):
        self.bank, self.cfg, self.embedding = bank, cfg, embedding
        self.core = Core(bank, wait)
        self.position = 0
        self.states = {}
        for i, kind, _ in target.layer_plan(cfg):
            if kind == "*":
                self.states[i] = (SparseHistory(MAX_POSITIONS, cfg["dsa"]), [])
            else:
                self.states[i] = (None, None)

    def step(self, token, position, *, observe=None):
        if (
            position != self.position
            or not 0 <= position < MAX_POSITIONS
            or not 0 <= token < len(self.embedding)
        ):
            raise ValueError("Noncausal Flash position or invalid input ID")
        x = self.embedding[token].view(1, 1, -1).repeat(1, 3, 1)
        y = x.clone()
        routes = {}
        for i, kind, moe in target.layer_plan(self.cfg):
            state, control = self.states[i]
            raw = self.core.layer(i)
            if ("gate.weight" in raw) != moe:
                raise ValueError(f"Wrong layer layout at layer {i}")
            selected = []

            def select(ids):
                local = self.bank.selected(i, ids)
                selected.append((ids, local))
                routes[str(i)] = ids
                return local

            x, state = target.block(x, fast.prepare(raw), self.cfg, kind, moe, state, select)
            y, control = _control(y, raw, self.cfg, kind, moe, control, selected[0] if moe else None)
            if not torch.equal(x, y) or not torch.isfinite(y).all():
                raise ValueError(f"Flash history mismatch at position {position}, layer {i}")
            if observe is not None:
                observe(i, x, routes.get(str(i)))
            self.states[i] = (state, control)
            del raw
        norm = self.core.get("norm.weight")
        weights = self.core.get("wide_residual_readout.read_logit")
        self.position += 1
        return cpu.wide_read(x, weights, norm, self.cfg["norm_eps"]), digest(routes)


def decision(hidden, weight, *, schema=2):
    """Compare the tiled vocabulary head with an independent matrix-vector scan."""
    logits = vocab.logits(hidden, weight)[0]
    ref = torch.cat([torch.mv(rows.float(), hidden[0].float()) for rows in weight.split(512)])
    if not torch.isfinite(ref).all():
        raise ValueError("Nonfinite reference score")
    token = int(logits.argmax())
    # Schema 1 used FP32 normalization. Preserve its exact fixture digests.
    scores = (logits.double() if schema == 2 else logits).log_softmax(0)
    reference = ref.double().log_softmax(0)
    error = float((reference - scores).abs().max())
    if token != int(ref.argmax()) or not error <= SCORE_TOLERANCE:
        raise ValueError("Flash token or vocabulary score mismatch")
    return dict(token=token, logprob=float(scores[token]), reference=float(reference[token]), max_error=error)


def generate(model, seed, count, weight, journal=None, *, schema=2):
    if not seed or not 3 <= count or len(seed) + count - 1 > MAX_POSITIONS:
        raise ValueError("Need a nonempty prompt and at least three decisions within the position limit")
    tokens, hidden, rows = journal.restore(model, seed) if journal else (list(seed), [], [])
    if len(rows) > len(seed) + count - 1 or len(tokens) != max(len(seed), len(rows) + 1):
        raise ValueError("Inconsistent Flash continuation length")
    for pos in range(len(rows), len(seed) + count - 1):
        if len(tokens) > len(seed) and tokens[-1] == 2:
            break
        h, routes = model.step(tokens[pos], pos)
        hidden.append(h)
        row = dict(position=pos, input_id=tokens[pos], routes=routes, hidden=fingerprint(h))
        if pos >= len(seed) - 1:
            choice = decision(h, weight, schema=schema)
            row.update(next_position=pos + 1, **choice)
            tokens.append(choice["token"])
        rows.append(row)
        if journal:
            journal.save(model, tokens, hidden, rows)
        print(f"Verified Flash position {pos}", flush=True)
    if len(tokens) - len(seed) < 3:
        raise ValueError("EOS left no complete draft verification window")
    return tokens, torch.cat(hidden), rows


@torch.inference_mode()
def run(root, out, *, prompt="1", count=3, budget=0, expected=None, wait=0, resume=None):
    from safetensors.torch import load_file, save_file

    if (
        type(wait) is not int
        or not 0 <= wait <= 7200
        or type(budget) is not int
        or budget < 0
        or not 3 <= count <= MAX_POSITIONS
        or not 1 <= len(prompt) <= 256
    ):
        raise ValueError("Invalid Flash history settings")
    report = out / "manifest.json"
    tensor = out / "history.safetensors"
    schema = 2
    if expected is not None:
        if budget or wait or resume is not None or sha(report) != expected:
            raise ValueError("Verification requires the original digest and offline mode")
        schema = read(report)["schema"]
        if type(schema) is not int or schema not in (1, 2):
            raise ValueError("Unsupported Flash history schema")
    elif out.exists():
        raise FileExistsError("Use a fresh fixture directory")
    cfg, w, manifest = store.load(root, "flash")
    enc = vocab.tokenizer(root.parent / "tekken.json")
    seed = [1] + enc.encode_ordinary(prompt)
    if (
        len(seed) + count - 1 > MAX_POSITIONS
        or not cfg["dsa"]["fp8_kv_cache"]
        or MAX_POSITIONS > min(cfg["dsa"]["topk"], cfg["mtp"]["dsa"]["topk"])
    ):
        raise ValueError("Unsupported Flash prompt or sparse history")
    head, embedding = w["output.weight"], w["tok_embeddings.weight"]
    del w
    if (
        head.shape != embedding.shape
        or head.shape != (enc.n_vocab, cfg["dim"])
        or head.dtype != cpu.BF
        or embedding.dtype != cpu.BF
    ):
        raise ValueError("Unexpected Flash vocabulary")
    bank = target.TargetBank(root, "flash", budget)
    if (manifest["revision"], manifest["model"]) != (bank.lock["revision"], bank.lock["id"]):
        raise ValueError("Flash target and draft mismatch")
    model = Flash(bank, cfg, embedding, wait)
    journal = None
    if resume is not None:
        from vllm_cdna2.models.mistral5 import mistral5_context
        from vllm_cdna2.models.mistral5_flash import journal as checkpoint
        from vllm_cdna2.models.mistral5_flash import ranges
        from vllm_cdna2.models.mistral5_flash.journal import Journal

        if out.resolve() == resume.resolve() or out.resolve() in resume.resolve().parents:
            raise ValueError("Keep checkpoint and final fixture directories separate")
        journal = Journal(
            resume,
            [
                manifest,
                bank.lock,
                seed,
                count,
                store.TEKKEN,
                str(torch.__version__),
                torch.get_num_threads(),
                sha(Path(__file__)),
                [
                    sha(module.__file__)
                    for module in (checkpoint, ranges, target, store, cpu, fast, vocab, mistral5_context)
                ],
            ],
        )
    tokens, hidden, rows = generate(model, seed, count, head, journal, schema=schema)
    if expected is None:
        out.mkdir(parents=True)
        save_file({"hidden": hidden.contiguous()}, str(tensor))
    result = dict(
        schema=schema,
        threads=torch.get_num_threads(),
        torch_version=str(torch.__version__),
        model=manifest["model"],
        revision=manifest["revision"],
        draft=digest(manifest),
        tokenizer=store.TEKKEN,
        target_lock=digest(bank.lock),
        prompt_ids=seed,
        count=count,
        tokens=tokens,
        rows=rows,
        hidden_sha256=sha(tensor),
        ranges={p.name: h for p, h in bank.verified.items()},
        acceptance_measured=False,
    )
    if expected is not None and digest(result) != digest(read(report)):
        raise ValueError("Flash history failed offline verification")
    saved = load_file(str(tensor), device="cpu")
    if (
        set(saved) != {"hidden"}
        or saved["hidden"].dtype != cpu.BF
        or not torch.equal(saved["hidden"], hidden)
    ):
        raise ValueError("Flash hidden-state mismatch")
    if expected is None:
        save(report, result)
    return result, hidden


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prompt", default="1")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2, choices=range(1, 17))
    parser.add_argument("--fetch-target-bytes", type=int, default=0)
    parser.add_argument(
        "--wait-core-seconds",
        type=int,
        default=0,
        help="Wait for a separate core stager. Reserve this process's budget only for routed experts.",
    )
    parser.add_argument("--verify", metavar="MANIFEST_SHA256")
    parser.add_argument("--resume", type=Path, help="Save or restore a private token-boundary checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    output, _ = run(
        args.root,
        args.out,
        prompt=args.prompt,
        count=args.count,
        budget=args.fetch_target_bytes,
        expected=args.verify,
        wait=args.wait_core_seconds,
        resume=args.resume,
    )
    print("Flash CPU history", sha(args.out / "manifest.json"), "positions", len(output["rows"]))
