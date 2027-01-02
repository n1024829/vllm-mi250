"""Experimental single-token, two-slot Flash target graph. No serving registration."""

import torch
import torch.distributed as dist

from vllm_cdna2.models.inkling2.draft_cpu import local_pair
from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5.mistral5_probe import sub
from vllm_cdna2.models.mistral5_flash import attention_graph as attention
from vllm_cdna2.models.mistral5_flash import gdp_graph as gdp
from vllm_cdna2.models.mistral5_flash import gdp_tp8, router_graph
from vllm_cdna2.models.mistral5_flash.expert_graph import LATENT, RANKS, SLOTS, WIDTH, partial
from vllm_cdna2.models.mistral5_flash.mi250 import contribution
from vllm_cdna2.models.mistral5_flash.rank_graphs import DIM
from vllm_cdna2.models.mistral5_flash.vocab_graph import ROWS, VOCAB, winner
from vllm_cdna2.models.mistral5_nano import ordered_fp32, vocab_head


def fp32(x, w):
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch

    n, k = w.shape
    params = model.schedule(n, k, "bf16", 1)
    out = x.new_empty((1, n), dtype=torch.float32)
    launch.ops.gemv[(1, n // params["BN"])](x, w, x, x, out, FP32_PARTIAL=True, **params, **launch.OPTIONS)
    return out


def shortcut_rms(x, weight, *, split_root=False):
    """Optionally round the FP32 root before inversion as in the CPU control."""
    if not split_root:
        return cpu.rms(x, weight)
    x = x.float()
    root = torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-5)
    return (x * root.reciprocal() * weight.float()).bfloat16()


class FFN:
    def __init__(self, t, moe, limit, tables, *, split_root=False, ordered_w2=False):
        self.ordered_w2 = ordered_w2
        self.split_root = split_root
        self.t = {k: v for k, v in t.items() if not k.startswith("attention")}
        self.moe, self.tables = moe, tables
        self.factors = t["ffn_connection.reader.read_logit"].cpu().float().sigmoid().bfloat16().cuda()
        self.gains = ordered_fp32.coefficients(
            t["ffn_connection.writer.write_logit"].cpu(),
            t["ffn_connection.writer.discount.retention_logit"].cpu(),
            limit,
        ).cuda()
        base = "shared_experts" if moe else "ffn.ffn"
        self.first = t[base + ".w1.weight"]
        self.second = t[base + ".w2.weight"]
        if moe:
            self.short = t["shortcut_moe_reader.read_logit"].cpu().float().sigmoid().bfloat16().cuda()
            self.up, self.down = [
                (t[f"experts.w{i}.weight"], t[f"experts.w{i}.weight_scale"]) for i in (1, 2)
            ]

    def experts(self, shortcut):
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        t = self.t
        logits = fp32(shortcut, t["gate.weight"])
        gains, ids = router_graph.select(logits, t["router_biases"], fused=True)
        latent = gdp.linear(shortcut, t["routed_expert_down_proj.weight"])
        prepared = torch.empty_like(latent)
        launch.prepare(latent, self.tables[1], prepared)
        up = latent.new_empty((SLOTS, WIDTH), dtype=torch.float32)
        partial(prepared, self.up, ids, up, SLOTS)
        active = latent.new_empty((SLOTS, WIDTH))
        launch.prepare(up.bfloat16(), self.tables[1], active, activate=True)
        down = latent.new_empty((SLOTS, LATENT), dtype=torch.float32)
        partial(active, self.down, ids, down, 1)
        return down, ids, gains

    def step(self, before, streams):
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        t = self.t
        x = cpu.rms((streams.float() * self.factors.float()[:, None]).sum(1).bfloat16(), t["ffn_norm.weight"])
        up = gdp.linear(x, self.first)
        active = torch.empty_like(up)
        launch.prepare(up, self.tables[0], active, activate=True, mx=False)
        common = (gdp.ordered_partial if self.ordered_w2 else fp32)(active, self.second)
        ids = None
        if self.moe:
            shortcut = shortcut_rms(
                (before.float() * self.short.float()[:, None]).sum(1).bfloat16(),
                t["shortcut_moe_pre_norm.weight"],
                split_root=self.split_root,
            )
            slots, ids, gains = self.experts(shortcut)
            combined = torch.cat((slots.flatten(), common.flatten()))
            dist.all_reduce(combined)
            common = combined[-DIM:].view(1, DIM).bfloat16()
            slots = combined[:-DIM].view(1, SLOTS, LATENT).bfloat16()
            mixed = (slots.float() * gains[..., None]).sum(1).bfloat16()
            norm = cpu.rms(mixed, t["routed_expert_norm.weight"])
            routed = gdp.linear(norm, t["routed_expert_up_proj.weight"])
            update = common.float() + routed.float()
        else:
            dist.all_reduce(common)
            update = common.bfloat16()
        return ordered_fp32.write(streams, update, self.gains), ids


def validate(cfg):
    gdp.validate(cfg)
    plan = list(target.layer_plan(cfg))
    if (
        sum(k == "M" for _, k, _ in plan) != 40
        or sum(k == "*" for _, k, _ in plan) != 12
        or sum(moe for _, _, moe in plan) != 36
        or sum(k == "-" for _, k, _ in plan) != 4
        or cfg["moe"]["router_bias_space"] != "logit"
        or cfg["moe"]["routed_scale"] != 3.16
        or cfg["moe"]["num_experts_per_tok"] != SLOTS
        or cfg["moe"]["num_experts"] != 512
        or cfg["n_heads"] != 32
        or cfg["head_dim"] != 256
        or cfg["vocab_size"] != VOCAB
        or not cfg["dsa"]["fp8_kv_cache"]
        or cfg["dsa"]["topk"] < attention.PAGE
        or cfg["squared_relu_tanh_clamp_scale"] != 16.0
    ):
        raise ValueError("Unexpected Flash graph layout")
    return plan


class Target:
    """The host updates only a token and slot metadata. Captures contain all 92 operations."""

    def __init__(
        self, weights, cfg, rank, *, shard_gdp=False, cache_head=False, split_root=False, ordered_prefix=False
    ):
        plan = validate(cfg)
        self.rank = rank
        self.embedding = weights["tok_embeddings.weight"]
        self.head = torch.nn.Module()
        self.head.register_buffer("weight", weights["output.weight"])
        self.mode = vocab_head.CACHED_FP32 if cache_head else vocab_head.OFF
        vocab_head.prepare(self.head, self.mode)
        self.factors = weights["wide_residual_readout.read_logit"].cpu().float().sigmoid().bfloat16().cuda()
        self.norm = weights["norm.weight"]
        self.pairs = torch.empty((RANKS, 2), dtype=torch.float32, device="cuda")
        self.token = torch.zeros(1, dtype=torch.long, device="cuda")
        self.slot = torch.zeros_like(self.token)
        self.pos = torch.zeros_like(self.token)
        limit = cfg["residual"]["wide_residual"]["retention"]["max_forget"]
        tables = [fast.activation_table(routed=value).cuda() for value in (False, True)]
        self.layers = []
        self.route_layers = []
        for i, kind, moe in plan:
            t = sub(weights, f"layers.{i}.")
            mixer = None
            # Only the dense prefix before the first routed block is under test.
            ordered = ordered_prefix and not self.route_layers and not moe
            if kind == "M":
                if shard_gdp:
                    mixer = gdp_tp8.Sharded(t, cfg, rank, capture=False, ordered_keys=ordered)
                else:
                    mixer = gdp.LayerZero(t, cfg, fused=False, capture=False, ordered_keys=ordered)
                mixer.src = mixer.dst = self.slot
            elif kind == "*":
                mixer = attention.Attention(t, limit, capture=False)
            ffn = (
                FFN(t, moe, limit, tables, split_root=split_root, ordered_w2=ordered)
                if moe or kind == "-"
                else None
            )
            self.layers.append((mixer, ffn))
            if moe:
                self.route_layers.append(str(i))

    def clear(self):
        for mixer, _ in self.layers:
            if isinstance(mixer, gdp.LayerZero):
                mixer.clear()
            elif mixer is not None:
                mixer.pages.cache.zero_()
        self.last_slot = None
        self.ends = [0, 0]
        self.stopped = [False, False]

    def step(self):
        emb = contribution(self.embedding, self.token, self.rank)
        dist.all_reduce(emb)
        streams = emb[:-1].bfloat16().view(1, 1, DIM).expand(1, 3, DIM)
        routes = []
        for mixer, ffn in self.layers:
            before = streams
            if mixer is not None:
                mixer.streams = streams
                if isinstance(mixer, gdp.LayerZero):
                    streams = mixer.step()
                else:
                    m = mixer.batch
                    m.slots.copy_(self.slot * attention.PAGE + self.pos)
                    m.ends.copy_(self.pos + 1)
                    m.requests.copy_(self.slot)
                    streams = mixer.step()[-1]
            if ffn is not None:
                streams, ids = ffn.step(before, streams)
                if ids is not None:
                    routes.append(ids)
        hidden = cpu.rms((streams.float() * self.factors.float()[:, None]).sum(1).bfloat16(), self.norm)
        logits = vocab_head.logits(hidden, self.head, self.mode)
        score, token = local_pair(logits, self.rank * ROWS, ROWS)
        dist.all_gather_single(self.pairs, torch.stack((score, token.float()), dim=1))
        return hidden, torch.cat(routes), logits, winner(self.pairs)[1]

    def capture(self):
        self.clear()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        stream.synchronize()
        dist.barrier()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = self.step()
        dist.barrier()
        self.clear()
        self.replays = 0

    def decode(self, token, slot):
        if type(token) is not int or token not in range(VOCAB):
            raise ValueError("Invalid token")
        return self._replay(slot, token)

    def advance(self, slot):
        """Reuse only this slot's most recent greedy result on the device."""
        if slot != self.last_slot:
            raise ValueError("No current decision for this slot")
        return self._replay(slot, None)

    def _replay(self, slot, token):
        if type(slot) is not int or slot not in range(2):
            raise ValueError("Invalid slot")
        if self.stopped[slot]:
            raise ValueError("Request already stopped")
        pos = self.ends[slot]
        if pos >= attention.PAGE:
            raise ValueError("Short target graph capacity exceeded")
        if token is None:
            self.token.copy_(self.outputs[-1])
        else:
            self.token.fill_(token)
        self.slot.fill_(slot)
        self.pos.fill_(pos)
        self.graph.replay()
        self.ends[slot] += 1
        self.last_slot = slot
        self.replays += 1
        return self.outputs

    def commit(self, slot, decision):
        """Mark EOS only for an accepted generated decision, never for a prompt ID."""
        if type(slot) is not int or slot not in range(2) or not self.ends[slot] or self.stopped[slot]:
            raise ValueError("Inactive request")
        if type(decision) is not int or decision not in range(VOCAB):
            raise ValueError("Invalid generated token")
        self.stopped[slot] = decision == 2
