"""Run the staged AMD Python model on CPU. Substitute only runtime/device primitives."""

import ast
from types import SimpleNamespace as NS
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from .backend import stock_module
from .draft_cpu import local_pair
from .runtime import verified_site


def rms(x, weight, eps, dtype=torch.bfloat16):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * weight.float()).to(dtype)


def fused(x, residual, weight, eps):
    total = residual.float() + x
    residual.copy_(total)
    x.copy_(rms(total, weight, eps))


def rotary(x, positions, cache):
    cos, sin = cache[positions, None].chunk(2, -1)
    a, b = x.float().chunk(2, -1)
    x.copy_(torch.cat((a * cos - b * sin, b * cos + a * sin), -1))


def qk(x, pos, qw, kw, cache, nq, nk, eps):
    q, k, _ = x.view(len(x), -1, len(qw)).split([nq, nk, nk], 1)
    for tensor, weight in ((q, qw), (k, kw)):
        tensor.copy_(rms(tensor, weight, eps))
        rotary(tensor, pos, cache)


def gate(raw, state):
    update, candidate, out = raw.bfloat16().chunk(3, -1)
    ratio = update.float().sigmoid().bfloat16()
    return ratio * state + (1 - ratio) * candidate.float().tanh().bfloat16(), out.float().tanh().bfloat16()


def cap(a, b, limit):
    return (((a + b).float() / limit).tanh() * limit).bfloat16()


def dspark_argmax(base, bias, softcap, valid):
    return local_pair(cap(base, bias, softcap), 0, valid)[1].long()


def linear(width, rows, bias=False, prefix=""):
    parts = rows if isinstance(rows, list) else [rows]
    module = nn.Linear(width, sum(parts), bias=bias)

    def load(param, tensor, shard):
        i = "qkv".index(shard) if isinstance(shard, str) else shard
        param.split(parts)[i].copy_(tensor)

    if len(parts) > 1:
        module.weight.weight_loader = load
    return module


def write(layer, k, v, cache, slots):
    valid = slots >= 0
    page = cache.size(2)
    cache[slots[valid] // page, :, slots[valid] % page] = torch.cat([k[valid], v[valid]], -1)


def attention(q, k, v, out, *, block_table, cache_seqlens, cu_seqlens_q, block, window, num_splits):
    for i, end in enumerate(cache_seqlens.tolist()):
        start = max(0, end - window) if window else 0
        rows = slice(i * block, (i + 1) * block)
        keys, values = [a[block_table[i]].flatten(0, 1)[start:end].transpose(0, 1).float() for a in (k, v)]
        value = F.scaled_dot_product_attention(q[rows].transpose(0, 1).float(), keys, values, enable_gqa=True)
        out[rows].copy_(value.transpose(0, 1).reshape(block, -1))


class CpuDraft:
    def __init__(self, site, config, weights, embed, head, *, attention_fn=attention):
        verified_site(site)
        self.md = {}
        source = site / "cdna2_inkling/dspark.py"
        tree = ast.parse(stock_module(source.parent, source.name))
        tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
        c = NS(**config, draft_block_size=config["block_size"])
        scheduler = NS(max_num_seqs=2)
        engine = NS(
            quant_config=None,
            scheduler_config=scheduler,
            model_config=NS(max_model_len=4096),
            speculative_config=NS(
                draft_model_config=NS(hf_config=c), num_speculative_tokens=c.draft_block_size - 1
            ),
        )

        def rope(d, max_position, rope_parameters, dtype):
            phase = torch.arange(max_position).float()[:, None] / (
                rope_parameters["rope_theta"] ** (torch.arange(d // 2).float() * (2 / d))
            )
            return NS(cos_sin_cache=torch.cat([phase.cos(), phase.sin()], -1))

        def mix(x, alpha, w, eps):
            t = sum(x[:, i].float() * weight.float() for i, weight in enumerate(alpha))
            result = rms(t, w, eps)
            self.mixes.append(result)
            return result

        env = dict(
            torch=torch,
            nn=nn,
            cast=cast,
            Inkling2DSparkConfig=NS,
            Inkling2DSparkSpeculatorConfig=object,
            get_tensor_model_parallel_world_size=lambda: 1,
            get_tensor_model_parallel_rank=lambda: 0,
            tensor_model_parallel_all_reduce=lambda x: x,
            tensor_model_parallel_all_gather=lambda x: x,
            ReplicatedLinear=linear,
            MergedColumnParallelLinear=linear,
            RowParallelLinear=linear,
            QKVParallelLinear=lambda h, d, q, k, **kw: linear(h, [q * d, k * d, k * d], **kw),
            get_current_vllm_config=lambda: engine,
            get_forward_context=lambda: NS(attn_metadata=self.md),
            default_weight_loader=lambda p, t: p.copy_(t),
            get_rope=rope,
            TritonAttentionBackend=object,
            TritonAttentionImpl=object,
            TritonAttentionMetadata=object,
            plan_decode_attention=lambda *a: 1,
            Attention=lambda *a, prefix, **kw: NS(layer_name=prefix, impl=NS(do_kv_cache_update=write)),
            rms_norm=rms,
            fused_add_rms_norm=fused,
            canonicalize_singleton_dim_strides=lambda x: x,
            qk_norm_rope_=qk,
            rope_=rotary,
            block_decode_attention=attention_fn,
            mix_rmsnorm=mix,
            silu_and_mul=lambda x: (F.silu(x.float().chunk(2, -1)[0]) * x.float().chunk(2, -1)[1]).bfloat16(),
            add_softcap=cap,
            markov_gate=gate,
            dspark_argmax=dspark_argmax,
        )
        # Keep device modules out of sys.modules, including during the real target replay.
        import __future__

        exec(compile(tree, str(source), "exec", flags=__future__.annotations.compiler_flag), env)
        dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            draft = env["Inkling2DSparkModel"](vllm_config=engine)
        finally:
            torch.set_default_dtype(dtype)
        if draft.load_weights(weights.items()) != set(dict(draft.named_parameters())):
            raise ValueError("Incomplete staged AMD loader mapping")
        draft.model.embed_tokens = nn.Embedding.from_pretrained(embed.weight)
        draft.lm_head = NS(weight=head)
        draft.attach_target(NS(model=NS(embed_norm=embed.embed_norm)))
        self.draft = draft

    def __call__(self, taps, anchor, *, first_logits=False):
        self.mixes = []
        m, c = self.draft, self.draft.config
        length = len(taps)
        block = c.draft_block_size
        ids = torch.tensor([anchor] + [0] * (block - 1))
        positions = torch.arange(length + block)
        pages = (len(positions) + 15) // 16
        for layer in m.model.layers:
            attn = layer.self_attn.attn
            attn.kv_cache = taps.new_zeros(pages, c.num_key_value_heads, 16, 2 * c.head_dim)
            self.md[attn.layer_name] = NS(
                slot_mapping=positions[length:],
                block_table=torch.arange(pages)[None],
                seq_lens=torch.tensor([len(positions)]),
            )
        trace = {"embedding": m.model.embed_block(ids)}
        m.precompute_and_store_context_kv(
            taps.flatten(1), positions[:length], [positions[:length]] * len(m.model.layers)
        )
        hidden = m(ids, positions[length:])[1:]
        trace["hidden"] = hidden
        for i, layer in enumerate(m.model.layers):
            trace[f"layers.{i}.mix"] = self.mixes[i]
            cache = layer.self_attn.attn.kv_cache
            trace[f"layers.{i}.keys"] = cache.transpose(1, 2).flatten(0, 1)[: len(positions), :, : c.head_dim]
        f = m.compute_f_rnn(taps[-1:].flatten(1))
        trace["f_rnn"] = f[0]
        contexts = m.model.markov_head.context(hidden, f)
        logits = m.compute_base_logits(hidden)
        state, prev, draft = hidden.new_zeros(1, c.markov_rank), ids[:1], []
        for j, context in enumerate(contexts):
            state, bias = m.markov_step(state, prev, context)
            trace[f"state.{j}"] = state[0]
            if first_logits and j == 0:
                trace["first_logits"] = m.markov_logits(logits[:1], bias)[0]
            prev = m.markov_argmax(logits[j : j + 1], bias)
            draft.append(int(prev.item()))
        return draft, trace
