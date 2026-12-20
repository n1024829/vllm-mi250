"""Small DSpark CPU rehearsal with real draft and synthetic target interfaces.

The ranks are sequential simulations. No target checkpoint, serving process,
network access or GPU libraries are required.
"""

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2 import dspark_cpu
from vllm_cdna2.models.inkling2.cpu_drafts import verify
from vllm_cdna2.models.inkling2.draft_cpu import local_pair
from vllm_cdna2.models.inkling2.dspark import SMALL, WEIGHT, profile
from vllm_cdna2.models.inkling2.dspark_emulate import CpuDraft, cap, gate, rms, rotary
from vllm_cdna2.runtime import backend_source

TP = 8
BF = torch.bfloat16


def capture_markers(site, captures):
    """Run the stock non-looped forward with synthetic in-place layer updates."""
    source = backend_source("model.py")
    (cls,) = (n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Inkling2Model")
    (fn,) = (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    env = dict(torch=torch, tensor_model_parallel_all_reduce=lambda x: x)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "model.py", "exec"), env)
    final = object()

    def layer(i):
        def update(x, positions, *, addend, residual, out):
            out.fill_(i + 1)

        return SimpleNamespace(
            attn_norm=lambda x, j: x,
            num_attn_inputs=1,
            attention=lambda pos, xs, tau: xs[0],
            attn_sconv=lambda x, pos: x,
            mlp_norm=None,
            mlp=lambda x: x,
            mlp_sconv=update,
        )

    target = SimpleNamespace(
        layers=[layer(i) for i in range(48)],
        block_size=6,
        aux_hidden_state_layers=tuple(captures),
        config=SimpleNamespace(log_scaling_n_floor=None),
        attn_res=SimpleNamespace(attn_queries=[None] * 47, mlp_queries=[None] * 48, output_query=None),
        norm=final,
        _mix=lambda stack, x, q, norm, *args: [x + 729 if norm is final else x],
    )
    out, taps = env["forward"](target, None, torch.zeros(1, 1))
    markers = [int(t.item()) for t in taps]
    if markers != [5, 11, 17, 23, 29, 35, 41, 777] or taps[-1] is not out:
        raise ValueError("Missing or overwritten raw capture")
    return markers


def first_winner(scores, ids):
    """Resolve equal scores by lowest global ID, independent of gather order."""
    if scores.ndim != 2 or ids.shape != scores.shape or ids.dtype != torch.int32:
        raise ValueError("Invalid rank pairs")
    best = scores.amax(1, keepdim=True)
    return ids.masked_fill(scores != best, torch.iinfo(torch.int32).max).amin(1).long()


def choose(base, bias, valid, softcap):
    """Check the small gather against the full gather on identical operands."""
    if len(base) != TP or len(bias) != TP:
        raise ValueError("Require eight vocabulary ranks")
    width = base[0].shape[1]
    if not (TP - 1) * width < valid <= TP * width:
        raise ValueError("Unexpected vocabulary size")
    pairs = []
    for rank, (a, b) in enumerate(zip(base, bias, strict=True)):
        if a.dtype != BF or b.dtype != BF or a.shape != b.shape or a.shape != base[0].shape:
            raise ValueError("Mismatched BF16 operands")
        offset = rank * width
        pairs.append(local_pair(cap(a, b, softcap), offset, min(width, valid - offset)))
    scores, ids = (torch.stack(x, 1) for x in zip(*pairs))
    result = first_winner(scores, ids)
    full = cap(torch.cat(base, 1), torch.cat(bias, 1), softcap)[:, :valid]
    expected = full.masked_fill(full.isnan(), -torch.inf).argmax(1)
    if not torch.equal(result, expected):
        raise ValueError("Compact and full-vocabulary decisions differ")
    return result


def selection_checks(c):
    valid, padded = c["vocab_size"], c["padded_vocab_size"]
    width = padded // TP
    rng = torch.Generator().manual_seed(250)
    for i in range(8):
        x = (torch.randn(16, padded, generator=rng) * (1 if i < 4 else 50)).bfloat16()
        y = torch.randn(x.shape, dtype=BF, generator=rng)
        choose(x.chunk(TP, 1), y.chunk(TP, 1), valid, c["final_logit_softcapping"])
    x = torch.zeros((16, padded), dtype=BF)
    y = torch.zeros_like(x)
    for i in range(1, TP):
        x[i - 1, i * width - 1 : i * width + 1] = 50
    x[7:, valid:] = 999
    x[7, valid - 1] = 100
    x[8, 0] = torch.nan
    x[8, valid - 1] = 30
    x[9, :] = torch.nan
    x[10, 1] = -torch.inf
    x[11, width - 1] = 100
    x[11, width] = 200
    x[12, 500] = torch.inf
    x[13, 1:3] = 1
    y[13, 2] = 0.001
    x[14, :] = 0.1
    x[15, 0] = -0.0
    ids = choose(x.chunk(TP, 1), y.chunk(TP, 1), valid, c["final_logit_softcapping"])
    if ids[:10].tolist() != [j * width - 1 for j in range(1, TP)] + [valid - 1, valid - 1, 0]:
        raise ValueError("Shard boundary control failed")
    return dict(
        matched=144,
        adversarial_ids=ids.tolist(),
        logical_gather_bytes_per_row={"bf16_logits": 2 * padded, "fp32_score_and_int32_id": 8 * TP},
    )


def tp_forward(c, w, embed, head, taps, anchor, *, projection=None, attend=None, joint_rnn=False):
    """Split attention and MLP projections as in the TP8 draft.

    By default round each rank's partial to BF16, then sum in FP32 and cast once.
    Actual device collective rounding and order may differ.
    """
    length, n, d = len(taps), c["block_size"], c["head_dim"]
    if c["num_key_value_heads"] != TP or c["num_attention_heads"] % TP:
        raise ValueError("Expected one KV head per rank")
    if taps.shape != (length, len(c["target_layer_ids"]), c["hidden_size"]) or not length:
        raise ValueError("Invalid raw captures")
    group = c["num_attention_heads"] // TP
    eps = c["rms_norm_eps"]
    alpha = w["fuse_weight"].float().softmax(-1).bfloat16()
    x = torch.cat((embed(torch.tensor([anchor])), w["mask_embed"].expand(n - 1, -1)))
    trace = {"embedding": x}
    positions = torch.arange(length + n)
    freq = c["rope_theta"] ** (-torch.arange(0, d, 2).float() / d)
    angles = positions[:, None] * freq
    table = torch.cat((angles.cos(), angles.sin()), -1)

    def feature(idx, norm):
        summed = sum(taps[:, j].float() * a.float() for j, a in enumerate(alpha[idx]))
        return rms(summed, w[norm + ".weight"], eps)

    def reduce(parts, name):
        weights = w[name].chunk(TP, 1)
        if projection is not None:
            return projection(parts, weights, name)
        rows = [F.linear(x, matrix) for x, matrix in zip(parts, weights, strict=True)]
        return torch.stack(rows).sum(0, dtype=torch.float32).bfloat16()

    for i in range(c["num_hidden_layers"]):
        p = f"layers.{i}."
        a = p + "self_attn."
        ctx = feature(i, p + "dflare_norm")
        trace[p + "mix"] = ctx
        query = rms(x, w[p + "input_layernorm.weight"], eps)
        results, keys = [], []
        for rank in range(TP):

            def linear(data, name):
                return F.linear(data, w[a + name + ".weight"].chunk(TP)[rank])

            q = rms(linear(query, "q_proj").view(n, group, d), w[a + "q_norm.weight"], eps)
            k = torch.cat(
                [
                    rms(linear(ctx, "k_proj_ctx"), w[a + "k_norm_ctx.weight"], eps),
                    rms(linear(query, "k_proj"), w[a + "k_norm.weight"], eps),
                ]
            )[:, None, :]
            v = torch.cat([linear(ctx, "v_proj_ctx"), linear(query, "v_proj")])
            rotary(q, positions[length:], table)
            rotary(k, positions, table)
            keys.append(k)
            lo = max(0, length - c["sliding_window_size"]) if i in c["local_layer_ids"] else 0
            if attend is None:
                att = F.scaled_dot_product_attention(
                    q.transpose(0, 1).float(),
                    k[lo:].transpose(0, 1).float(),
                    v[lo:][None].float(),
                    enable_gqa=True,
                )
                out = att.transpose(0, 1)
            else:
                out = attend(q, k, v[:, None], lo)
            results.append(out.reshape(n, -1).bfloat16())
        trace[p + "keys"] = torch.cat(keys, 1)
        total = x.bfloat16().float() + reduce(results, a + "o_proj.weight")
        z = rms(total, w[p + "post_attention_layernorm.weight"], eps)
        mlp = []
        for rank in range(TP):
            g, u = [F.linear(z, w[p + "mlp." + s + "_proj.weight"].chunk(TP)[rank]) for s in ("gate", "up")]
            mid = (F.silu(g.float()) * u.float()).bfloat16()
            mlp.append(mid)
        x = total.bfloat16().float() + reduce(mlp, p + "mlp.down_proj.weight")

    hidden = rms(x, w["norm.weight"], eps)[1:]
    trace["hidden"] = hidden
    f = feature(-1, "markov_head.dflare_norm")[-1]
    trace["f_rnn"] = f
    base = [F.linear(hidden, rows) for rows in head.chunk(TP)]
    r = c["markov_rank"]
    weight = w["markov_head.rnn_proj.weight"].float()
    z = torch.cat([hidden, f.expand_as(hidden)], -1)
    rnn_bias = w["markov_head.rnn_proj.bias"].float()
    if not joint_rnn:
        context = F.linear(z.float(), weight[:, 2 * r :], rnn_bias)
    state, prev = hidden.new_zeros(1, r), torch.tensor([anchor])
    tokens = []
    for j in range(n - 1):
        inputs = torch.cat((state, w["markov_head.markov_w1.weight"][prev]), 1)
        if joint_rnn:
            raw = F.linear(torch.cat((inputs[0], z[j])).float(), weight, rnn_bias)[None]
        else:
            raw = torch.addmm(context[j], inputs.float(), weight[:, : 2 * r].T)
        state, latent = gate(raw, state)
        trace[f"state.{j}"] = state[0]
        bias = [
            F.linear(latent, matrix, b)
            for matrix, b in zip(w["fold_weight"].chunk(TP), w["fold_bias"].chunk(TP), strict=True)
        ]
        prev = choose([x[j : j + 1] for x in base], bias, c["vocab_size"], c["final_logit_softcapping"])
        tokens.append(prev.item())
    return tokens, trace


def compare(actual, reference):
    ids, stages = actual
    expected, control = reference
    if stages.keys() != control.keys() or len(ids) != len(expected) or len(ids) != 7:
        raise ValueError("Incomplete draft replay")
    errors = {}
    for name, row in stages.items():
        other = control[name]
        if row.shape != other.shape or not row.isfinite().all() or not other.isfinite().all():
            raise ValueError(f"Invalid {name} trace")
        errors[name] = (row.float() - other.float()).abs().max().item()
    return dict(
        ids=ids,
        matching_positions=sum(x == y for x, y in zip(ids, expected)),
        first_difference=next((i for i, (x, y) in enumerate(zip(ids, expected)) if x != y), None),
        max_abs=errors,
    )


def fixture(directory, site, *, attention_fn=None):
    """Verify and load the original seed-815 synthetic interface once."""
    pin = verify("small", directory)
    w = load_file(str(directory / WEIGHT), device="cpu")
    c = profile(SMALL)
    if not all(t.isfinite().all() for tensor in w.values() for t in tensor.split(512)):
        raise ValueError("Nonfinite draft weight")
    captures = c["target_layer_ids"]
    if captures != [5, 11, 17, 23, 29, 35, 41, 48]:
        raise ValueError("Check the non-looped target schedule")
    h, v = c["hidden_size"], c["padded_vocab_size"]
    rng = torch.Generator().manual_seed(815)
    # Only anchors 0..63 are used. The synthetic readout covers the entire vocabulary.
    embedding = torch.nn.Embedding.from_pretrained(torch.randn(64, h, generator=rng).bfloat16())
    embed = SimpleNamespace(weight=embedding.weight, embed_norm=torch.nn.Identity())
    head = torch.empty(v, h, dtype=BF)
    for rows in head.split(1024):
        rows.copy_(torch.randn(rows.shape, generator=rng) / h**0.5)
    print("Loading verified draft into staged CPU emulator", flush=True)
    kwargs = {} if attention_fn is None else {"attention_fn": attention_fn}
    candidate = CpuDraft(site, c, w, embed, head, **kwargs)
    markov = candidate.draft.model.markov_head
    # Test the fold independently over samples of every logical vocabulary rank.
    indices = torch.arange(TP)[:, None] * (v // TP) + torch.tensor([0, 1, v // TP - 1])
    for key, matrix in (("fold_weight", "weight"), ("fold_bias", "bias")):
        w[key] = getattr(markov, key)
        sample = head[indices.flatten()].double() @ w["markov_head.hidden_out." + matrix].double()
        if not torch.equal(w[key][indices.flatten()], sample.bfloat16()):
            raise ValueError("Incorrect folded head")
    return pin, c, w, embedding, head, candidate, rng


@torch.inference_mode()
def run(directory, site, lengths):
    if any(not 1 <= n <= 2048 for n in lengths):
        raise ValueError("Use 1 to 2048 synthetic context rows")
    pin, c, w, embedding, head, candidate, rng = fixture(directory, site)
    captures, h = c["target_layer_ids"], c["hidden_size"]
    report = dict(
        draft=pin,
        tensors=len(w) - 2,
        captures=captures,
        torch=torch.__version__,
        stock_capture_markers=capture_markers(site, captures),
        device="cpu",
        tp=TP,
        selection=selection_checks(c),
        target_loaded=False,
        synthetic=["target_features", "anchor_embedding", "lm_head"],
        qualified=False,
        cases=[],
    )
    for n in lengths:
        print("Replaying", n, "synthetic rows", flush=True)
        taps = torch.randn(n, len(captures), h, generator=rng).bfloat16()
        anchor = n % 64
        control = dspark_cpu.reference(c, w, embedding, head, taps, anchor)
        stock = candidate(taps, anchor)
        parallel = tp_forward(c, w, embedding, head, taps, anchor)
        report["cases"].append(
            dict(
                context=n,
                anchor=anchor,
                independent=control[0],
                stock_cpu_vs_independent=compare(stock, control),
                tp8_vs_independent=compare(parallel, control),
                tp8_vs_stock_cpu=compare(parallel, stock),
                compact_vs_full_gather=7,
            )
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("site", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[9, 33, 1025])
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Use a new report path")
    torch.set_num_threads(4)
    save(args.report, run(args.directory, args.site, args.lengths))
