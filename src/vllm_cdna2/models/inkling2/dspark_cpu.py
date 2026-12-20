"""Independent short-context PyTorch DSpark reference and target-only greedy replay."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from vllm_cdna2 import hf_reference
from vllm_cdna2.catalog import MINI, checkpoint_check, models
from vllm_cdna2.io import save
from vllm_cdna2.kernels.common.reference.numerics import visits
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2.draft_cpu import accepted_prefix
from vllm_cdna2.models.inkling2_mini.dflash_cpu import CPUProjection

PROMPTS = {
    "counting": "1, 2, 3, 4, 5, 6,",
    "prose": "The little red boat drifted across the lake.",
    "code": "def square(x):\n    return",
}


def features(target, ids):
    """Sample inputs to visits, before the layer mutates the partial block."""
    schedule = visits(models()[MINI]["config"]["text_config"])
    capture = dspark.profile()["target_layer_ids"]
    text = target.model.language_model
    taps, order = [], []

    def observe(layer, args):
        index = len(order)
        if index >= len(schedule) or layer is not text.layers[schedule[index][0]]:
            raise ValueError("Unexpected target visit")
        order.append(index)
        if index in capture[:-1]:
            taps.append(args[0][0].clone())
        if index % 6 == 5:
            print(f"Mini visit {index + 1}/{len(schedule)}", flush=True)

    hooks = [layer.register_forward_pre_hook(observe) for layer in text.layers]
    try:
        final = text(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
    finally:
        for hook in hooks:
            hook.remove()
    if len(order) != capture[-1] or len(taps) != len(capture) - 1:
        raise ValueError("Missing Mini visits")
    logits = target.logit_softcap(target.lm_head(final).float())
    if logits.shape != (len(ids), dspark.profile()["vocab_size"]) or not logits.isfinite().all():
        raise ValueError("Invalid target logits")
    return torch.stack([*taps, final], 1), logits.argmax(-1).tolist()


def reference(c, w, embed, head, taps, anchor):
    """Direct unstacked projections, explicit GQA mask and independent recurrence."""
    d, r = c["head_dim"], c["markov_rank"]
    length, block = len(taps), c["block_size"]
    positions = torch.arange(length + block).float()
    angles = torch.outer(positions, c["rope_theta"] ** (-torch.arange(0, d, 2).float() / d))
    alpha = w["fuse_weight"].float().softmax(-1).bfloat16()
    mixed = torch.einsum("ith,lt->lih", taps.float(), alpha.float())
    x = torch.cat([embed(torch.tensor([anchor])), w["mask_embed"].expand(block - 1, -1)])
    stages = {"embedding": x.clone()}

    def norm(x, name):
        return F.rms_norm(
            x.float(), (x.shape[-1],), w[name + ".weight"].float(), c["rms_norm_eps"]
        ).bfloat16()

    def rotate(x, start):
        a, b = x.float().chunk(2, -1)
        phase = angles[start : start + len(x), None]
        return torch.cat(
            [a * phase.cos() - b * phase.sin(), a * phase.sin() + b * phase.cos()], -1
        ).bfloat16()

    for i in range(c["num_hidden_layers"]):
        p = f"layers.{i}."
        attn = p + "self_attn."
        ctx = norm(mixed[i], p + "dflare_norm")
        stages[p + "mix"] = ctx
        query = norm(x, p + "input_layernorm")

        def project(t, name):
            return F.linear(t, w[attn + name + ".weight"]).reshape(len(t), -1, d)

        q = rotate(norm(project(query, "q_proj"), attn + "q_norm"), length)
        k = rotate(
            torch.cat(
                [
                    norm(project(ctx, "k_proj_ctx"), attn + "k_norm_ctx"),
                    norm(project(query, "k_proj"), attn + "k_norm"),
                ]
            ),
            0,
        )
        v = torch.cat([project(ctx, "v_proj_ctx"), project(query, "v_proj")])
        stages[p + "keys"] = k
        groups = c["num_attention_heads"] // c["num_key_value_heads"]
        scores = torch.einsum("qhd,khd->hqk", q.float(), k.float().repeat_interleave(groups, 1)) / d**0.5
        if i in c["local_layer_ids"]:
            scores[..., positions < length - c["sliding_window_size"]] = -torch.inf
        y = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float().repeat_interleave(groups, 1))
        y = F.linear(y.reshape(block, -1).bfloat16(), w[attn + "o_proj.weight"])
        total = x.bfloat16().float() + y
        z = norm(total, p + "post_attention_layernorm")
        gate, up = [F.linear(z, w[p + "mlp." + part + "_proj.weight"]).float() for part in ("gate", "up")]
        x = total.bfloat16().float() + F.linear((F.silu(gate) * up).bfloat16(), w[p + "mlp.down_proj.weight"])
    hidden = norm(x, "norm")[1:]
    stages["hidden"] = hidden
    prefix = "markov_head."
    f = norm(mixed[-1, -1], prefix + "dflare_norm")
    stages["f_rnn"] = f
    base = F.linear(hidden, head)
    prev, state, draft = anchor, hidden.new_zeros(r), []
    for j, row in enumerate(hidden):
        inputs = torch.cat([state, w[prefix + "markov_w1.weight"][prev], row, f])
        raw = F.linear(
            inputs.float(), w[prefix + "rnn_proj.weight"].float(), w[prefix + "rnn_proj.bias"].float()
        )
        gate, candidate, latent = raw.bfloat16().chunk(3)
        gate = gate.sigmoid()
        state = gate * state + (1 - gate) * candidate.tanh()
        stages[f"state.{j}"] = state
        correction = F.linear(latent.tanh(), w["fold_weight"], w["fold_bias"])
        cap = c["final_logit_softcapping"]
        logits = (cap * ((base[j] + correction).float() / cap).tanh()).bfloat16()[: c["vocab_size"]]
        if not logits.isfinite().all():
            raise ValueError("Invalid Markov logits")
        prev = int(logits.argmax())
        draft.append(prev)
    return draft, stages


def decode(target_fn, propose, prompt, steps, eos=None, *, draft_width=7, verify_width=None):
    """Verify a prefix of each draft. Widths count proposals, excluding the anchor."""
    if verify_width is None:
        verify_width = draft_width
    if type(draft_width) is not int or type(verify_width) is not int or not 1 <= verify_width <= draft_width:
        raise ValueError("Invalid draft or verification width")
    context = list(prompt)
    taps, greedy = target_fn(context)
    anchor, records = greedy[-1], []
    for _ in range(steps):
        if anchor == eos:
            break
        produced, comparison = propose(taps, anchor)
        if len(produced) != draft_width:
            raise ValueError("Unexpected number of draft proposals")
        draft = produced if verify_width == draft_width else produced[:verify_width]
        batch = context + [anchor] + draft
        states, scores = target_fn(batch)
        start = len(context)
        expected = scores[start:]
        n = accepted_prefix(draft, expected[:-1], width=verify_width)
        terminal = eos in draft[:n]
        if terminal:
            n = draft.index(eos) + 1
        records.append(
            dict(
                prefix=start,
                anchor=anchor,
                draft=draft,
                **({"generated_draft": produced} if verify_width != draft_width else {}),
                accepted=n,
                bonus=n == len(draft) and not terminal,
                next_anchor=None if terminal else expected[n],
                rejection=None
                if terminal or n == len(draft)
                else dict(position=n, expected=expected[n], observed=draft[n]),
                comparison=comparison,
            )
        )
        if terminal:
            context, anchor = batch[: start + n], eos
            break
        context, taps = batch[: start + 1 + n], states[: start + 1 + n].clone()
        anchor = expected[n]
        print(records[-1], flush=True)
    generated = context[len(prompt) :] + [anchor]
    _, baseline = target_fn(context)
    expected = baseline[len(prompt) - 1 :]
    mismatch = next(
        (
            dict(position=i, expected=a, observed=b)
            for i, (a, b) in enumerate(zip(expected, generated, strict=True))
            if a != b
        ),
        None,
    )
    return dict(
        steps=records,
        generated=generated,
        greedy=expected,
        first_divergence=mismatch,
        parity=mismatch is None,
        accepted=sum(t["accepted"] for t in records),
        proposed=sum(len(t["draft"]) for t in records),
        finish="eos" if anchor == eos else "step_limit",
    )


def load_draft(mtp, site, embed, head):
    """Load previously verified weights and independently check the Markov projection."""
    from vllm_cdna2.models.inkling2.dspark_emulate import CpuDraft

    with safe_open(str(mtp / dspark.WEIGHT), framework="pt", device="cpu") as weights:
        w = {k: weights.get_tensor(k) for k in weights.keys()}
    if not all(t.isfinite().all() for t in w.values()):
        raise ValueError("Non-finite MTP weights")
    candidate = CpuDraft(site, dspark.profile(), w, embed, head)
    proj, bias = (w["markov_head.hidden_out." + key].double() for key in ("weight", "bias"))
    for key, matrix in (("fold_weight", proj), ("fold_bias", bias)):
        w[key] = torch.cat([(rows.double() @ matrix).bfloat16() for rows in head.split(8192)])
        if not torch.equal(w[key], getattr(candidate.draft.model.markov_head, key)):
            raise ValueError(f"Incorrect Markov {key}")
    return candidate, w


@torch.inference_mode()
def run(checkpoint, mtp, site, output, steps, case, manifest=None, upstream=None, variant="original"):
    import transformers
    from tokenizers import Tokenizer

    if output.exists() or not 1 <= steps <= 12:
        raise ValueError("Choose a fresh directory and 1-12 steps")
    lock = dspark.verify_draft(mtp, variant)
    if errors := checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError(f"Mini verification failed: {errors}")
    hf_reference.check_rounding(torch, "cpu")
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    if manifest:
        from vllm_cdna2.models.inkling2_mini.dspark_workloads import inputs

        cases = inputs(tokenizer, PROMPTS, checkpoint, manifest, upstream, case)
    else:
        cases = {
            k: dict(input_ids=tokenizer.encode(PROMPTS[k], add_special_tokens=False).ids)
            for k in ([case] if case else PROMPTS)
        }
    (name,) = [p["name"] for p in models()[MINI]["files"] if p["name"].startswith("model-")]
    with safe_open(str(checkpoint / name), framework="pt", device="cpu") as weights:
        target, _, source = hf_reference.load(
            torch, checkpoint, weights, "cpu", cpu_projection=CPUProjection()
        )
        head = weights.get_tensor("model.llm.unembed.weight")
    c = dspark.profile()
    embed = target.model.language_model.embed_tokens
    candidate, w = load_draft(mtp, site, embed, head)

    def propose(taps, anchor):
        ids, trace = candidate(taps, anchor)
        ref, expected = reference(c, w, embed, head, taps, anchor)
        diffs = {k: float((trace[k].float() - t.float()).abs().max()) for k, t in expected.items()}
        return ids, dict(reference=ref, match=ids == ref, max_abs=diffs)

    output.mkdir(parents=True)
    failed = []
    for key, info in cases.items():
        ids = info["input_ids"]
        print(key, len(ids), flush=True)
        if manifest and len(ids) + 1 + c["block_size"] * steps > 128:
            save(output / f"{key}.json", dict(**info, status="too_long", diagnostic=True))
            continue
        try:
            result = decode(
                lambda ids: features(target, ids),
                propose,
                ids,
                steps,
                info.get("eos"),
                draft_width=c["block_size"] - 1,
            )
        except Exception as exc:
            if not manifest:
                raise
            save(output / f"{key}.json", dict(**info, status="error", error=repr(exc), diagnostic=True))
            failed.append(key)
            continue
        replay = (
            f'python -m vllm_cdna2.models.inkling2.dspark_cpu --checkpoint "{checkpoint}" --mtp "{mtp}" --site "{site}" '
            f'--case {key} --steps {steps} --variant {variant} --output "{output}-{key}-replay"'
        )
        if manifest:
            replay += f' --manifest "{manifest}"'
            if upstream:
                replay += f' --upstream "{upstream}"'
        save(
            output / f"{key}.json",
            dict(
                diagnostic=True,
                torch=torch.__version__,
                transformers=transformers.__version__,
                target_source=source,
                draft=lock,
                **info,
                status="complete",
                replay=replay,
                decode=result,
            ),
        )
        if not result["parity"] or not all(s["comparison"]["match"] for s in result["steps"]):
            failed.append(key)
    if failed:
        raise ValueError(f"CPU divergence: {failed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "mtp", "site", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--variant", choices=dspark.VARIANTS, default="original")
    p.add_argument("--case")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--upstream", type=Path)
    torch.set_num_threads(4)
    run(**vars(p.parse_args()))
