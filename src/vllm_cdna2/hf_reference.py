"""Small, independent Mini cross-check using local Transformers and plain PyTorch.

The stock Transformers loader expands the experts and omits runtime activation
rounding. Use its architecture and checkpoint conversion for everything else.
Keep the packed experts and round the two inputs explicitly. This implementation
is a diagnostic until calibrated against publisher scores.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

from vllm_cdna2 import oracle
from vllm_cdna2.catalog import MINI, checkpoint_check, models
from vllm_cdna2.io import digest, save, sha
from vllm_cdna2.kernels.common.reference import numerics, reference


def round_inputs(torch, x, nv):
    # Four-or-six selection uses a pairwise FP32 sum, ties prefer six.
    x = x.bfloat16().float()
    grouped = x.reshape(len(x), -1, 16 if nv else 32)
    peak = grouped.abs().amax(-1, keepdim=True)
    if not nv:
        bits = ((peak * (1 / 448)).view(torch.int32) + 0x7FFFFF) >> 23
        scale = torch.ldexp(torch.ones_like(peak), bits.clamp(0, 254) - 127)
        values = (grouped / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
        return (values * scale).bfloat16().reshape_as(x), None
    maximum = x.abs().amax(-1, keepdim=True)
    enc = torch.full_like(maximum, 1536).div(maximum).clamp_max(numerics.FMAX).unsqueeze(-1)
    outer = (maximum * (1 / 1536)).unsqueeze(-1)
    table = torch.tensor(reference.E2M1, device=x.device)
    boundaries = (table[1:] + table[:-1]) * 0.5

    def quantize(divisor):
        scale = (peak * (enc * (1 / divisor))).to(torch.float8_e4m3fn).float()
        inv = (scale * enc.reciprocal()).reciprocal().clamp_max(numerics.FMAX)
        values = (grouped * inv).abs()
        index = torch.bucketize(values, boundaries)
        index += ((index % 2 == 1) & (index < 7) & (values == boundaries[index.clamp_max(6)])).long()
        quant = torch.copysign(table[index], grouped) * scale
        errors = (quant * outer - grouped).abs()
        for _ in range(4):
            errors = errors[..., ::2] + errors[..., 1::2]
        return quant, errors

    six, err6 = quantize(6)
    four, err4 = quantize(4)
    return torch.where(err4 < err6, four, six).half().reshape_as(x), maximum


def check_rounding(torch, device):
    values = [0, 1, -1, 0.25, -0.75, 1.25, -1.75, 2.5, 3.5, 5.0, -6, 0, 0, 0, 0, 0]
    fixture = torch.tensor(
        [values * 4, [0] * 64, [((v * 37) % 113 - 56) / 128 for v in range(64)]],
        dtype=torch.bfloat16,
        device=device,
    )
    for nv, fmt in [(True, "nvfp4"), (False, "mxfp8")]:
        expected = [numerics.activation(row, fmt)[0] for row in fixture.tolist()]
        observed = round_inputs(torch, fixture, nv)[0].tolist()
        if observed != expected:
            raise ValueError(f"Scalar activation check failed for {fmt}")


def load(torch, directory, weights, device, *, cpu_projection=None, tiny_small=False):
    if tiny_small:
        from transformers.models.inkling2 import modeling_inkling2 as hf

        prefix = "Inkling2"
        layers, nv_layers = 12, 6
    else:
        from transformers.models.inkling2_loop import modeling_inkling2_loop as hf

        prefix = "Inkling2Loop"
        layers, nv_layers = 24, 20

    class Packed(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.act = getattr(hf, prefix + "SoftcappedSwiGLU")(config)
            self.visits = 0

        def bind(self, index):
            self.nv = index < nv_layers
            prefix = f"model.llm.layers.{index}.mlp.experts."
            self.tensors = {}
            for k in weights.keys():
                if k.startswith(prefix):
                    value = weights.get_tensor(k)
                    if value.dtype == torch.float8_e4m3fn:
                        value = value.view(torch.uint8)
                    self.tensors[k.removeprefix(prefix)] = value.to(device)
            if len(self.tensors) != (8 if self.nv else 4):
                raise ValueError(f"Unexpected packed expert bank at layer {index}")

        def project(self, x, ids, name):
            values, maximum = round_inputs(torch, x, self.nv)
            repetitions = len(ids) // len(values)
            values = values.repeat_interleave(repetitions, dim=0)
            if cpu_projection is not None and values.device.type == "cpu":
                return cpu_projection(self.tensors, name, ids, values, maximum, repetitions)
            raw = self.tensors[name][ids]
            scales = self.tensors[name + "_scale"][ids]
            if self.nv:
                nibbles = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2).long()
                codes = torch.tensor([reference.e2m1(i) for i in range(16)], device=device)
                factors = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
                decoded = (codes[nibbles] * factors).half()
            else:
                factors = torch.ldexp(torch.ones_like(scales, dtype=torch.float32), scales.int() - 127)
                decoded = (
                    raw.view(torch.float8_e4m3fn).float() * factors.repeat_interleave(32, dim=-1)
                ).bfloat16()
            result = torch.bmm(decoded.float(), values.float().unsqueeze(2)).squeeze(2)
            if self.nv:
                scale = (
                    maximum.repeat_interleave(repetitions, dim=0) * self.tensors[name + "_amax"][ids, None]
                )
                result *= scale * (1536 * self.tensors[name + "_outer_scale_denominator"]).reciprocal()
            return result.bfloat16()

        def forward(self, hidden_states, top_k_index, top_k_weights):
            self.visits += 1
            ids = top_k_index.flatten().long()
            combined = self.project(hidden_states, ids, "w13_weight")
            gated = self.act(combined[:, ::2].float(), combined[:, 1::2].float())
            routed = gated * top_k_weights.float().reshape(-1, 1)
            out = self.project(routed, ids, "w2_weight")
            return out.view(*top_k_index.shape, -1).float().sum(1).to(hidden_states.dtype)

    state = {k: weights.get_tensor(k) for k in weights.keys() if ".mlp.experts." not in k}
    config = getattr(hf, prefix + "Config").from_pretrained(directory, local_files_only=True)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    # Isolate the class substitution in this reference process. Do not modify
    # installed files or import any serving backend.
    base = getattr(hf, prefix + "PreTrainedModel")
    init_weights = base._init_weights

    def init_non_experts(self, module):
        # Packed expert banks are bound directly from the verified checkpoint.
        if not isinstance(module, Packed):
            return init_weights(self, module)

    with patch.object(hf, prefix + "Experts", Packed), patch.object(base, "_init_weights", init_non_experts):
        model, info = getattr(hf, prefix + "ForConditionalGeneration").from_pretrained(
            None,
            config=config,
            state_dict=state,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            local_files_only=True,
            output_loading_info=True,
        )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Reference load {key}: {list(info[key])[:6]}")
    banks = [layer.mlp.experts for layer in model.model.language_model.layers]
    if len(banks) != layers:
        raise ValueError(f"Expected {layers} {prefix} layers")
    for index, bank in enumerate(banks):
        bank.bind(index)
    return model.eval().to(device), banks, sha(hf.__file__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--load-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new scores file")
    if checkpoint_check(args.checkpoint, hash_weights=True):
        parser.error("Mini checkpoint verification failed")
    import torch
    import transformers
    from safetensors import safe_open

    device = "cpu" if args.load_only else "cuda"
    torch.set_num_threads(2)
    check_rounding(torch, device)
    (name,) = [
        v["name"]
        for v in models()[MINI]["files"]
        if v["name"].startswith("model-") and v["name"].endswith(".safetensors")
    ]
    with safe_open(str(args.checkpoint / name), framework="pt", device="cpu") as weights:
        model, banks, source = load(torch, args.checkpoint, weights, device)
    origin = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "hf_model_sha256": source,
        "adapter_sha256": sha(__file__),
        "scalar_sha256": sha(numerics.__file__),
        "formats_sha256": sha(reference.__file__),
    }
    print(origin, flush=True)
    if args.load_only:
        save(args.output, origin)
        return

    def logits(ids):
        for bank in banks:
            bank.visits = 0
        with torch.inference_mode():
            output = model(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0].float()
        if [b.visits for b in banks] != [1] * 6 + [3] * 12 + [1] * 6:
            raise ValueError("Unexpected layer visit sequence")
        if output.shape != (len(ids), oracle.vocab_size()) or not torch.isfinite(output).all():
            raise ValueError("Bad logit shape or non-finite result")
        return output

    cases = []
    for label, ids in [
        ("short-a", [149917, 151666, 150080, 260]),
        ("short-b", [302, 149910, 149876, 158897]),
    ]:
        scores = logits(ids)
        first = int(scores[-1].argmax())
        greedy = [first] if first == 200006 else [first, int(logits(ids + [first])[-1].argmax())]
        pairs = [
            oracle.score_logits(row.tolist(), target)
            for row, target in zip(scores[:-1], ids[1:], strict=True)
        ]
        cases.append(
            dict(
                id=label,
                token_ids=ids,
                target_logprobs=[p[0] for p in pairs],
                top=[p[1] for p in pairs],
                greedy_token_ids=greedy,
            )
        )
        print(label, "scored", flush=True)
    data = dict(
        oracle.recipe(),
        schema_version=1,
        implementation="Transformers Mini with PyTorch packed experts",
        independent=False,
        diagnostic=True,
        source_sha256=digest(origin),
        provenance=origin,
        cases=cases,
    )
    save(args.output, oracle.validate(data, allow_diagnostic=True))


if __name__ == "__main__":
    main()
