"""Future device-only Mini expert parity gate. Never imported by CPU dry runs."""
import argparse
import hashlib
from pathlib import Path

from .io import save
from .models import MINI, checkpoint_check, models


def check(torch, ops, weights, layer, arm, output):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    nv = layer == 0
    fmt = "nvfp4" if nv else "mxfp8"
    prefix = f"model.llm.layers.{layer}.mlp.experts."

    def tensors(name):
        key = prefix + name + "_weight"
        def tensor(suffix):
            return weights.get_tensor(key + suffix).cuda()
        return (tensor(""), tensor("_scale"), tensor("_amax") if nv else None,
                tensor("_outer_scale_denominator") if nv else None)

    w13, w2 = tensors("w13"), tensors("w2")
    table = ops.fusion.activation_table("cuda") if arm in ("A", "activation") else None
    mapping = torch.arange(128, device="cuda", dtype=torch.int32)
    cases = []
    seed = 7128
    torch.manual_seed(seed)

    def digest(values):
        # Compare actual tensors across independently launched sites. In
        # particular, W13 and the routing inputs are shared within one run.
        return {key: hashlib.sha256(value.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
                for key, value in values.items()}

    def equal(stage, expected, actual):
        if expected.dtype != actual.dtype or expected.shape != actual.shape:
            raise ValueError(f"Wrong layout at {stage}")
        dtype = torch.int32 if expected.dtype == torch.float32 else torch.int16
        a, b = expected.view(dtype), actual.view(dtype)
        if not torch.equal(a, b) or not torch.isfinite(expected).all():
            mask = (a != b) | ~torch.isfinite(expected)
            idx = tuple(mask.nonzero()[0].tolist())
            width = expected.element_size() * 8
            error = dict(format=fmt, stage=stage, seed=seed, shape=list(expected.shape),
                         row=idx[0], slot=idx[0] % 8 if "sum" not in stage else None,
                         column=idx[1] if len(idx) > 1 else None,
                         expected=hex(a[idx].item() % (1 << width)), actual=hex(b[idx].item() % (1 << width)))
            save(output / "first.json", error)
            raise ValueError(error)

    def run(x, ids, gamma):
        t, r = len(x), ids.numel()
        route = moe_align_block_size(ids.int(), 16, 128, mapping, pad_sorted_ids=True,
                                     ignore_invalid_experts=True)
        pairs = ops.project(x, *w13, route, r, 8)
        g, u = pairs[:, ::2].float(), pairs[:, 1::2].float()
        sig = g.sigmoid()
        ref = ((((4 * (g / 4).tanh()) * sig) * (25 * (u / 25).tanh())) * gamma.reshape(-1, 1)).bfloat16()

        def quantize(data):
            act = torch.empty_like(data, dtype=torch.float16 if nv else torch.bfloat16)
            mx = data.new_empty(r, dtype=torch.float32)
            ops._quantize_rows[(r,)](data, act, mx, 1152, 2048, nv, enable_fp_fusion=False)
            return act, mx

        def combine(data):
            return data.view(t, 8, 2304).sum(1, dtype=torch.float32).to(x.dtype)

        want, peak = quantize(ref)
        base = ops.project(ref, *w2, route, r, 1)
        got = ops.fusion.activate(pairs, gamma, table) if table is not None else ref
        if arm == "A":
            act, maximum = ops.prepare(pairs, gamma, table, nv)
            down = ops.project(act, *w2, route, r, 1, prepared=maximum)
        else:
            act, maximum = quantize(got)
            down = ops.project(got, *w2, route, r, 1)
        result = ops.fusion.combine(down, x) if arm == "B" else combine(down)
        expected = dict(pairs=pairs, activation=ref, operand=want, down=base, sum=combine(base))
        actual = dict(pairs=pairs, activation=got, operand=act, down=down, sum=result)
        if nv:
            expected.update(maximum=peak)
            actual.update(maximum=maximum)
        return expected, actual

    if arm == "B":
        # A serial reduction and the historical four-lane order disagree.
        witness = torch.zeros(8, 2304, device="cuda", dtype=torch.bfloat16)
        witness[:, 0] = witness.new_tensor([2**40, 1, 0, 0, -(2**40), 1, 0, 0])
        equal("sum_cancellation", witness.view(1, 8, 2304).sum(1, dtype=torch.float32).bfloat16(),
              ops.fusion.combine(witness, witness[:1]))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for t in (1, 8, 15, 16, 17, 65, 128):
            x = torch.randn(t, 2304, dtype=torch.bfloat16, device="cuda")
            ids = torch.randn(t, 128, device="cuda").topk(8).indices
            gamma = torch.randn(t, 8, device="cuda").softmax(1) * 8
            if t > 1:
                ids[1] = ids[0].flip(0)
            solo = run(x[:1], ids[:1], gamma[:1])[1]
            expected, actual = run(x, ids, gamma)
            for stage, value in actual.items():
                equal(stage, expected[stage], value)
                equal("solo_" + stage, solo[stage], value[:len(solo[stage])])
            eager = digest(dict(x=x, ids=ids, gamma=gamma, **actual))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = run(x, ids, gamma)[1]
            # Change the inputs to reject stale capture buffers.
            x.neg_()
            ids.copy_(ids.roll(1, 1))
            gamma.copy_(gamma.roll(1, 1))
            replay_reference = run(x, ids, gamma)[0]
            graph.replay()
            for stage, value in captured.items():
                equal("replay_" + stage, replay_reference[stage], value)
            cases.append(dict(format=fmt, tokens=t, eager=True, replay=True, isolation=True,
                              exact=sorted(expected), seed=seed, eager_sha256=eager,
                              replay_sha256=digest(dict(x=x, ids=ids, gamma=gamma, **captured))))
    stream.synchronize()
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("control", "A", "B", "activation"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if checkpoint_check(args.checkpoint, hash_weights=True):
        parser.error("Require complete verified Mini weights")
    from .bench import build_identity
    from .components import gpu
    from .runtime import check_version
    from cdna2_inkling.ops import cdna2 as ops
    from safetensors import safe_open

    torch, devices = gpu()
    if (len(devices) != 1 or "MI210" not in torch.cuda.get_device_name()
            or getattr(ops, "MINI_FUSION", "control") != args.arm):
        raise ValueError("Require matching staged arm and exactly one MI210")
    args.output.mkdir(parents=True)
    path, = [args.checkpoint / f["name"] for f in models()[MINI]["files"]
             if f["name"].startswith("model-") and f["name"].endswith(".safetensors")]
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        cases = [row for layer in (0, 20) for row in check(torch, ops, weights, layer, args.arm, args.output)]
    save(args.output / "probe.json", dict(arm=args.arm, vllm=check_version(), cases=cases,
                                         device=torch.cuda.get_device_name(), **build_identity()))


if __name__ == "__main__":
    main()
