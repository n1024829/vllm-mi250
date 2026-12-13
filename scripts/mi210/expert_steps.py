"""Paired device timings for one isolated Mini expert operation. No serving."""
import argparse
import math
from pathlib import Path
from statistics import median

from cdna2.io import append, save
from cdna2.models import MINI, checkpoint_check, models

COUNTS = (1, 8, 16, 128)
ARMS = ("A", "activation", "B")


def measure(torch, control, variant, change, repeats):
    """Amortise dispatch, alternate order, recheck both graphs on different inputs."""
    functions = {"control": control, "variant": variant}

    def check(lhs, rhs):
        if (lhs.dtype != torch.bfloat16 or rhs.dtype != lhs.dtype or not torch.isfinite(lhs).all()
                or not torch.equal(lhs.view(torch.int16), rhs.view(torch.int16))):
            raise ValueError("Mismatched or nonfinite output")

    check(control(), variant())
    graphs, buffers = {}, {}
    stream = torch.cuda.current_stream()
    for name, fn in functions.items():
        for _ in range(3):
            fn()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name], stream=stream):
            for _ in range(repeats):
                buffers[name] = fn()
    original = control()
    change()
    reference = control()
    if torch.equal(original, reference):
        raise ValueError("Inert replay witness")
    check(reference, variant())
    samples = {k: [] for k in graphs}
    for name, graph in graphs.items():
        buffers[name].fill_(float("nan"))
        graph.replay()
        check(reference, buffers[name])
    order = list(graphs)
    for _ in range(20):
        for name in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) / repeats)
        order.reverse()
    for buffer in buffers.values():
        check(reference, buffer)
    if not all(math.isfinite(t) and t > 0 for group in samples.values() for t in group):
        raise ValueError("Invalid event timing")
    return dict(samples_ms=samples, median_ms={k: median(v) for k, v in samples.items()},
                graph_repeats=repeats, replay=True, exact=True)


def cases(torch, ops, weights, layer, arm, vs_activation=False):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    nv = layer == 0
    prefix = f"model.llm.layers.{layer}.mlp.experts."

    def tensors(name):
        key = prefix + name + "_weight"

        def tensor(suffix):
            return weights.get_tensor(key + suffix).cuda()
        return (tensor(""), tensor("_scale"), tensor("_amax") if nv else None,
                tensor("_outer_scale_denominator") if nv else None)

    w13, w2 = tensors("w13"), tensors("w2")
    table = ops.fusion.activation_table("cuda") if arm != "B" else None
    mapping = torch.arange(128, device="cuda", dtype=torch.int32)
    for tokens in COUNTS:
        seed = 7794 + tokens
        torch.manual_seed(seed)
        x = torch.randn(tokens, 2304, dtype=torch.bfloat16, device="cuda")
        ids = torch.randn(tokens, 128, device="cuda").topk(8).indices
        gamma = torch.randn(tokens, 8, device="cuda").softmax(1) * 8
        rows = ids.numel()
        route = moe_align_block_size(ids.int(), 16, 128, mapping, pad_sorted_ids=True,
                                     ignore_invalid_experts=True)
        pairs = ops.project(x, *w13, route, rows, 8)

        def baseline():
            g, u = pairs[:, ::2].float(), pairs[:, 1::2].float()
            sig = g.sigmoid()
            g = 4 * (g / 4).tanh()
            u = 25 * (u / 25).tanh()
            act = (((g * sig) * u) * gamma.reshape(-1, 1)).bfloat16()
            return ops.project(act, *w2, route, rows, 1)

        def activate():
            act = ops.fusion.activate(pairs, gamma, table)
            return ops.project(act, *w2, route, rows, 1)

        def optimized():
            act, mx = ops.prepare(pairs, gamma, table, nv)
            return ops.project(act, *w2, route, rows, 1, prepared=mx)

        if arm == "B":
            down = baseline()

            def reduce():
                return down.view(tokens, 8, 2304).sum(1, dtype=torch.float32).bfloat16()

            result = measure(torch, reduce, lambda: ops.fusion.combine(down, x), down.neg_, 64)
        else:
            left = activate if vs_activation else baseline
            right = activate if arm == "activation" else optimized
            if vs_activation and not torch.equal(baseline().view(torch.int16), activate().view(torch.int16)):
                raise ValueError("Activation path differs from the original control")
            result = measure(torch, left, right, pairs.neg_, 16 if tokens <= 8 else 4)
        yield dict(layer=layer, format="nvfp4" if nv else "mxfp8", tokens=tokens,
                   seed=seed, arm=arm, vs_activation=vs_activation, diagnostic=True, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--vs-activation", action="store_true",
                        help="Time A against the activation-only path in the same process")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.vs_activation and args.arm != "A":
        parser.error("The activation-only comparator requires A")
    if checkpoint_check(args.checkpoint, hash_weights=True):
        parser.error("Require verified Mini checkpoint")
    from cdna2.bench import build_identity
    from cdna2.components import gpu
    from cdna2.runtime import check_version
    from cdna2_inkling.ops import cdna2 as ops
    from safetensors import safe_open

    torch, devices = gpu()
    if len(devices) != 1 or "MI210" not in torch.cuda.get_device_name() or ops.MINI_FUSION != args.arm:
        parser.error("Require a matching site on one MI210")
    path, = [args.checkpoint / f["name"] for f in models()[MINI]["files"]
             if f["name"].startswith("model-") and f["name"].endswith(".safetensors")]
    args.output.mkdir(parents=True)
    save(args.output / "receipt.json", dict(diagnostic=True, arm=args.arm, vs_activation=args.vs_activation,
                                            vllm=check_version(),
                                            **build_identity()))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), safe_open(str(path), framework="pt", device="cpu") as weights:
        for layer in (0, 20):
            for row in cases(torch, ops, weights, layer, args.arm, args.vs_activation):
                append(args.output / "components.jsonl", row)
                print(layer, row["tokens"], row["median_ms"], flush=True)
    stream.synchronize()


if __name__ == "__main__":
    main()
