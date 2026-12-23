"""Diagnostic graph only. Retain 15 decode rows in device buffers for the next teacher call."""

import argparse
import time
from pathlib import Path

from vllm_cdna2 import serve
from vllm_cdna2.catalog import MINI, checkpoint_check, model_shape, models
from vllm_cdna2.io import append, rows, save
from vllm_cdna2.runtime import build_identity


def install(layers, directory, *, unsplit=False):
    import torch

    buffers = {}
    current = {}

    def observe(stage, tensor, *, detail=False):
        positions = current["positions"]
        decode = positions.numel() == 1
        if not decode and (positions.numel() != 144 or not (directory / "compare.ready").exists()):
            return
        key = (current["layer"], current["pass"], stage)
        if decode:
            # No CPU reads during capture. Use the replayed position as the
            # index. Dummy forwards can have positions outside this request.
            if key not in buffers:
                buffers[key] = (tensor.new_empty((16, tensor.shape[-1])), positions.new_full((16,), -1))
            values, tags = buffers[key]
            index = positions.reshape(-1).long() % 16
            values.index_copy_(0, index, tensor.reshape(1, -1))
            tags.index_copy_(0, index, positions.reshape(-1))
            return
        if key not in buffers:
            raise ValueError(f"Missing incremental stage {key}")
        values, tags = buffers[key]
        if tags[:15].tolist() != list(range(128, 143)) or positions.tolist() != list(range(144)):
            raise ValueError("Incomplete incremental trace or unexpected prefill positions")
        a, b = values[:15].contiguous().cpu(), tensor[128:143].contiguous().cpu()
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or not torch.isfinite(a).all()
            or not torch.isfinite(b).all()
        ):
            raise ValueError("Invalid layer comparison")
        if detail:
            torch.save(dict(decode=a, teacher=b), directory / f"{key[0]}-{key[1]}-{stage}.pt")
        bits = torch.int16 if a.element_size() == 2 else torch.int32
        different = a.view(bits) != b.view(bits)
        delta = (a.float() - b.float()).abs()
        records = []
        for j in range(15):
            at = int(delta[j].argmax())
            records.append(
                dict(
                    position=j + 2,
                    differing=int(different[j].sum()),
                    max_abs=float(delta[j, at]),
                    coordinate=at,
                    incremental=float(a[j, at]),
                    prefill=float(b[j, at]),
                )
            )
        append(
            directory / ("detail.jsonl" if detail else "layers.jsonl"),
            dict(
                layer=key[0], loop_pass=key[1], stage=stage, dtype=str(a.dtype), width=a.size(1), rows=records
            ),
        )

    from vllm_cdna2.models.inkling2_mini import probe_detail

    probe_detail.install(current, observe, directory, unsplit=unsplit)

    def attention(index):
        def pre(module, args, kwargs):
            current.update(layer=index, positions=args[0], **{"pass": kwargs.get("pass_idx", 0)})
            observe("attention_input", args[1])

        return pre

    for i, layer in enumerate(layers):
        layer.attn.register_forward_pre_hook(attention(i), with_kwargs=True)
        layer.mlp.register_forward_pre_hook(lambda mod, args: observe("expert_input", args[0]))
        for stage, module in (
            ("attention", layer.attn),
            ("attention_conv", layer.attn_sconv),
            ("expert", layer.mlp),
            ("residual", layer.mlp_sconv),
        ):
            module.register_forward_hook(lambda mod, args, out, label=stage: observe(label, out))


def summarise(data):
    visits = [(i, 0) for i in range(6)] + [(i, p) for p in range(3) for i in range(6, 18)]
    visits += [(i, 0) for i in range(18, 24)]
    stages = ("attention_input", "attention", "attention_conv", "expert_input", "expert", "residual")
    if [(r["layer"], r["loop_pass"], r["stage"]) for r in data] != [
        (i, p, stage) for i, p in visits for stage in stages
    ]:
        raise ValueError("Missing or reordered layer observations")
    for row in data:
        if [v.get("position") for v in row["rows"]] != list(range(2, 17)):
            raise ValueError("Missing or reordered decode tags")
    result = {}
    for j in range(15):
        first = next((r for r in data if r["rows"][j]["differing"]), None)
        result[str(j + 2)] = (
            dict(layer=first["layer"], loop_pass=first["loop_pass"], stage=first["stage"], **first["rows"][j])
            if first
            else None
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("eager", "decode-graph"), default="decode-graph")
    parser.add_argument("--chunked", action="store_true")
    parser.add_argument("--batch-invariant", action="store_true")
    parser.add_argument("--chunk-budget", type=int, choices=(256, 512, 1024), default=512)
    parser.add_argument("--unsplit", action="store_true", help="Use prefill attention even at one token")
    args = parser.parse_args()
    if args.chunked and (args.mode != "eager" or args.unsplit):
        parser.error("Chunk alignment requires eager and the actual planner")
    if not args.chunked and (args.chunk_budget != 512 or args.batch_invariant):
        parser.error("Budget and invariance controls are for --chunked")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if checkpoint_check(args.checkpoint, hash_weights=True) or any(out.iterdir()):
        parser.error("Require pinned checkpoint and empty directory")
    trial = dict(
        runtime="plugin",
        tp=1,
        mode=args.mode,
        checkpoint=str(args.checkpoint),
        prefix_cache=False,
        layer_diagnostic=not args.chunked,
        chunk_diagnostic=args.chunked,
        chunk_budget=args.chunk_budget,
        invariant="1" if args.batch_invariant else None,
        unsplit=args.unsplit,
        shape=model_shape(models()[MINI]),
        **build_identity(),
    )
    save(out / "config.json", trial)
    with serve.serving(trial, out) as dispatch:
        (out / "compare.ready").touch(exist_ok=False)
        if args.chunked:
            from vllm_cdna2.models.inkling2_mini import chunk_probe

            return chunk_probe.run(out, trial["invariant"])
        result = serve.decode_consistency(out, list(range(2, 130)))
        save(out / "result.json", dict(result, unsplit=args.unsplit, diagnostic=True))
        if args.mode == "decode-graph":
            for _ in range(12):
                counts = serve.graph_counts((out / "logs/server.log").read_text(errors="replace"))
                if counts.get("1", 0) >= 30:
                    break
                time.sleep(1)
            dispatch.update(full_graph_counts=counts, graph_replay_verified=counts.get("1", 0) >= 30)
            save(out / "dispatch.json", dispatch)
        first = summarise(rows(out / "layers.jsonl"))
        save(out / "first.json", first)
        print(result["max_difference"], first["2"], first["6"], flush=True)
        if not result["stream_match"] or (
            args.mode == "decode-graph" and not dispatch["graph_replay_verified"]
        ):
            raise ValueError("Incomplete stream or replay evidence")


if __name__ == "__main__":
    main()
