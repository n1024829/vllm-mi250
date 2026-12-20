"""Compare optimized CPU components to the pinned eager paths, without downloads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import torch

from vllm_cdna2.catalog import DATA, MISTRAL5
from vllm_cdna2.io import save, sha
from vllm_cdna2.models.mistral5 import mistral5 as fixtures
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_probe as probe


def check_weights(tensors, prepared, ref):
    results = {}
    for key, bank in prepared.items():
        if not isinstance(bank, fast.MXLinear):
            continue
        name = key.removesuffix(".weight")
        scale = tensors[name + ".qscale_weight"]
        q, e = (ref.quantize_weight_to_mxfp8 if ref else cpu.mx_weight)(tensors[key], scale)
        probe.compare((bank.raw, bank.codes), (q.view(torch.uint8), e))
        for i, decoded in enumerate(bank.tiles()):
            rows = slice(i * fast.TILE, (i + 1) * fast.TILE)
            expected = q[rows].float() * scale[rows].repeat_interleave(32, -1)
            probe.compare(decoded.view(torch.int32), expected.view(torch.int32))
        x = torch.linspace(-1.0, 1.0, bank.raw.shape[1]).view(1, -1).to(cpu.BF)
        control = cpu.linear(x, tensors, name)
        probe.compare(cpu.linear(x, prepared, name), control)
        results[name] = dict(
            decoder=bank.variant,
            words=q.numel(),
            low=int(e.min()),
            high=int(e.max()),
            packed_bytes=q.numel() + e.numel(),
            output=probe.fingerprint(control),
        )
    return results


def verify_windows(t, cfg):
    streams = torch.randn(5, 3, cfg["dim"], generator=torch.Generator().manual_seed(3)).to(cpu.BF)
    x = cpu.wide_read(
        streams, t["attention_connection.reader.read_logit"], t["attention_norm.weight"], cfg["norm_eps"]
    )
    weights = probe.sub(t, "attention.")
    y, states = cpu.gdp(x, weights, cfg)
    workspace = fast.Verifier(cfg)
    results = []
    for width in fast.WIDTHS:
        probe.compare(workspace.verify(x[1 : 1 + width], weights, states[0]), y[1 : 1 + width])
        for accepted in range(width):
            snapshot = workspace.accept(accepted)
            control = states[1 + accepted]
            probe.compare((snapshot.conv, snapshot.memory), (control.conv, control.memory))
            # Use the *next* token to detect any rejected suffix leaking into history.
            if accepted < 3:
                tail, final = cpu.gdp(x[2 + accepted :], weights, cfg, snapshot)
                probe.compare(
                    (tail, final[-1].memory, final[-1].conv),
                    (y[2 + accepted :], states[-1].memory, states[-1].conv),
                )
        results.append(dict(width=width, prefixes=width, state=probe.fingerprint(snapshot.memory)))
    return results


def check_draft(tensors, prepared, cfg, cases):
    state = draft.inputs(cfg)
    results = []
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="m5-draft") as pool:
        for i, case in enumerate(cases):
            control = draft.prepare(*state, tensors, cfg)
            expected = draft.finish(control, tensors, cfg)
            step, state = draft.optimized_step(state, prepared, cfg, pool)
            probe.compare(step, control)
            probe.compare(state, expected)
            token, hidden, cache = state
            if token != case["token"] or step[-1][0].tolist() != case["experts"] or len(cache) != i + 1:
                raise ValueError("Unexpected draft route, token or KV history")
            results.append(
                dict(
                    token=token,
                    experts=case["experts"],
                    hidden_sha256=probe.fingerprint(hidden),
                    cache_sha256=probe.fingerprint(cache),
                )
            )
    return results


def timings(tensors, prepared, cfg, repeats):
    """Alternate warmed three-step replays, excluding load, preparation and checks."""
    result = {"reference": [], "prepared": []}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="m5-bench") as pool:
        pool.submit(torch.get_num_threads).result()
        for i in range(repeats):
            outputs = []
            for key in list(result)[:: 1 if i % 2 == 0 else -1]:
                state = draft.inputs(cfg)
                start = perf_counter()
                for _ in range(3):
                    if key == "reference":
                        step = draft.prepare(*state, tensors, cfg)
                        state = draft.finish(step, tensors, cfg)
                    else:
                        _, state = draft.optimized_step(state, prepared, cfg, pool)
                result[key].append(perf_counter() - start)
                outputs.append(state)
            probe.compare(*outputs)
    return result


def run(name, root, ref, repeats=0):
    report = dict(
        device_execution=False,
        model=name,
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        sources={
            Path(m).name: sha(m)
            for m in (
                __file__,
                fast.__file__,
                cpu.__file__,
                probe.__file__,
                draft.__file__,
                fixtures.__file__,
            )
        },
        fork=fixtures.FORK if ref else None,
    )
    for is_draft in (False, True):
        model, lock = fixtures.fixture(name, draft=is_draft)
        cfg = model["config"]
        tensors = probe.load(root, lock)
        suffix = "-draft" if is_draft else ""
        part = dict(lock=sha(DATA / f"mistral5-{name}{suffix}.lock.json"))
        report["draft" if is_draft else "target"] = part
        start = perf_counter()
        prepared = fast.prepare(tensors)
        part["prepare_seconds"] = perf_counter() - start
        part["scaled"] = check_weights(tensors, prepared, ref)
        print(name, suffix, "scaled matrices checked", len(part["scaled"]), flush=True)
        if is_draft:
            part["steps"] = check_draft(tensors, prepared, cfg, lock["cases"])
            if repeats:
                part["three_step_cpu_seconds"] = timings(tensors, prepared, cfg, repeats)
        else:
            report["audit"] = fixtures.audit(root, model, lock)
            part["verifier"] = verify_windows(probe.sub(prepared, "layers.0."), cfg)
            baseline = probe.moe_block(probe.sub(tensors, "layers.5."), cfg, lock["experts"], ref)
            actual = probe.moe_block(
                probe.sub(prepared, "layers.5."), cfg, lock["experts"], ref, optimized=True
            )
            if any(baseline[k] != v for k, v in actual.items()):
                raise ValueError(f"Optimized block mismatch: {actual} vs {baseline}")
            part["block"] = actual
        print(name, suffix, "passed", flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=MISTRAL5)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument(
        "--timings", type=int, default=0, help="Paired CPU timing repetitions after parity checks"
    )
    args = cli.parse_args()
    if not __debug__ or args.output.exists() or args.timings < 0:
        cli.error("Use enabled assertions and a fresh report path")
    torch.set_num_threads(2)
    with torch.inference_mode():
        save(
            args.output,
            run(args.name, args.root, probe.controls(args.source) if args.source else None, args.timings),
        )
