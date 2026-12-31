"""One MI210, one Mini TP2 rank layout. No distributed or model launch."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import mini_reader_device as probe
from scripts.mini_reader_device import emit, require
from tests.helpers.mini_reader_gate import CHECKS

CASES = {
    "compact-one": (128, ((4088, 1),)),
    "compact-two": (128, ((4088, 8), (4088, 8))),
    "short-in-long": (8217, ((4088, 8), (4088, 8))),
    **{key: (8217, case) for key, case in CHECKS.items()},
    "shared": (8217, CHECKS["burst"]),
    "shared-single": (8217, ((262186, 1), (262184, 1))),
}
ARMS = ("control", "q8v+base", "q8v+base+suffix")


def digest(y):
    return hashlib.sha256(y.view(torch.int16).cpu().numpy().tobytes()).hexdigest()


class Rank(probe.Run):
    def __init__(self, ns, data, splits):
        super().__init__(ns, data, 12, splits)
        self.k, self.v = self.kv.transpose(1, 2).split(128, dim=-1)
        self.meta = dict(
            block_table=self.table,
            cache_seqlens=self.seq,
            cu_seqlens_q=self.cu,
            max_query_len=8,
            num_actual_tokens=self.nt,
            softmax_scale=128**-0.5,
            is_local=False,
            num_splits=self.splits,
        )
        self.args = (self.q, self.k, self.v, self.bias, self.gate, self.sink, self.y.view(self.nt, 1536))

    def read(self, arm, offset, capture=False):
        from vllm_cdna2.models.inkling2_mini import q8_reader

        require(not offset and not capture and arm in ARMS, "Unknown rank launch")
        if arm == "control":
            return super().read(arm, offset)
        return q8_reader.launch(
            self.q,
            self.k,
            self.v,
            self.bias,
            self.parts,
            self.mass,
            self.table,
            self.seq,
            self.cu,
            128**-0.5,
            self.splits,
        )


def controls(path, reverse):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    require(rows, "Missing pass")
    final = rows[-1]
    require(
        final["kind"] == "complete"
        and final["stage"] == "layout"
        and final["reverse"] is reverse
        and set(final["controls"]) == set(CASES),
        "Incomplete first pass",
    )
    require(all(not row.get("diff") for row in rows), "Prior mismatch")
    code = {}
    evidence = {}
    for row in rows[:-1]:
        kind = row["kind"]
        require(kind != "complete", "Multiple completions")
        if kind == "code":
            require(row["sha256"] not in code, "Duplicate binary")
            code[row["sha256"]] = row["name"]
        if kind in ("slice", "replay"):
            key = (row["case"], row["arm"], kind)
            require(key not in evidence, "Duplicate rank evidence")
            evidence[key] = row["code" if kind == "slice" else "digest"]

    expected = {(case, arm, kind) for case in CASES for arm in ARMS for kind in ("slice", "replay")}
    require(evidence.keys() == expected, "Incomplete rank controls")
    q16 = {}
    for name, ref in final["controls"].items():
        q16[name] = evidence[name, "control", "slice"]
        require(
            code.get(q16[name]) == "_reader_control"
            and code.get(ref["binary"]) == "_reader_q8v"
            and all(evidence[name, a, "slice"] == ref["binary"] for a in ARMS[1:])
            and all(evidence[name, a, "replay"] == ref["output"] for a in ARMS),
            "Wrong rank binary or output",
        )
    # Keep the original receipt format. The slice records identify the Q16
    # binary even on passes recorded before this cross-pass check was added.
    return final["controls"], q16


def matched_controls(forward, reverse):
    require(forward and forward != reverse, "Need both layout passes")
    first = controls(forward, False)
    require(controls(reverse, True) == first, "Layout pass changed")
    return first[0]


def layout(run, out, name, case, reference):
    from vllm_cdna2.models.inkling2_mini import q8_reader

    q8_reader.check(*run.args, **run.meta)
    _, graphs, expected = probe.check_run(run, out, name, case, ARMS)
    code = probe.metadata(run.read(ARMS[1], 0))
    require(
        code["wavefront_size"] == 64
        and code["lds"] == 16384
        and code["config"]["matrix_instr_nonkdim"] == 16
        and code["config"]["num_warps"] == 4,
        "Unexpected Q8 layout",
    )
    result = dict(output=digest(expected["control"]), binary=code["sha256"])
    require(reference is None or reference == result, "Layout pass changed")
    probe.measure(name, run, graphs, expected)
    return result


def exact(name, change, ref, y):
    require(torch.isfinite(y).all(), "Nonfinite output")
    if not torch.equal(ref.view(torch.int16), y.view(torch.int16)):
        diff = probe.delta(ref.float().cpu().numpy(), y.float().cpu().numpy())
        emit("mismatch", case=name, change=change, diff=diff)
        raise ValueError("Integrated output mismatch")


def integrated(run, out, name, case, reference):
    from vllm_cdna2.kernels.common.attention import parity
    from vllm_cdna2.models.inkling2_mini import q8_reader

    def decode(enabled=False):
        return q8_reader.decode(*run.args, q8=enabled, **run.meta)

    # Observe the real installed reference dispatch once, outside graph capture.
    original = parity._rel_attention_kernel
    # The local class can survive until cyclic GC. Never close over the fixture.
    expected_grid = (run.splits, 4, run.n)
    seen = []

    class Observe:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                require(grid == expected_grid and kwargs["BLOCK_Q"] == 16, "Reference grid")
                obj = original[grid](*args, **kwargs)
                info = probe.record(out, obj, "_rel_attention_kernel")
                require(info["ops"].get("v_mfma_f32_32x32x8bf16_1k") == 48, "Unexpected Q16 MFMA")
                seen.append(info["sha256"])
                return obj

            return launch

    with patch.object(parity, "_rel_attention_kernel", Observe()):
        q8_reader.decode(*run.args, **run.meta)
    frozen = run.y.clone()
    require(len(seen) == 1 and digest(frozen) == reference["output"], "Installed Q16 changed")
    info = probe.record(out, decode(True), "_reader_q8v")
    require(info["sha256"] == reference["binary"], "Q8 binary differs from screened launch")
    exact(name, "enable", frozen, run.y)
    graphs = {"control": probe.capture(decode), "q8v": probe.capture(lambda: decode(True))}

    def replay(what):
        # The disabled eager reference also establishes the expected response to mutations.
        decode()
        expected = run.y.clone()
        for graph in graphs.values():
            run.y.fill_(torch.nan)
            graph.replay()
            exact(name, what, expected, run.y)
        return expected

    live = sum(n for _, n in case)
    first = case[0][1]
    require(not frozen[live:].any() and frozen[:live].any(), "Padding")
    slot = int(run.table[0, 1])
    for change, page in (("alias", int(run.table[0, 0])), ("replace", len(run.kv) - 1)):
        run.table[0, 1] = page
        value = replay(change)
        require(not torch.equal(value[:first], frozen[:first]), "Stale result")
        exact(name, "isolation", frozen[first:], value[first:])
    run.table[0, 1] = slot
    cu, seq = run.cu.clone(), run.seq.clone()
    run.cu[1:].fill_(1)
    run.seq.zero_()
    run.seq[0] = 65
    require(not replay("shrink")[1:].any(), "Stale padding")
    run.cu.zero_()
    run.seq.zero_()
    require(not replay("cancel").any(), "Cancelled rows")
    run.cu.copy_(cu)
    run.seq.copy_(seq)
    exact(name, "refill", frozen, replay("refill"))
    probe.paired(name, "integrated", graphs)
    exact(name, "replay", frozen, replay("timed"))
    graphs.clear()
    restored = probe.capture(decode)
    run.y.fill_(torch.nan)
    restored.replay()
    exact(name, "rollback", frozen, run.y)
    emit(
        "rollback",
        case=name,
        control=seen[0],
        code=info["sha256"],
        output=digest(run.y),
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--layout", type=Path, help="Verify against the first layout pass")
    parser.add_argument("--integrate-q8", type=Path, help="Opt in only after two matching layout passes")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()

    import triton

    from vllm_cdna2.kernels.common import attention
    from vllm_cdna2.kernels.common.attention import parity

    probe.identity()
    require(triton.knobs.amd.use_buffer_ops and attention.attention is parity, "Stock parity only")
    if args.integrate_q8:
        ref = matched_controls(args.layout, args.integrate_q8)
    else:
        ref = controls(args.layout, False)[0] if args.layout else {}
        if args.reverse != bool(ref):
            raise ValueError("Reverse layout needs first pass")
    stage = "integrated" if args.integrate_q8 else "layout"
    args.out.mkdir()
    build, _, kernels = probe.load(args.inputs)
    ns = probe.compile_lab(build, kernels, ("control",))
    results = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in reversed(CASES) if args.reverse else CASES:
            pages, case = CASES[name]
            torch.cuda.reset_peak_memory_stats()
            width = max(n for _, n in case)
            data = probe.fixture(case, name.startswith("shared"), heads=12, pages_per_row=pages, width=width)
            splits = attention.plan_target_decode_attention(False, len(case), width, 12, 4, 1024)
            require(splits == 52 // len(case), "Expected MI210 split plan")
            run = Rank(ns, data, splits)
            run.meta.update(max_query_len=width, num_actual_tokens=sum(n for _, n in case))
            emit(
                "fixture",
                case=name,
                shape=case,
                stage=stage,
                pages=pages,
                splits=splits,
                strides=[x.stride() for x in run.args],
            )
            action = integrated if args.integrate_q8 else layout
            results[name] = action(run, args.out, name, case, ref.get(name))
            del run, data
    torch.cuda.synchronize()
    emit("complete", stage=stage, reverse=args.reverse, controls=results)


if __name__ == "__main__":
    main()
