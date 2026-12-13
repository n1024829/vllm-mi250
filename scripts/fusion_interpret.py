"""Execute the staged Mini kernels with the Triton 3.9 CPU interpreter only."""
import argparse
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton.language as tl
import triton.runtime.interpreter as ti

from cdna2.io import read, save, sha
from dspark_interpret import Buffer
from fusion_compile import load
import fusion_reference as ref

if not __debug__ or os.environ.get("TRITON_INTERPRET") != "1":
    raise RuntimeError("Require TRITON_INTERPRET=1 in a separate CPU process")

native_cast = ti.InterpreterBuilder.cast_impl


def cast(self, src, dst):
    if src.dtype.scalar == tl.bfloat16 and dst.scalar == tl.float32:
        return ti.TensorHandle((src.data.astype(np.uint32) << 16).view(np.float32), tl.float32)
    if src.dtype.scalar == tl.float32 and dst.scalar == tl.bfloat16:
        # The stock interpreter truncates. Round by comparing the discarded
        # half with the midpoint (independent of the oracle's bias addition).
        u = src.data.view(np.uint32)
        low, high = u & 65535, u >> 16
        up = (low > 32768) | ((low == 32768) & (high % 2 == 1))
        out = np.where(np.isnan(src.data), 0x7fc0, high + up)
        return ti.TensorHandle(out.astype(np.uint16), tl.bfloat16)
    return native_cast(self, src, dst)


def buf(a, bf=False):
    b = Buffer(np.ascontiguousarray(a))
    if bf:
        b.dtype = "bfloat16"
    return b


def bits(a):
    return a.view(np.uint32 if a.dtype.itemsize == 4 else np.uint16)


def compare(stage, case, expected, actual, reject=False):
    assert expected.shape == actual.shape and expected.dtype == actual.dtype
    mask = bits(expected) != bits(actual)
    if mask.any():
        index = tuple(map(int, np.unravel_index(mask.argmax(), mask.shape)))
        row = index[0]
        result = dict(**case, stage=stage, slot=row % 8 if stage != "combine" else "sum",
                      row=row, column=index[1] if len(index) == 2 else None,
                      expected=hex(int(bits(expected)[index])), actual=hex(int(bits(actual)[index])))
        if reject:
            return result
        raise AssertionError(result)
    if reject:
        raise AssertionError("Mutation went undetected: " + stage)


def quantize(kernel, data, gamma, nv, table=None):
    m = len(data)
    out = buf(np.full((m, 1152), -3, np.float16) if nv else np.full((m, 1152), 7, np.uint16), not nv)
    maximum = buf(np.full(m, -5, np.float32))
    args = [buf(data.view(np.int32))] if gamma is not None else [buf(data, True)]
    if gamma is not None:
        args.extend([buf(gamma), table])
    kernel[(m,)](*args, out, maximum, K=1152, B=2048, NV=nv)
    return out.a.view(np.uint16), maximum.a


def activate(kernel, pairs, gamma, table):
    out = buf(np.empty((len(pairs), 1152), np.uint16), True)
    kernel[(len(pairs),)](buf(pairs.view(np.int32)), buf(gamma), table, out, K=1152, B=2048)
    return out.a


def combine(kernel, down, padding):
    out = buf(np.full((len(padding), 2304), 65535, np.uint16), True)
    kernel[(len(padding), 9)](buf(down, True), out, H=2304, BLOCK=256)
    out.a[padding] = 0  # unchanged post-sum masked_fill_ in the forward
    return out.a


def dot(self, a, b, d, input_precision, max_num_imprecise_acc):
    # Exactly one signed unit per output, so no MFMA order assumption.
    def fp(t):
        return ref.unpack(t.data) if t.dtype.scalar == tl.bfloat16 else t.data.astype(np.float32)
    return ti.TensorHandle(fp(a) @ fp(b) + d.data, tl.float32)


def routed_tile(kernel, bits_in, maxima, nv):
    # Exercise the unmodified packed LUT loader and epilogue with true
    # expert strides but launch only the first 32 output columns.
    experts = np.array([127, 0, 62, 63, 64, 90, 1, 4], dtype=np.int32)
    ids = np.stack([experts, experts[::-1]])
    sorted_rows = np.full((8, 16), 16, np.int32)
    weights = np.zeros((128, 2304, 576 if nv else 1152), np.uint8)
    scales = np.zeros((128, 2304, 72 if nv else 36), np.uint8)
    for i, e in enumerate(experts):
        sorted_rows[i, :2] = i, 15-i
        scales[e, :32] = 56 if nv else 127
        for j in range(32):
            col = (int(e) + j) % 1152
            if nv:
                weights[e, j, col//2] = (10 if e % 2 else 2) << (4*(col % 2))
            else:
                weights[e, j, col] = 184 if e % 2 else 56
    out = buf(np.full((16, 2304), 0x1234, np.uint16), True)
    x = buf(bits_in.view(np.float16) if nv else bits_in, not nv)
    peak = buf(maxima)
    with patch.object(ti.InterpreterBuilder, "create_dot", dot):
        kernel[(8, 1)](x, buf(weights), buf(scales), peak, buf(np.ones(128, np.float32)),
                       buf(np.ones(1, np.float32)), buf(sorted_rows), buf(experts), buf(np.array([128], np.int32)),
                       out, 16, K=1152, N=2304, REPEAT=1, NV=nv, BM=16, BN=32, BK=128 if nv else 64, LOADER=2)
    assert (out.a[:, 32:] == 0x1234).all()
    return ids, out.a[:, :32]


def run(builds, output, torch_math):
    kernels, identities = {}, {}
    for v in ("control", "A", "activation", "B"):
        kernels[v], identities[v] = load(builds, v)
    prepare = kernels["A"]["_mini_prepare"]
    gate = kernels["activation"]["_mini_activate"]
    merge = kernels["B"]["_mini_sum8"]
    old = kernels["control"]["_quantize_rows"]
    report = dict(synthetic=True, device_execution=False, builds=identities,
                  adapters=["BF16 exact widening, BF16 RNE, canonical quiet NaN", "signed one-hot FP32 dot"],
                  triton="3.9.0", numpy=np.__version__, interpreter=sha(ti.__file__),
                  cases=[], negative_witnesses=[])
    evidence = read(torch_math)
    assert evidence["helper_sha"] == identities["A"]["sources"]["cdna2/fusion_ops.py"]
    assert evidence["table_sha"] == sha(torch_math.with_suffix(".npy"))
    assert evidence["patterns"] == 65536
    assert len(evidence["comparisons"]) == 14 and not any(
        c["operands"] or c["table_vs_torch"] for c in evidence["comparisons"])
    table = buf(np.load(torch_math.with_suffix(".npy")))
    oracle = np.load(torch_math.with_suffix(".npz"))
    report.update(table=evidence["table_sha"], torch=evidence["torch"], oracle=sha(torch_math.with_suffix(".npz")))
    neg = report["negative_witnesses"]
    for t in (1, 8, 15, 16, 17, 65, 128):
        seed = 7120 + t
        pairs, gamma, ids, padding = ref.inputs(t, seed)
        raw = ref.activate(pairs, gamma)
        boundary = oracle[str(t)]
        got = activate(gate, pairs, gamma, table)
        for nv in (True, False):
            case = dict(seed=seed, format="nvfp4" if nv else "mxfp8", tokens=t,
                        shape=list(pairs.shape), experts=128, topk=8)
            compare("activation", case, boundary, got)
            expected, maxima = ref.quantize(ref.unpack(boundary), nv)
            actual, maximum = quantize(prepare, pairs, gamma, nv, table)
            control, control_max = quantize(old, boundary, None, nv)
            compare("unfused", case, expected, control)
            compare("prepared", case, expected, actual)
            if nv:
                compare("max", case, maxima, maximum)
                compare("control_max", case, maxima, control_max)
            else:
                assert np.isnan(maximum[3]) and np.array_equal(np.isnan(maximum), np.isnan(control_max))
            ref.scalar_check(ref.unpack(boundary[5]), nv, expected[5])
            down = ref.down(expected, maxima, ids)
            routed = ref.down(actual, maximum if nv else None, ids)
            compare("routed", case, down, routed)
            result = combine(merge, routed, padding)
            compare("combine", case, ref.combine(down, padding), result)
            if t in (8, 65):
                # Hold a finite row fixed at the end of a different batch.
                single = slice(-8, None)
                a, m = quantize(prepare, pairs[single], gamma[-1:], nv, table)
                compare("solo", case, actual[single], a)
                if nv:
                    compare("solo_max", case, maximum[single], m)
                compare("solo_sum", case, result[-1:], combine(merge, routed[single], padding[-1:]))
            if t == 8:
                # Use finite, ordinary rows for W2, including nonzero signs
                # and remapped experts. A dot accumulation starts at +0.
                tile_ids, tile = routed_tile(kernels["A"]["_grouped_mm"], actual[8:24], maximum[8:24], nv)
                target = ref.down(expected[8:24], maxima[8:24] if nv else None, tile_ids)[:, :32]
                target[(target & 32767) == 0] = 0
                compare("W2 first tile", case, target, tile)
                case["interpreted_w2_outputs"] = int(tile.size)
                neg.extend([
                    compare("capped sigmoid", case, boundary, ref.bf(ref.activate(pairs, gamma, capped_sigmoid=True)), True),
                    compare("unrounded", case, expected, ref.quantize(raw, nv)[0], True),
                    compare("shifted gamma", case, boundary, activate(gate, pairs, np.roll(gamma, 1, 1), table), True),
                    compare("wrong slot", case, down, ref.down(expected, maxima, ids[:, ::-1]), True),
                ])
            if t == 1:
                # Exact dyadic activation ramp: gate fixed, small up inputs
                # round back onto their BF16 grid after the cap. Include
                # E2/E4 midpoints, MAE ties, zeros and large scale jumps.
                edge = np.zeros((8, 2304), np.float32)
                edge[:, ::2] = 1
                edge[:, 1::2] = np.resize(np.array([0., -0., .25, .75, 1.25, 1.75, 2.5, 3.5,
                                                     5., 6., .125, 1.0625, 1.1875, 2., 3., 4.]), 1152) / 65536
                edge[0, -1] = 1536/65536
                edge[1, 63::64] = 448/65536
                edge[2, 1::2] = 0
                edge[3, 1::2] = 4/65536
                edge[4, 1] = -float("nan")
                edge[5, 1::2] *= np.float32(2**-110)
                edge = ref.bf(edge)
                weights = np.full((1, 8), 1 / (4*np.tanh(.25)/(1+np.exp(-1.))), np.float32)
                baseline = ref.bf(ref.activate(edge, weights))
                compare("midpoints", case, baseline, activate(gate, edge, weights, table))
                exact, rowmax = ref.quantize(ref.unpack(baseline), nv)
                prepared, peak = quantize(prepare, edge, weights, nv, table)
                unfused, _ = quantize(old, baseline, None, nv)
                compare("unfused scale ties", case, exact, unfused)
                compare("scale ties", case, exact, prepared)
                if nv:
                    compare("tie max", case, rowmax, peak)
                case["edge_rows"] = len(edge)
                values = np.zeros((8, 2304), np.float32)
                values[:, 0] = [2**40, 1, 0, 0, -(2**40), 1, 0, 0]
                values[0, 1:6] = [-0., np.inf, -np.inf, np.nan, 1.]
                values[1, 5:7] = [1/256, 1/256]
                values[0, 6] = 1 + 1/128
                bf = ref.bf(values)
                serial = np.add.accumulate(values, axis=0)[-1:]
                answer = ref.combine(bf, padding)
                compare("combine", case, answer, combine(merge, bf, padding))
                neg.append(compare("serial cancellation", case, answer, ref.bf(serial), True))
            case.update(activation_sha=hashlib.sha256(got).hexdigest(), operand_sha=hashlib.sha256(actual).hexdigest(),
                        output_sha=hashlib.sha256(result).hexdigest(), exact=True)
            report["cases"].append(case)
            print(t, case["format"], "exact", flush=True)
            save(output, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("torch_math", type=Path)
    args = cli.parse_args()
    with patch.object(ti.InterpreterBuilder, "cast_impl", cast), np.errstate(
            invalid="ignore", over="ignore", divide="ignore"):
        run(args.builds, args.output, args.torch_math)
    assert ti.InterpreterBuilder.cast_impl is native_cast
