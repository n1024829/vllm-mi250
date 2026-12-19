"""Extra CPU checks of the full W13 stride, W2 input and real post-softcap rows."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton.runtime.interpreter as ti

from cdna2.io import read, save, sha
from fusion_reference import activate
from mini100_offline import load, prepare
from prefill_interpret import bf, buf, cast, dot, quantize, reference, unpack


def check_scores(ns, path):
    with np.load(path, allow_pickle=False) as data:
        for rows in range(1, 5):
            x = data[f"c{rows}"]
            n = x.shape[1]
            assert x.dtype == np.uint16 and n >= 200058 and len(x) == rows
            ids = np.full((rows,196), -1, np.int32)
            out = np.full(rows, -1, np.int64)
            ns["_pick_tile"][(196,rows)](buf(x, True), buf(ids), n, 200058, 1024)
            assert ((ids >= 0) & (ids < 200058)).all()
            ns["_pick_finish"][(rows,)](buf(x, True), buf(ids), buf(out), n, 196, 256)
            np.testing.assert_array_equal(out, unpack(x[:, :200058]).argmax(1))
    return 10


def full(ns, shard):
    # One real expert for all 72 tiles. Eight distinct input tokens route to
    # this expert at different top-eight slots. Other experts' rows stay poison.
    with shard.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    def first(suffix, dtype):
        spec = header["model.llm.layers.0.mlp.experts.w13_weight"+suffix]
        return np.memmap(shard, dtype, mode="r", offset=8+size+spec["data_offsets"][0],
                         shape=tuple(spec["shape"])).reshape(-1)[:np.prod(spec["shape"][1:], dtype=int)].copy()
    w = first("", np.uint8).reshape(1,2304,1152)
    s = first("_scale", np.uint8).reshape(1,2304,144)
    maxima, den = first("_amax", np.float32), first("_outer_scale_denominator", np.float32)
    cols = np.arange(8, dtype=np.int32)*9
    route = [np.pad(cols[::-1], (0,8), constant_values=64), np.array([0],np.int32), np.array([16],np.int32)]
    rng = np.random.default_rng(250)
    gamma = rng.random(64, dtype=np.float32)
    x = unpack(np.arange(65536, dtype=np.uint16))
    table = np.stack([(4*np.tanh(x/4)) * (1/(1+np.exp(-x))), 25*np.tanh(x*np.float32(1/25))])
    bits, peaks = quantize(unpack(bf(rng.standard_normal((8,2304), dtype=np.float32))), True)
    act = bits.view(np.float16)
    expected = []
    for start in range(0,2304,32):
        bank = (w[:,start:start+32], s[:,start:start+32], maxima, den)
        # For this one-expert subproblem each input is used once.
        expected.append(reference(np.zeros((8,1), np.int32), act.astype(np.float32), peaks, bank, True, 1))
    oracle = bf(activate(np.concatenate(expected, axis=1), gamma[cols]))
    out = np.full((65,1152), 0x7fff, np.uint16)
    ns["_activated_w13"][(1,72)](*map(buf, [gamma,table,act,w,s,peaks,maxima,den,*route]), buf(out,True),
                                 64, K=2304,N=2304,REPEAT=8,NV=True,BM=16,BN=32,BK=128,LOADER=2)
    np.testing.assert_array_equal(out[cols], oracle)
    assert (np.delete(out, cols, axis=0) == 0x7fff).all()
    data, rowmax = quantize(unpack(oracle), True)
    actual = np.zeros_like(data).view(np.float16)
    amax = np.zeros_like(rowmax)
    ns["_quantize_rows"][(8,)](buf(out[cols],True),buf(actual),buf(amax),1152,2048,True)
    np.testing.assert_array_equal(actual.view(np.uint16), data)
    np.testing.assert_array_equal(amax, rowmax)
    return oracle.size


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("builds","head","checkpoint","out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sites = prepare(args.builds)
    head = read(args.head/"summary.json")
    assert head["sites"] == sites and head["fixture"] == sha(args.head/"scores.npz")
    ns = load(args.builds)
    shard, = args.checkpoint.glob("model-*.safetensors")
    from cdna2.models import MINI, models
    assert sha(shard) == next(f["sha256"] for f in models()[MINI]["files"] if f["name"] == shard.name)
    with (patch.object(ti.InterpreterBuilder, "cast_impl", cast),
          patch.object(ti.InterpreterBuilder, "create_dot", dot),
          np.errstate(invalid="ignore", divide="ignore", over="ignore")):
        count = full(ns, shard)
        picks = check_scores(ns, args.head/"scores.npz")
    report = dict(cpu_only=True, activated=count, quantized=count, real_rows=picks, sites=sites,
                  fixture=head["fixture"])
    save(args.out, report)
    print(report)
