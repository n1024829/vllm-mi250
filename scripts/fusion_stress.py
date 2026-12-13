"""Bounded Mini random differential tests, CPU PyTorch then CPU Triton."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cdna2.io import read, save, sha
import fusion_reference as ref


def check(stage, seeds, slots, target, result):
    assert target.shape == result.shape and target.dtype == result.dtype
    dtype = np.uint32 if target.dtype.itemsize == 4 else np.uint16
    a, b = target.view(dtype), result.view(dtype)
    wrong = np.argwhere(a != b)
    if len(wrong):
        idx = tuple(map(int, wrong[0]))
        row = idx[0]
        raise AssertionError(dict(stage=stage, shape=list(a.shape), seed=int(seeds[row]),
                                  slot=int(slots[row]) if slots is not None else "sum",
                                  column=idx[1] if len(idx) == 2 else None,
                                  expected=hex(int(a[idx])), actual=hex(int(b[idx]))))


def token(seed):
    rng = np.random.default_rng(seed)
    # Rotation changes which slot receives each stress distribution.
    pairs = ref.bf(rng.standard_normal((8, 2304), dtype=np.float32) * 5)
    pairs[1] = rng.integers(0, 65536, 2304, dtype=np.uint16)
    pairs[1, (pairs[1] & 32767) >= 0x7f80] = 0x7f7f
    pairs[2, 1::2] = rng.choice(ref.bf([0., -0., .25, .75, 1.25, 2.5, 5., 6.]), 1152)
    pairs[3, :512] = rng.choice(np.array([0x3ff, 0x400, 0x47f, 0x480, 0x2fff, 0x3000, 0x4380,
                                          0x4381, 0x7f7f, 0x8001, 0x8000, 0xc381], np.uint16), 512)
    pairs[4] = pairs[0]
    pairs[5] = 0
    pairs[6] = ref.bf(ref.unpack(pairs[6]) * np.float32(2**-44))
    logits = rng.standard_normal(128) if seed % 7 else np.zeros(128)
    ids, gamma = ref.route(logits.tolist(), [0.] * 128, 8, 8)
    order = rng.permutation(8)
    return pairs[order], np.array(ids)[order], np.array(gamma, np.float32)[order]


def footprint(pairs):
    """Count distinct aligned byte regions. No assumption about cache hits."""
    word = pairs.astype(np.int32)
    mag = word & 32767
    low = np.where(mag < 0x400, mag, 0x400 + (mag & 127))
    high = np.where(mag > 0x7f80, mag - 0x6780, np.minimum(mag, 0x4380) - 0x2b80)
    compact = np.where(mag < 0x3000, low, high) + (word >> 15)*0x1880
    compact[:, 1::2] += 0x3100
    word[:, 1::2] += 65536
    report = {}
    for size in (64, 128):
        for label, index in (("dense", word), ("compact", compact)):
            regions = (index*4) // size
            regions.sort(axis=1)
            counts = 1 + np.count_nonzero(regions[:, :-1] != regions[:, 1:], axis=1)
            report[f"{label}_{size}"] = dict(overall=int(np.unique(regions).size),
                                              median_per_row=float(np.median(counts)),
                                              mean_per_row=float(np.mean(counts)))
    return report


def oracle(path, source, count):
    import torch
    from fusion_torch import architecture

    torch.set_num_threads(2)
    arch, test = architecture()
    table = np.load(source.with_suffix(".npy"))
    evidence = read(source)
    assert sha(test) == evidence["architecture_sha256"] and sha(source.with_suffix(".npy")) == evidence["table_sha"]
    chosen = {k: [] for k in ("pairs", "gamma", "boundary", "seed", "slot")}
    seen = set()
    for start in range(0, count, 16):
        seeds = np.arange(start, min(start+16, count))
        pairs, ids, gamma = map(np.stack, zip(*(token(int(i)) for i in seeds)))
        seen.update(ids.ravel().tolist())
        rows = pairs.reshape(-1, 2304)
        # Follow staged forward exactly. Widening before slicing leaves
        # strided inputs to the CPU sigmoid and flips a tie at seed 47.
        p = torch.from_numpy(rows).view(torch.bfloat16)
        gate, up = p[:, ::2].float(), p[:, 1::2].float()
        sig = gate.sigmoid()
        weight = torch.from_numpy(gamma.reshape(-1, 1))
        act = ((((4 * (gate / 4).tanh()) * sig) * (25 * (up / 25).tanh())) * weight).bfloat16()
        boundary = act.view(torch.uint16).numpy()
        lookup = ref.bf(table[0, rows[:, ::2]] * table[1, rows[:, 1::2]] * gamma.reshape(-1, 1))
        expanded, slots = np.repeat(seeds, 8), np.arange(len(rows)) % 8
        check("activation", expanded, slots, boundary, lookup)
        for nv, fmt in ((True, "NVFP4"), (False, "MXFP8")):
            operand, peak = arch(act, nv)
            gold = operand.to(torch.float16 if nv else torch.bfloat16).view(torch.uint16).numpy()
            quant, maximum = ref.quantize(ref.unpack(lookup), nv)
            check(fmt, expanded, slots, gold, quant)
            if nv:
                check("maximum", expanded, slots, peak.numpy(), maximum)
            down = ref.down(quant, maximum, ids)
            values = torch.from_numpy(down).view(torch.bfloat16).reshape(-1, 8, 2304).float()
            total = torch.zeros_like(values[:, 0])
            for i in range(4):
                total += (0.0 + values[:, i]) + values[:, i+4]
            mask = seeds % 11 == 7
            total[torch.from_numpy(mask)] = 0
            check(fmt + " reduction", seeds, None, total.bfloat16().view(torch.uint16).numpy(),
                  ref.combine(down, mask))
        # Retain one routed row per seed for direct interpreter execution.
        slot = seeds % 8
        index = np.arange(len(seeds))*8 + slot
        for key, value in zip(chosen, (rows[index], gamma.reshape(-1)[index], boundary[index], seeds, slot),
                              strict=True):
            chosen[key].append(value)
        if start % 256 == 0:
            print("oracle", start, flush=True)
    fixture = {k: np.concatenate(v) for k, v in chosen.items()}
    np.savez(path.with_suffix(".npz"), **fixture)
    save(path, dict(device_execution=False, torch=torch.__version__, numpy=np.__version__, seeds=count,
                    rows=count*8, formats=["NVFP4", "MXFP8"], experts=len(seen), exact=True,
                    architecture_sha256=sha(test), table_sha=sha(source.with_suffix(".npy")),
                    regions=footprint(fixture["pairs"]), fixture=sha(path.with_suffix(".npz"))))


def interpret(builds, output, source, data):
    from fusion_interpret import ti, cast, buf, quantize, combine, activate, load
    from fusion_compact import pack

    evidence = read(data)
    assert sha(data.with_suffix(".npz")) == evidence["fixture"]
    assert sha(source.with_suffix(".npy")) == evidence["table_sha"]
    table = np.load(source.with_suffix(".npy"))
    small = pack(table)
    for bad in (0x480, 0x7f80):
        altered = table.copy()
        altered.view(np.int32)[1, bad] ^= 1
        try:
            pack(altered)
        except ValueError:
            continue
        raise AssertionError("Lossy table accepted")
    kernels, provenance = {}, {}
    for arm in ("A", "activation", "B", "control", "A-compact", "activation-compact"):
        kernels[arm], provenance[arm] = load(builds, arm.removesuffix("-compact"), arm.endswith("-compact"))
    assert read(source)["helper_sha"] == provenance["A"]["sources"]["cdna2/fusion_ops.py"]
    dense, compact = buf(table), buf(small)
    with np.load(data.with_suffix(".npz")) as archive:
        pairs, gamma, boundary, seeds, slots = (archive[k] for k in ("pairs", "gamma", "boundary", "seed", "slot"))
    assert np.array_equal(seeds, np.arange(evidence["seeds"])) and np.array_equal(slots, seeds % 8)
    with patch.object(ti.InterpreterBuilder, "cast_impl", cast):
        out = buf(np.full_like(table, -1))
        kernels["A-compact"]["_check_lookup"][(256, 2)](compact, out, B=256)
        np.testing.assert_array_equal(out.a.view(np.int32), table.view(np.int32))
        for start in range(0, len(seeds), 64):
            idx = slice(start, start+64)
            s, sl, p, g, y = seeds[idx], slots[idx], pairs[idx], gamma[idx], boundary[idx]
            for suffix, tab in (("", dense), ("-compact", compact)):
                got = activate(kernels["activation"+suffix]["_mini_activate"], p, g, tab)
                check("activation"+suffix, s, sl, y, got)
            for nv, fmt in ((True, "NVFP4"), (False, "MXFP8")):
                expected, peak = ref.quantize(ref.unpack(y), nv)
                for arm, tab in (("control", None), ("A", dense), ("A-compact", compact)):
                    kernel = kernels[arm]["_mini_prepare" if tab else "_quantize_rows"]
                    got, mx = quantize(kernel, p if tab else y, g if tab else None, nv, tab)
                    check(fmt+" "+arm, s, sl, expected, got)
                    if nv:
                        check(arm+" maximum", s, sl, peak, mx)
            # Exercise every slot at once, including cancellation that a
            # serial order loses, plus halfway sums and randomly signed zeros.
            values = np.stack([np.random.default_rng(int(seed)).standard_normal((8, 2304), dtype=np.float32)
                               for seed in s])
            values[:, :, 0] = [2**40, 1, 0, 0, -(2**40), 1, 0, 0]
            values[:, :, 1] = [1, 1/256, -0., 0., 0., 0., 0., 0.]
            values[:, :, 2] = np.copysign(np.float32(0), values[:, :, 2])
            down, pad = ref.bf(values.reshape(-1, 2304)), s % 11 == 7
            result = combine(kernels["B"]["_mini_sum8"], down, pad)
            check("combine", s, None, ref.combine(down, pad), result)
            print("interpreter", start + len(s), flush=True)
    save(output, dict(device_execution=False, seeds=len(seeds), interpreted_rows_A=len(seeds),
                      interpreted_tokens_B=len(seeds), formats=evidence["formats"], exact=True,
                      dense_bytes=table.nbytes, compact_bytes=small.nbytes, exact_fp32_words=int(table.size),
                      rejected_corruptions=2, builds=provenance, oracle=sha(data), numpy=np.__version__))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("table", type=Path)
    cli.add_argument("oracle", type=Path)
    cli.add_argument("--seeds", type=int, default=2048)
    cli.add_argument("--interpret", nargs=2, type=Path, metavar=("BUILDS", "OUTPUT"))
    args = cli.parse_args()
    if not __debug__ or args.seeds < 1:
        cli.error("Require assertions and positive seed count")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if args.interpret:
            interpret(*args.interpret, args.table, args.oracle)
        else:
            oracle(args.oracle, args.table, args.seeds)
