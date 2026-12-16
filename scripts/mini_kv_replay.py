"""Differential CPU replay of the staged Mini prologue and paged reader."""
from importlib import import_module
import json
import struct

import numpy as np

from cdna2.models import checkpoint_check
from scripts.mini_kv_probe import params, geometry
from dspark_interpret import Buffer


def encode(x):
    """Independent NumPy encoder starting from the control's BF16 stores."""
    scale = np.maximum(np.abs(x).max(-1) / np.float32(127), np.float32(1e-6))
    y = x * np.reciprocal(scale)[..., None]
    codes = np.copysign(np.floor(np.abs(y) + np.float32(0.5)), y)
    return np.clip(codes, -127, 127).astype(np.int8), scale


def bf_words(x):
    out = Buffer(x)
    out.dtype = "bfloat16"
    return out


def address(a, start):
    flat = a.reshape(-1)[start:]
    assert np.shares_memory(flat, a)
    return bf_words(flat) if a.dtype == np.uint16 else Buffer(flat)


def weights(checkpoint, layer):
    """Read only the four dynamic-convolution projections and the two K/V matrices."""
    with (checkpoint / "model-00001-of-00001.safetensors").open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        index = json.loads(f.read(size))

        def get(key):
            meta = index[f"model.llm.layers.{layer}.attn.{key}"]
            assert meta["dtype"] == "BF16"
            lo, hi = meta["data_offsets"]
            f.seek(8 + size + lo)
            raw = np.frombuffer(f.read(hi-lo), dtype="<u2").reshape(meta["shape"])
            return (raw.astype(np.uint32) << 16).view(np.float32)

        return [(get(f"w{s}_dv.weight"), get(f"{s}_sconv.static_w"), get(f"{s}_sconv.weight_proj"))
                for s in ("k", "v")]


def inputs(rng, length, parity, tensors):
    def rand(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    if tensors is None:
        x, w, dyn = rand(2, length, 1024), rand(2, 4, 1024), rand(2, length, 32)
        x[0] *= 5
        x[:, 0, :384] = 0
        x[:, 0, 128:133] = np.array([127, -127, 0.5, -0.5, 1.5]) * (3 / 16)
        x[:, 0, 256:384] = 1e-12
        w[:, :, :384] = dyn[:, 0, :] = 0
    else:
        x, w, dyn = [], [], []
        for matrix, taps, proj in tensors:
            hidden = parity.restore(parity.bf(rand(length, 2304)))
            x.append(hidden @ matrix.T)
            w.append(taps)
            dyn.append(hidden @ proj.T)
    return [tuple(parity.bf(v) for v in pair) for pair in (x, w, dyn)]


def mixed_prefill(ns, original, p, packed, decoded, table, rng):
    """Read a sliced head group through the raw prefill ABI in both batch orders."""
    # Remap the final page of the long request as the short one's first page. Leave
    # one padded query and all columns outside the head slice untouched.
    rows = (17, 1)
    nt, start, heads = sum(rows)+1, 3, 2
    q = p.bf(rng.normal(size=(nt, 24, 128)) * 0.35).a
    bias = p.bf(rng.normal(size=(nt, 24, 1280)) * 0.1).a
    h = 3*heads

    def launch(kernel, cache, order, tile):
        page, width = cache.shape[2:]
        ids = np.arange(sum(rows)) if order[0] == 0 else np.r_[rows[0], 0:rows[0]]
        tables = np.array([table, [table[-1], 0, 0]], np.int32)[order]
        if page == 32:
            tables = np.stack((2*tables, 2*tables+1), axis=-1).reshape(2, -1)
        cu = p.buf([0, rows[order[0]], sum(rows)])
        lengths = p.buf([129 if req == 0 else 1 for req in order])
        parts = Buffer(np.zeros((3, nt, h, 128), np.float32))
        mass = Buffer(np.full((h, 3, nt), -np.inf, np.float32))
        strides = (8*page*width, width, page*width)
        offset = start*page*width
        kernel["_rel_attention_kernel"][(((max(rows)+tile-1)//tile)*2, heads, 2)](
            address(q[ids], start*3*128), address(cache, offset), address(cache, offset+128),
            address(bias[ids], start*3*1280), parts, mass, Buffer(tables), lengths, cu,
            1.4426950408889634/128**0.5, 2, nt, 3072, 128, *strides, *strides,
            24*1280, 1280, h*128, 128, 3*nt, tables.shape[1], **params(page, tile))
        out = np.full((nt, 24, 128), np.nan, np.float32)
        lse = np.full((24, nt), np.nan, np.float32)
        kernel["_split_combine_kernel"][(nt, h)](
            parts, mass, address(lse, start*3*nt), Buffer(lse), address(out, start*3*128),
            cu, 2, 3, nt, 3*nt, nt, 3072, H=h, D=128, GATED=False, RAW=True, BLOCK_S=64)
        live = np.zeros((nt, 24), bool)
        live[:-1, start*3:start*3+h] = True
        for arr in (out, lse.T):
            assert np.isfinite(arr[live]).all() and np.isnan(arr[~live]).all()
        restored = np.argsort(ids)
        return out[restored].tobytes(), lse.T[restored].tobytes()

    reference = launch(original, decoded, [0, 1], 16)
    for order in ([0, 1], [1, 0]):
        for tile in (4, 16):
            assert launch(ns, packed, order, tile) == reference
    return dict(rows=list(rows), orders=2, tiles=[4, 16], padding=1)


def run_case(ns, original, p, length, cut, seed, tensors=None, *, skip=False):
    """Cold BF16 vs split INT8, including cache reads across the cut and invalid slots."""
    rng = np.random.default_rng(seed)
    x, w, dyn = inputs(rng, length, p, tensors)
    pages = (length + 63) // 64
    table = np.arange(pages, 0, -1, dtype=np.int32)
    pos = np.arange(length, dtype=np.int64)
    slots = table[pos // 64] * 64 + pos % 64
    if skip:
        slots[1::3] = -1
    cpages = (length + 7) // 8
    ct = rng.permutation(cpages).astype(np.int32) + 1
    cs = ct[pos // 8] * 8 + pos % 8
    live = slots >= 0
    # Guard pages 0 and last, plus padding for all unoccupied heads and slots.
    # Keep the same physical token numbers. Two BF16 pages back each
    # INT8 page, so the locked control runs with its own 32-token layout.
    bf = np.full((2*(pages+2), 8, 32, 256), 0x4242, np.uint16)
    packed = np.full((pages+2, 8, 64, 264), -128, np.int8)
    conv = np.full((cpages+2, 8, 8, 1024), 0x4242, np.uint16)
    replay_conv = conv.copy()

    def write(cache, state, lo, hi, *, token_major=False):
        width = cache.shape[-1]
        page = 32 if width == 256 else 64
        kernel = original if width == 256 else ns
        strides = (8*width, width) if token_major else (width, page*width)
        sl = slice(lo, hi)
        n = hi - lo
        empty = p.buf(np.zeros(n, np.int32))
        # z=0,1 are the actual K/V programs of the combined prologue.
        # The Q and relative-logit programs are unchanged and never launched here.
        kernel["_attn_prologue_kernel"][((n+3)//4, 8, 2)](
            *(bf_words(t.a[sl]) for t in x), *w, *(bf_words(t.a[sl]) for t in dyn),
            bf_words(state), address(cache, 0), address(cache, 128),
            Buffer(slots[sl]), Buffer(pos[sl]), empty, Buffer(cs[sl]), Buffer(ct), empty,
            n, 1024, 1024, 1024, 1, 32, 32, 8*8*1024, 8*1024, 1024,
            8*page*width, *strides, page, cpages, cpages, 8,
            1/3, 22.627416997969522, 1e-6, 1e-6,
            *([x[0]] * 8), p.buf([0, n]), p.buf([hi]), 3072, 384, 8.0,
            W=4, D=128, DYNAMIC=True, BT=4, HQ=24, D_REL=16, E=1024, SHIFT_W=1536,
            HAS_TAU=True, BLOCK_HQ=32, BLOCK_E=256, QR_TOKENS=1)

    write(bf, conv, 0, length)
    write(packed, replay_conv, 0, cut)
    if cut < length:
        prefix = packed.copy()
        write(packed, replay_conv, cut, length)
        prefix_slots = slots[:cut][live[:cut]]
        idx = (prefix_slots//64, slice(None), prefix_slots%64)
        np.testing.assert_array_equal(packed[idx], prefix[idx])
    np.testing.assert_array_equal(replay_conv, conv)
    assert (conv[..., 256:] == 0x4242).all() and (conv[[0, -1]] == 0x4242).all()
    expected = np.full_like(packed, -128)
    decoded = bf.copy()
    bf_idx = (slots[live]//32, slice(None), slots[live]%32)
    idx = (slots[live]//64, slice(None), slots[live]%64)
    for side in (0, 1):
        cols = slice(128*side, 128*(side+1))
        ref = p.restore(bf_words(bf[bf_idx + (cols,)]))
        code, scale = encode(ref)
        assert np.isfinite(scale).all() and (scale > 0).all()
        expected[idx + (cols,)] = code
        start = 256 + 4*side
        expected[idx + (slice(start, start+4),)] = scale[..., None].view(np.int8)
        decoded[bf_idx + (cols,)] = p.bf(code * scale[..., None]).a
        if side == 0 and tensors is None:
            assert code[0, 1, :5].tolist() == [127, -127, 1, -1, 2]
            assert not code[0, (0, 2)].any()
    np.testing.assert_array_equal(packed, expected)
    result = dict(length=length, cut=cut, rows=int(live.sum()), real_weights=tensors is not None,
                  scale_words=int(live.sum()) * 16, masked=skip)
    if skip:
        return result

    n = min(3, length)
    q = p.bf(rng.normal(size=(n, 24, 128)) * 0.35)
    bias = p.bf(rng.normal(size=(n, 24, 1280)) * 0.1)
    gate, sink = p.bf(rng.normal(size=q.a.shape)), p.bf(rng.normal(size=(n, 24)))

    def read(cache, start=0, heads=8, *, token_major=False, tile=16):
        width = cache.shape[-1]
        page = 32 if width == 256 else 64
        kernel = original if width == 256 else ns
        blocks = np.stack((2*table, 2*table+1), axis=1).reshape(-1) if page == 32 else table
        h, base = heads*3, start*width*(1 if token_major else page)
        query_slice = slice(3*start, 3*start+h)
        parts = Buffer(np.zeros((pages, n, h, 128), np.float32))
        mass = Buffer(np.full((h, pages, n), -np.inf, np.float32))
        cu = p.buf([0, n])
        strides = (8*page*width, 8*width, width) if token_major else (8*page*width, width, page*width)
        kernel["_rel_attention_kernel"][(3, heads, 1)](
            address(q.a, start*3*128), address(cache, base), address(cache, base+128),
            address(bias.a, start*3*1280), parts, mass, Buffer(blocks), p.buf([length]), cu,
            1.4426950408889634/128**0.5, 3, n, 3072, 128, *strides, *strides,
            24*1280, 1280, h*128, 128, pages*n, len(blocks), **params(page, tile))
        out = p.bf(np.zeros((n, h, 128)))
        kernel["_split_combine_kernel"][(n, h)](
            parts, mass, bf_words(np.ascontiguousarray(gate.a[:, query_slice])),
            bf_words(np.ascontiguousarray(sink.a[:, query_slice])), out, cu,
            1, pages, n, pages*n, h*128, h, H=h, D=128, GATED=True, BLOCK_S=64)
        assert np.isfinite(p.restore(out)).all()
        return parts.a, mass.a, out.a

    reader = read(packed)
    for a, b in zip(reader, read(decoded), strict=True):
        assert a.tobytes() == b.tobytes()
    if length == 65:
        # A nonzero KV head offset occurs during the bounded prefill path.
        assert read(packed, 3, 2)[-1].tobytes() == reader[-1][:, 9:15].tobytes()
        bad = packed.copy()
        bad[..., 256:] = bad[..., [260, 261, 262, 263, 256, 257, 258, 259]]
        assert read(bad)[-1].tobytes() != reader[-1].tobytes()
        alternate = np.full((pages+2, 64, 8, 264), -128, np.int8)
        state = np.full_like(conv, 0x4242)
        write(alternate, state, 0, length, token_major=True)
        np.testing.assert_array_equal(state, conv)
        np.testing.assert_array_equal(alternate.transpose(0, 2, 1, 3), expected)
        for a, b in zip(read(alternate, token_major=True, tile=4), reader, strict=True):
            assert a.tobytes() == b.tobytes()
        result.update(token_major=True, swapped_scales_rejected=True)
    if length == 129:
        result["raw_prefill"] = mixed_prefill(ns, original, p, packed, decoded, table, rng)
    baseline = read(bf)[-1]
    delta = p.restore(bf_words(reader[-1])) - p.restore(bf_words(baseline))
    result.update(words=delta.size, changed=int(np.count_nonzero(delta)),
                  max_abs=float(np.max(np.abs(delta))), rms=float(np.sqrt(np.mean(delta**2))))
    return result


def replay(ns, original, checkpoint):
    p = import_module("parity-interpret")
    if checkpoint and checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError("Invalid Mini checkpoint")
    rows = []
    with p.shim:
        assert p.tiny_dot() == 16 and p.round_check() == p.rounding_expected
        for length, cut, skip in ((5, 2, True), (9, 7, False), (65, 63, False), (129, 64, False)):
            rows.append(run_case(ns, original, p, length, cut, length + 41, skip=skip))
            print(rows[-1], flush=True)
        if checkpoint:
            for i, (layer, loop) in enumerate(geometry(1)["visits"]):
                row = run_case(ns, original, p, 13, 8, 571+i, weights(checkpoint, layer))
                rows.append(dict(row, layer=layer, loop=loop))
                print(rows[-1], flush=True)
    assert p.tiny_dot() == p.native
    return rows
