"""CPU interpreter checks for actual Mistral 5 kernel launches and stored BF16 words."""
from unittest.mock import patch

import numpy as np

from cdna2 import mistral5 as m5, mistral5_launch as launch, packed
from cdna2 import mistral5_vocab_ops as head
from cdna2.reference import e4m3fn
from expert_candidates import eligible
from fusion_interpret import buf, cast, ti
from fusion_reference import bf, nearest, quantize, unpack
from packed_check import oracle
from prefill_interpret import dot

GRID = np.array([e4m3fn(i) for i in range(127)], np.float32)


def words(shape, value=0):
    return buf(np.full(shape, value, np.uint16), True)


def activation(x):
    clamp = unpack(bf(16*np.tanh(unpack(x)/16)))
    return bf(np.maximum(clamp, np.float32(0))**2)


def sweep():
    # Inspect the operands before dot. Cover every legal signed byte/scale
    # pair on the fast arm and every byte/scale pair through the safe arm.
    codes = np.arange(256, dtype=np.uint8)
    results = {}
    for mode in ("lookup", "trunc_signed"):
        raw = np.tile(codes, (256, 1))
        scale = np.repeat(codes[:, None], 8, 1)
        if mode == "trunc_signed":
            raw[(raw & 127) == 127] = 0
            scale = scale.clip(10, 246)
        assert eligible("mxfp8", raw, scale) == (mode == "trunc_signed")
        blocks = []

        def capture(self, a, b, d, input_precision, max_num_imprecise_acc):
            blocks.append(b.data.T.copy().view(np.uint16))
            return d

        with patch.object(ti.InterpreterBuilder, "create_dot", capture):
            launch.project(words((5, 256)), buf(raw), buf(scale), buf(np.zeros(1, np.int32)),
                           words((5, 256)), mode)
        actual = np.stack(blocks).reshape(8, 4, 32, 64).transpose(0, 2, 1, 3).reshape(256, 256)
        q = np.array([e4m3fn(i) for i in range(256)])[raw]
        factor = np.exp2(scale.astype(np.float64)-127)
        factor[scale == 255] = np.nan
        expected = bf(q * factor.repeat(32, 1))
        np.testing.assert_array_equal(np.isnan(unpack(actual)), np.isnan(unpack(expected)))
        valid = ~np.isnan(unpack(expected))
        np.testing.assert_array_equal(actual[valid], expected[valid])
        results[mode] = 254*237 if mode == "trunc_signed" else 65536
    return results


def check_rows(table, rng):
    total = 0
    words_in = np.arange(65536, dtype=np.uint16)
    shared = buf(bf(np.maximum(16*np.tanh(unpack(words_in)/16), np.float32(0))**2), True)
    # Every BF16 address, including both signs of zero, infinities and NaNs.
    lookup = words((64, 1024))
    launch.prepare(buf(words_in.reshape(64, 1024), True), shared, lookup, activate=True, mx=False)
    np.testing.assert_array_equal(lookup.a.ravel(), shared.a)
    for k in (768, 1536, 4096, 7168, 96):
        x = bf(rng.standard_normal((4, k), dtype=np.float32)*4)
        x[0] = 0
        x[1, :32] = bf(np.linspace(-448., 448., 32))
        x[1, 32:64] = bf([448, 450, 224, 0, .5, -1, 1, -0.]*4)
        for act in (False, True):
            out = words(x.shape, 65535)
            launch.prepare(buf(x, True), table, out, activate=act)
            expected = quantize(unpack(activation(x) if act else x), False)[0]
            np.testing.assert_array_equal(out.a, expected)
            total += x.size
    return total


def dense(root, name, lock, rng):
    cases = []
    for key in (["layers.5.attention.wq", "layers.0.attention.w_decay"] if name == "nano"
                else ["layers.5.attention.wq", "layers.0.attention.w_beta"]):
        full, k = lock["ranges"][key+".weight"]["shape"]
        n = min(32, full)
        w = np.fromfile(root/"sample"/(key+".weight.bin"), np.uint16, n*k).reshape(n, k)
        s = np.zeros(1, np.uint8)
        scale_name = key+".qscale_weight"
        if scale_name in lock["ranges"]:
            scales = np.fromfile(root/"sample"/(scale_name+".bin"), np.float32, n*k//32).reshape(n, -1)
            s = (scales.view(np.uint32) >> 23).astype(np.uint8)
            factors = scales.repeat(32, 1)
            q = nearest(unpack(w)/factors, GRID)
            raw = np.searchsorted(GRID, np.abs(q)).astype(np.uint8) | (np.signbit(q).astype(np.uint8) << 7)
            assert eligible("mxfp8", raw, s)
            matrix, bank, modes = q*factors, buf(raw), ("trunc_signed", "lookup")
        else:
            matrix, bank, modes = unpack(w), buf(w, True), ("bf16",)
        for rows in (1, 17, 33):
            source = bf(rng.standard_normal((rows, k), dtype=np.float32))
            a = source
            if len(modes) > 1:
                a = quantize(unpack(a), False)[0]
            expected = np.add.accumulate(unpack(a)[:, None]*matrix[None], axis=-1)[:, :, -1]
            for mode in modes:
                out = words((rows, n), 65535)
                launch.linear(buf(source, True), bank, buf(s), out, mode, scratch=words(a.shape))
                if rows == 1:
                    # GEMV has a different FP32 tree from the ordered MFMA oracle.
                    np.testing.assert_allclose(unpack(out.a), expected, rtol=.004, atol=2e-5)
                else:
                    np.testing.assert_array_equal(out.a, bf(expected))
                cases.append(dict(key=key, mode=mode, rows=rows, words=out.a.size))
    return cases


def grouped(ids, experts, bm):
    slots, owners, end = m5.route_tiles(ids.ravel().tolist(), experts, bm)
    # Any read past the live count would consume a valid-looking stale slot.
    return tuple(buf(np.array(a, np.int32)) for a in (slots+[ids.size-1]*bm, owners+[0], end))


def real_experts(root, model, lock, rng):
    results = []
    for i, full in enumerate(m5.projections(model), 1):
        p = packed.Projection("mxfp4", 1, 32, full.k, full.repeat)
        base = f"layers.5.experts.{lock['experts'][0]}.w{i}."
        w, s = [np.fromfile(root/"sample"/(base+key+".bin"), np.uint8, np.prod(shape)).reshape(shape)
                for key, shape in (("weight", p.weight_shape), ("weight_scale", p.scale_shape))]
        for rows in (1, 17, 256):
            ids = np.full((rows, 10), -1, np.int32)
            ids[:33, 3] = 0
            ids[0, 5] = 511  # remote
            a = np.zeros((ids.size//p.repeat, p.k), np.uint16)
            live = np.flatnonzero(ids == 0)
            src = live//p.repeat
            a[src] = quantize(rng.standard_normal((len(src), p.k), dtype=np.float32), False)[0]
            out = words((ids.size, p.n), 0 if rows == 1 else 65535)
            routing = None if rows == 1 else grouped(ids, 1, 16 if rows == 17 else 32)
            launch.project(buf(a, True), buf(w), buf(s), buf(ids), out, "packed", repeat=p.repeat, routing=routing)
            active = ids.ravel().copy()
            active[active == 511] = -1
            expected = oracle(p, active, unpack(a), None, (w, s, None, None))
            if rows == 1:
                np.testing.assert_allclose(unpack(out.a), unpack(expected), atol=2e-5, rtol=.008)
            else:
                np.testing.assert_array_equal(out.a[live], expected[live])
                assert (out.a[active < 0] == 65535).all()
            results.append(dict(part=i, k=p.k, tokens=rows, words=len(live)*p.n))
    return results


def expert_chain(table, rng):
    # Small exact dyadic matrices permit a full W1-activation-W2-gain
    # comparison with direct gather, padding and multiple verification rows.
    w = rng.integers(0, 256, size=(10, 64, 32), dtype=np.uint8)
    s = rng.integers(120, 124, size=(10, 64, 2), dtype=np.uint8)
    bank = (w, s, None, None)
    checked = 0
    for rows in (1, 2, 4, 17):
        ids = np.stack([rng.permutation(10) for _ in range(rows)]).astype(np.int32)
        if rows > 1:
            ids[-1] = -1
        gains = rng.random((rows, 10), dtype=np.float32)
        gains[ids < 0] = 0
        x = bf(rng.standard_normal((rows, 64), dtype=np.float32))
        out = words(x.shape, 65535)
        scratch = [words(x.shape), words((ids.size, 64)), words((ids.size, 64)), words((ids.size, 64), 65535)]
        routing = grouped(ids, 10, 16) if rows == 17 else None
        launch.expert_block(buf(x, True), buf(ids), buf(gains), (buf(w), buf(s)), (buf(w), buf(s)), table,
                            scratch, out, routing=routing)
        a = quantize(unpack(x), False)[0]
        up = oracle(packed.Projection("mxfp4", 10, 64, 64, 10), ids.ravel(), unpack(a), None, bank)
        hidden = quantize(unpack(activation(up)), False)[0]
        down = oracle(packed.Projection("mxfp4", 10, 64, 64, 1), ids.ravel(), unpack(hidden), None, bank)
        expected = np.add.accumulate(unpack(down).reshape(rows, 10, 64)*gains[:, :, None], axis=1)[:, -1]
        np.testing.assert_array_equal(scratch[1].a, up)
        np.testing.assert_array_equal(scratch[2].a, hidden)
        np.testing.assert_array_equal(scratch[3].a[ids.ravel() >= 0], down[ids.ravel() >= 0])
        np.testing.assert_array_equal(out.a, bf(expected))
        checked += out.a.size
    return checked


def recurrence(rng):
    # Independent FP64 oracle, including a zero key and nonempty initial state.
    heads = 2
    q = bf(rng.normal(size=(4, heads, 128)))
    k = bf(rng.normal(size=(4, heads, 3, 128)))
    v = bf(rng.normal(size=(4, heads, 3, 64)))
    k[1, 0, 0] = 0
    q[2, 1] = 0
    beta = rng.random((4, heads, 3), dtype=np.float32)
    decay = -rng.random((4, heads), dtype=np.float32)
    initial = rng.standard_normal((heads, 64, 128), dtype=np.float32)
    state = initial.astype(np.float64)
    states, expected = [], []

    def unit(x):
        a = unpack(x).astype(np.float64)
        return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)

    for i in range(4):
        state = state*np.exp(decay[i].astype(np.float64))[:, None, None]
        for j in range(3):
            key = unit(k[i, :, j])
            error = unpack(v[i, :, j]) - np.einsum("hvd,hd->hv", state, key)
            state += np.einsum("h,hv,hd->hvd", beta[i, :, j], error, key)
        expected.append(np.einsum("hvd,hd->hv", state, unit(q[i]))/np.sqrt(128))
        states.append(state)
    result = []
    for width in (1, 2, 4):
        history = buf(np.full((width, heads, 64, 128), np.nan, np.float32))
        out = words((width, heads, 64), 65535)
        launch.recurrent(*(buf(a[:width], True) for a in (q, k, v)), buf(beta[:width]), buf(decay[:width]),
                         buf(initial), history, out)
        np.testing.assert_allclose(history.a, states[:width], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(unpack(out.a), expected[:width], rtol=.004, atol=1e-6)
        result.append(dict(width=width, max_abs=float(np.max(np.abs(history.a-states[:width])))))
    return result


def vocab_tile(root, lock, rng):
    """Full K, real BF16 output rows, forced equal winners and TP offsets."""
    k = lock["ranges"]["output.weight"]["shape"][1]
    w = np.fromfile(root/"draft"/"output.weight.bin", np.uint16, 64*k).reshape(64, k)
    x = bf(rng.standard_normal((2, k), dtype=np.float32))
    x[0] = 0
    w[32:] = w[:32]
    expected = unpack(x).astype(np.float64) @ unpack(w).astype(np.float64).T
    checked = 0
    for bn in (8, 16, 32):
        for bk in (64, 128):
            def scratch(n):
                return buf(np.zeros((2, n), np.float32)), buf(np.zeros((2, n), np.int32))
            s, ids = head.launch(buf(x, True), buf(w, True), 131072, [scratch(64//bn), scratch(1)], bn=bn, bk=bk)
            np.testing.assert_array_equal(ids.a[:, 0], expected.argmax(1)+131072)
            np.testing.assert_allclose(s.a[:, 0], expected.max(1), rtol=1e-5, atol=1e-5)
            checked += len(x)
    # A complete 262144-way reduction over synthetic tile winners.
    scores = rng.standard_normal((4, 16384), dtype=np.float32)
    ids = np.arange(16384, dtype=np.int32)[None, :]*16 + rng.integers(16, size=scores.shape, dtype=np.int32)
    scores[:, [0, -1]] = 100.
    current = buf(scores), buf(ids)
    for n in (16384, 64):
        width = (n+255)//256
        dest = buf(np.empty((4, width), np.float32)), buf(np.empty((4, width), np.int32))
        head.merge[(4, width)](*current, *dest, N=n, B=256)
        current = dest
    np.testing.assert_array_equal(current[1].a[:, 0], ids[:, 0])
    return dict(checked=checked, full_reductions=4)


def interpret(root):
    rng = np.random.default_rng(512)
    with (patch.object(ti.InterpreterBuilder, "cast_impl", cast),
          patch.object(ti.InterpreterBuilder, "create_dot", dot), np.errstate(all="ignore")):
        table = buf(activation(np.arange(65536, dtype=np.uint16)), True)
        report = dict(sweep=sweep(), activation_words=check_rows(table, rng),
                      expert_chain_words=expert_chain(table, rng), recurrence=recurrence(rng))
        for name in ("nano", "flash"):
            model, lock = m5.fixture(name)
            m5.stage(root/name, lock, True)
            report[name] = dict(dense=dense(root/name, name, lock, rng),
                                experts=real_experts(root/name, model, lock, rng))
            _, dlock = m5.fixture(name, draft=True)
            m5.stage(root/name, dlock, True)
            report[name]["vocabulary"] = vocab_tile(root/name, dlock, np.random.default_rng(17))
        return report
