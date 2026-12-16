"""CPU checks of the unmodified Triton functions. No GPU or PyTorch required."""

import numpy as np


class Buffer:
    """Triton 3.9 interpreter storage protocol over contiguous CPU memory."""

    def __init__(self, a):
        assert a.flags.c_contiguous
        self.a = a
        self.dtype = a.dtype.name

    def data_ptr(self):
        return self.a.ctypes.data

    def cpu(self):
        return self

    def untyped_storage(self):
        return self

    def storage_offset(self):
        return 0

    def size(self):
        return self.a.shape

    def stride(self):
        return (1,)

    def new_empty(self, n, device):
        assert device == "cpu"
        return self

    def set_(self, storage, *args):
        assert storage.data_ptr() == self.data_ptr()

    def copy_(self, other):
        assert other.data_ptr() == self.data_ptr()


def mixed_pages(kernel, *, sample_from_anchor, steps, starts, page, table, anchors, prefill, mask, max_len):
    """Check two reordered requests and a padded slot, reusing buffers across all rejection lengths."""
    from dspark_triton import prepare_constants

    def i32(*values):
        return np.array(values, dtype=np.int32)

    types = ["int32", "int64", "bool", "int32", "int32"] + ["int64"]*6 + ["float32", "int64"]
    buffers = [np.full(32, 99, dtype=dtype) for dtype in types]
    rows = steps + 1  # The previous target batch includes its anchor.
    span = len(table) // 2
    positions = np.concatenate([np.arange(start, start+rows, dtype=np.int64) for start in starts])
    constants = prepare_constants(sample_from_anchor=sample_from_anchor)
    eq = np.testing.assert_array_equal
    for rejected in range(rows):
        counts = (rows-rejected, 1+rejected)
        inputs = [
            positions, i32(0, rows, 2*rows), i32(1, 0), i32(*anchors), i32(*prefill),
            i32(*counts), i32(rejected, steps-rejected), np.zeros(2, "float32"), np.zeros(2, "int64"), table,
        ]
        kernel[(34, 1)](*map(Buffer, buffers + inputs), span, mask, page, page, 8, steps, 3, 24,
                        max_len, 0, 2, **constants)
        eq(buffers[0][:24], [anchors[1]] + [mask]*7 + [anchors[0]] + [mask]*7 + [0]*8)
        eq(buffers[2][:24], [False]*16 + [True]*8)
        eq(buffers[3][:4], [0, 8, 16, 16])
        eq(buffers[4][2], 0)
        eq(buffers[5][16:24], [-1]*8)
        ends = []
        for req, count in enumerate(counts):
            start = starts[req]
            end = start + count
            ends.append(end)
            query = slice(8*req, 8*req+8)
            context = slice(rows*req, rows*req+rows)

            def slot(pos):
                return int(table[req*span + pos//page]) * page + pos % page

            eq(buffers[1][query], np.arange(end, end+8))
            eq(buffers[4][req], end+8)
            eq(buffers[5][query], [slot(p) for p in range(end, end+8)])
            eq(buffers[6][context], list(range(start, end)) + [0]*(rows-count))
            eq(buffers[7][context], [slot(p) for p in range(start, end)] + [-1]*(rows-count))
        yield buffers, ends


def interpret(env):
    def launch(name, grid, *args, **constants):
        env[name][grid](*(Buffer(a) if isinstance(a, np.ndarray) else a for a in args), **constants)

    def i32(*items):
        return np.array(items, dtype=np.int32)

    rng = np.random.default_rng(71)
    taps = rng.normal(size=(2, 4, 2304)).astype("float32")
    alpha = np.array([0.125, 0.125, 0.25, 0.5], dtype="float32")
    weight = rng.normal(size=2304).astype("float32")
    out = np.empty((2, 2304), dtype="float32")
    launch(
        "_mix_rmsnorm_kernel",
        (2,),
        taps,
        alpha,
        weight,
        out,
        ROW_STRIDE=9216,
        TAP_STRIDE=2304,
        HIDDEN_STRIDE=1,
        TAPS=4,
        HIDDEN=2304,
        EPS=1.0e-6,
        BLOCK=4096,
    )
    mixed = (taps * alpha[None, :, None]).sum(1)
    expected = mixed * weight / np.sqrt((mixed**2).mean(1, keepdims=True) + 1.0e-6)
    np.testing.assert_allclose(out, expected, rtol=2e-6, atol=1e-6)
    result = dict(mix_fp32_max_abs=float(abs(out - expected).max()))

    from dspark_triton import PREPARE

    for buffers, ends in mixed_pages(
        env[PREPARE], sample_from_anchor=False, steps=7, starts=(12, 0), page=16,
        table=i32(2, 4, 5, 6), anchors=(42, 49), prefill=(22, 23), mask=0, max_len=32,
    ):
        # Inkling skips the anchor. Each mask predicts its own position.
        np.testing.assert_array_equal(buffers[8][:21], [*range(1, 8), *range(9, 16)] + [0] * 7)
        np.testing.assert_array_equal(buffers[10][:21], [1] * 7 + [0] * 7 + [-1] * 7)
        for req, end in enumerate(ends):
            np.testing.assert_array_equal(buffers[9][req*7:req*7+7], np.arange(end+1, end+8))
    result.update(mixed_acceptance_pairs=8, padding=True, rejected_slot_disposal=True)

    key = np.arange(3072, dtype="float32").reshape(3, 1024)
    value = -key
    kc, vc = (np.zeros((32, 1024), dtype="float32") for _ in range(2))
    launch(
        "reshape_and_cache_kernel_flash",
        (3, 1),
        key,
        value,
        kc,
        vc,
        np.array([15, -1, 16], "int64"),
        weight,
        weight,
        1024,
        1024,
        16384,
        128,
        0,
        0,
        1024,
        num_heads=8,
        head_size=128,
        block_size=16,
        x=1,
        USE_HEAD_MAJOR_LAYOUT=False,
        INTERLEAVED_V_PACK_FACTOR=0,
        FP8_KV_CACHE=False,
        TILE_SIZE=1024,
    )
    np.testing.assert_array_equal(kc[15:17], key[[0, 2]])
    np.testing.assert_array_equal(vc, -kc)
    assert not kc[:15].any() and not kc[17:].any()
    result.update(cache_write_fp32=True)
    print(result)
    return result
