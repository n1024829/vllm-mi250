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

    # Deliberately interleave two requests with different acceptance lengths,
    # reorder the sampling slots, cross a page, then reuse the output buffers.
    types = [
        "int32",
        "int64",
        "bool",
        "int32",
        "int32",
        "int64",
        "int64",
        "int64",
        "int64",
        "int64",
        "int64",
        "float32",
        "int64",
    ]
    buffers = [np.full(32, 99, dtype=dtype) for dtype in types]
    positions = np.r_[np.arange(12, 20), np.arange(8)].astype("int64")
    table = i32(2, 4, 5, 6)
    for a in range(8):
        launch(
            "_prepare_dflash_inputs_kernel",
            (34, 1),
            *buffers,
            positions,
            i32(0, 8, 16),
            i32(1, 0),
            i32(42, 49),
            i32(22, 23),
            i32(a + 1, 8 - a),
            i32(7 - a, a),
            np.zeros(2, "float32"),
            np.zeros(2, "int64"),
            table,
            2,
            0,
            16,
            16,
            8,
            7,
            3,
            24,
            32,
            0,
            2,
            SAMPLE_FROM_ANCHOR=False,
            PAD_SLOT_ID=-1,
            CP_SIZE=1,
            CP_INTERLEAVE=1,
            BLOCK_SIZE=128,
            NUM_PAD_PROGRAMS=32,
        )
        np.testing.assert_array_equal(buffers[0][:24], [49] + [0] * 7 + [42] + [0] * 15)
        np.testing.assert_array_equal(buffers[3][:4], [0, 8, 16, 16])
        np.testing.assert_array_equal(buffers[4][:3], [21 + a, 16 - a, 0])
        np.testing.assert_array_equal(buffers[8][:21], [*range(1, 8), *range(9, 16)] + [0] * 7)
        np.testing.assert_array_equal(buffers[10][:21], [1] * 7 + [0] * 7 + [-1] * 7)
        for req, n in enumerate((a + 1, 8 - a)):
            sl = slice(8 * req, 8 * req + 8)
            first = int(positions[8 * req])

            def slot(j):
                return int(table[req * 2 + j // 16]) * 16 + j % 16

            np.testing.assert_array_equal(
                buffers[7][sl], [slot(j) for j in range(first, first + n)] + [-1] * (8 - n)
            )
            np.testing.assert_array_equal(buffers[5][sl], [slot(j) for j in range(first + n, first + n + 8)])
            np.testing.assert_array_equal(
                buffers[9][req * 7 : req * 7 + 7], np.arange(first + n + 1, first + n + 8)
            )
        np.testing.assert_array_equal(buffers[5][16:24], [-1] * 8)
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
