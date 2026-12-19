"""Check the staged Mini dispatch without importing Triton or vLLM."""
import ast
from itertools import product
from types import SimpleNamespace

import pytest

from scripts import mini_attn_stage as stage, mini_reader


def test_capacity_is_an_upper_bound():
    for lengths in product((0, 1, 15, 16, 17, 127), repeat=4):
        for padding in (0, 1, 15, 64):
            cap = stage._flat_capacity(sum(lengths)+padding, 4, max(lengths), 16, 3, 128)
            if cap:
                live = sum((m+15)//16 for m in lengths)
                assert live <= cap < 4*((max(lengths)+15)//16)
    assert stage._flat_capacity(512, 16, 497, 16, 3, 128) == 47
    assert not stage._flat_capacity(512, 1, 512, 16, 3, 128)
    assert not stage._flat_capacity(512, 257, 128, 16, 3, 128)
    assert not stage._flat_capacity(512, 16, 497, 16, 4, 128)


def test_projection_selection():
    for n, tile in ((1, 0), (341, 0), (342, 128), (512, 128), (1365, 128), (1366, 256), (4096, 256)):
        assert stage._projection_tile(n, 24, 8, 128, 16, 1024) == tile
        if tile:
            assert 1280 % tile == 0
    for shape in ((48, 8, 128, 16, 1024), (24, 4, 128, 16, 1024), (24, 8, 128, 16, 512)):
        assert stage._projection_tile(512, *shape) == 0


def test_arms_and_source_lock(parity):
    flat = stage.changes(parity, "flat")
    proj = stage.changes(parity, "projection")
    assert set(flat) == {"cdna2_inkling/ops/attention.py"}
    assert set(proj) == {"cdna2_inkling/ops/sconv.py"}
    assert stage.changes(parity, "combined") == {**flat, **proj}
    tuned = stage.changes(parity, "mfma16")
    assert set(tuned) == set(flat)
    code = tuned["cdna2_inkling/ops/attention.py"].decode()
    original = flat["cdna2_inkling/ops/attention.py"].decode()
    for name in ("_rel_attention_kernel", "_query_tile_prefix", "_split_combine_kernel"):
        assert stage.section(code, name) == stage.section(original, name)
    for name in ("_mfma16_rel_attention_kernel", "_flat_rel_attention_kernel"):
        fn = ast.parse(stage.section(code, name)).body[0]
        base = ast.parse(stage.section(original, name.replace("_mfma16", ""))).body[0]
        strides = {a.arg for a in fn.args.args if a.annotation and a.arg.startswith("stride_")}
        assert strides == {"stride_qt", "stride_qh", "stride_bt", "stride_bh"}
        assert [ast.dump(n) for n in fn.body] == [ast.dump(n) for n in base.body]
    with pytest.raises(ValueError, match="drift"):
        stage.changes(dict(parity, **{stage.ATTN: parity[stage.ATTN]+"\n"}), "flat")


@pytest.mark.parametrize("field", ["sgpr_spill_count", "vgpr_spill_count", "private_segment_fixed_size", "scratch"])
def test_reader_rejects_spills(field):
    stats = dict(sgpr_spill_count=0, vgpr_spill_count=0, private_segment_fixed_size=0, scratch=0, mfma=64,
                 dots=2, instructions=["v_mfma_f32_16x16x16bf16_1k"])
    mini_reader.check_reader(stats)
    with pytest.raises(ValueError, match="code generation"):
        mini_reader.check_reader(dict(stats, instructions=["v_mfma_f32_32x32x8bf16_1k"]))
    with pytest.raises(ValueError, match="code generation"):
        mini_reader.check_reader({**stats, field: 1})


@pytest.mark.parametrize("tile,matrix,count", [(4, 16, 16), (8, 16, 32), (8, 32, 24), (16, 32, 32)])
def test_kq_rejects_wrong_instruction_counts_and_spills(tile, matrix, count):
    stats = dict(sgpr_spill_count=0, vgpr_spill_count=0, private_segment_fixed_size=0, scratch=0,
                 dots=2, mfma=count, instructions=[f"v_mfma_f32_{matrix}x{matrix}x{256//matrix}bf16_1k"])
    mini_reader.check_reader(stats, tile, matrix)
    for field in ("sgpr_spill_count", "vgpr_spill_count", "scratch", "private_segment_fixed_size", "mfma"):
        with pytest.raises(ValueError, match="code generation"):
            mini_reader.check_reader({**stats, field: stats[field]+1}, tile, matrix)


@pytest.mark.parametrize("arm", ["flat", "mfma16", "kq"])
def test_live_launcher_selects_grid_and_matrix_shape(parity, arm):
    calls = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            return lambda *args, **kw: calls.append((self.name, grid, args, kw))

    class Tensor:
        def __init__(self, shape):
            self.shape = shape

        def stride(self, axis):
            return 1

        def new_empty(self, shape, *args, **kw):
            return Tensor(shape)

        new_full = new_zeros = new_empty

    op = ast.parse(stage.flat_reader(parity[stage.ATTN], arm))
    op.body = [f for f in op.body if isinstance(f, ast.FunctionDef)
               and f.name in ("_launch", "_flat_capacity", "_target_tiles", "_partial_bytes")]
    ns = dict(torch=SimpleNamespace(Tensor=Tensor, float32="fp32"),
              triton=SimpleNamespace(cdiv=lambda x, y: -(-x//y), next_power_of_2=lambda n: 1 << (n-1).bit_length()),
              _DECODE_BLOCK_M=64, _BLOCK_N=64, _PARTIAL_LIMIT=2**30, _LOG2E=1.4427,
              _query_tile_prefix=Kernel("prefix"), _rel_attention_kernel=Kernel("dense"),
              _mfma16_rel_attention_kernel=Kernel("mfma16"),
              _kq_rel_attention_kernel=Kernel("kq"),
              _flat_rel_attention_kernel=Kernel("flat"))
    exec(compile(op, "attention.py", "exec"), ns)

    def launch(nt, longest, n, draft=False, heads=24):
        calls.clear()
        kv = Tensor((128, 32, 8, 128))
        ns["_launch"](Tensor((nt, heads, 128)), kv, kv, Tensor((nt+128, heads, 1280)), None, None,
                      Tensor((n, 4)), Tensor((n,)), Tensor((n+1,)), longest, 1., -1,
                      draft=draft, num_splits=3)
        selected = arm != "flat" and not draft and heads == 24
        matrix = 32 if arm == "kq" and longest > 4 else 16
        assert calls[-1][3].get("matrix_instr_nonkdim") == (matrix if selected else None)
        assert calls[-1][3]["BLOCK_N"] == 64
        if selected:
            width = next((b for b in (4, 8) if arm == "kq" and longest <= b), 16)
            assert calls[-1][3]["BLOCK_Q"] == width and calls[-1][3]["num_warps"] == 4
            if calls[-1][0] != "flat":
                assert calls[-1][1] == (3*((longest+15)//16), 8, n)
        return selected

    launch(52, 41, 5)
    assert [c[0] for c in calls] == ["prefix", "flat"]
    assert calls[0][3]["BLOCK"] == 8
    assert calls[1][1] == (21, 8, 1)
    assert calls[1][2][-3:] == (calls[0][2][1], 5, 3)
    for args in ((1, 1, 1), (4, 4, 1), (5, 5, 1), (8, 8, 1), (9, 9, 1), (16, 16, 1), (17, 17, 1),
                 (32, 8, 4), (32, 8, 4, True), (512, 512, 1), (512, 128, 4),
                 (52, 41, 5, False, 32)):
        selected = launch(*args)
        assert [c[0] for c in calls] == [arm if selected else "dense"]
        assert len(calls[0][2]) == 26
