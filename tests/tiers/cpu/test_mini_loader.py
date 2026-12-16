"""Selection, shape and cost checks with no device, Triton or NumPy import."""
from types import SimpleNamespace as NS

import pytest

from scripts.mini_loader import Loaders, OPS, costs, parameters, routes, select, source
from scripts.mini_loader_device import inspect_launch, main, statistics


def buffers(repeat, rows):
    k = 2304 if repeat == 8 else 1152
    layouts = [((rows//repeat, k), "float16"), ((128, 2304, k//2), "uint8"),
               ((128, 2304, k//16), "uint8"), ((rows//repeat,), "float32"), ((128,), "float32"),
               ((1,), "float32"), ((rows*16,), "int32"), ((rows,), "int32"), ((1,), "int32"),
               ((rows, 2304), "bfloat16")]
    return [NS(shape=shape, dtype="torch."+dtype, device="cuda:0", is_contiguous=lambda: True,
               data_ptr=lambda: 1600) for shape, dtype in layouts]


@pytest.mark.parametrize("repeat,k", [(8, 2304), (1, 1152)])
@pytest.mark.parametrize("rows", [64, 128])
def test_independent_dispatch(repeat, k, rows):
    def choose(config, args, n=2304, nv=True, r=rows, width=k, src=repeat):
        return select(config, src, nv, r, width, n, args)

    config = Loaders("packed16", "exact16")
    args = buffers(repeat, rows)
    assert choose(Loaders(), args) == "control"
    assert choose(config, args) == ("packed16" if repeat == 8 else "exact16")
    assert choose(Loaders("packed16"), args) == ("packed16" if repeat == 8 else "control")
    assert choose(Loaders(w2="packed16"), args) == ("control" if repeat == 8 else "packed16")
    assert choose(config, args, nv=False) == "control"
    assert choose(config, args, n=1152) == "control"
    assert choose(config, args, r=8) == "control"
    assert choose(config, args, width=k//2) == "control"
    assert choose(config, args, src=2) == "control"
    for i in range(10):
        for name, value in (("data_ptr", lambda: 18), ("data_ptr", lambda: 0),
                            ("shape", (0,)), ("device", "cuda:1"),
                            ("dtype", "torch.bool"), ("is_contiguous", lambda: False)):
            bad = buffers(repeat, rows)
            setattr(bad[i], name, value)
            assert choose(config, bad) == "control", (i, name)
    constants, opts = parameters(choose(config, args), repeat, True, rows)
    assert constants == dict(K=k, N=2304, REPEAT=repeat, NV=True, BM=16, BN=32, BK=128, LOADER=3)
    assert opts == dict(num_warps=2, num_stages=1, enable_fp_fusion=False)


def test_guard_and_locked_source(tmp_path):
    with pytest.raises(ValueError):
        Loaders("singleton")
    path = tmp_path / OPS
    path.parent.mkdir(parents=True)
    path.write_text("bogus")
    with pytest.raises(ValueError, match="SHA-256"):
        source(tmp_path, "packed16")
    for nv in (False, True):
        const, opts = parameters("control", 8, nv, 8)
        assert const["BK"] == (128 if nv else 64) and const["LOADER"] == 2
        assert opts["waves_per_eu"] == 3
        with pytest.raises(ValueError):
            parameters("packed16", 8, nv, 8)


def test_generated_candidate_hashes_and_unchanged_staging(tmp_path, monkeypatch):
    from cdna2 import stage
    from cdna2.io import read
    from cdna2.models import ROOT
    from scripts import mini_loader

    stage.assemble(tmp_path / "cdna2_inkling", 2, "lut-32x128+lut-32x64",
                   read(ROOT / "scripts/mini-mi210-linear.json"), 3, mini_parity=True)
    control = source(tmp_path, "control")
    first = "                pair = tl.join(raw & 15"
    tail = "            else:\n                exponent = s.to(tl.int32)"
    for mode in ("packed16", "exact16"):
        text = source(tmp_path, mode)
        assert text.startswith(control[:control.index(first)])
        assert text[text.index(tail):] == control[control.index(tail):]
        assert "if LOADER == 3:" in text
    assert "single += tl.sum" in source(tmp_path, "singleton")
    monkeypatch.setattr(mini_loader, "nibble", lambda _: "w = 0\n")
    with pytest.raises(ValueError, match="generated source SHA-256"):
        source(tmp_path, "packed16")
    assert (tmp_path / OPS).read_bytes() == control.encode()


@pytest.mark.parametrize("rows", [8, 64, 128])
def test_synthetic_padding_and_bytes(rows):
    for pattern in ("uniform", "skewed", "repeated", "dispersed"):
        ids = routes(pattern, rows)
        assert len(ids) == rows
        assert all(len(set(ids[i:i+8])) == 8 for i in range(0, rows, 8))
        assert all(0 <= x < 128 for x in ids)
        stats = costs(ids, 8, True)
        assert stats["executed_rows"] == 16 * len(set(ids))
        assert stats["wasted_rows"] == stats["executed_rows"] - rows
        assert stats["singleton_executed_rows"] >= rows
        assert stats["weights_scales"] == len(set(ids)) * 2304 * (1152 + 144)
        assert costs(ids, 1, False)["weights_scales"] == len(set(ids)) * 2304 * (1152 + 36)
        assert stats["singleton_extra_probe_bytes"] == len(set(ids)) * 72 * 8
    assert costs(routes("dispersed", rows), 8, True)["singleton_executed_rows"] == rows
    assert costs(routes("repeated", rows), 8, True)["blocks"] == 8


def test_no_implicit_device_execution(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["loader", "--site", "missing", "--checkpoint", "missing",
                                    "--output", str(tmp_path / "run")])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and not (tmp_path / "run").exists()


def test_reject_missing_or_wrong_dispatch():
    lines = [".name: _grouped_mm_packed16", "gfx90a", ".wavefront_size: 64",
             ".amdhsa_float_denorm_mode_16_64 3", "v_mfma"]

    def check(parts, mode="packed16", obj=b"\x7fELF"):
        compiled = NS(asm={"amdgcn": "\n".join(parts), "hsaco": obj})
        return inspect_launch(compiled, mode, grouped=True)

    assert check(lines)["denorm"] == 3
    for line in lines:
        with pytest.raises(ValueError):
            check([s for s in lines if s != line])
    with pytest.raises(ValueError):
        check(lines, "exact16")
    with pytest.raises(ValueError):
        check(lines, obj=b"")


def test_paired_component_blocks():
    control = [6] * 20
    candidate = [2, 3] * 10
    result = statistics(dict(control=control, packed16=candidate))
    assert result["paired_speed_ratio"] == 2.5 and result["paired_mad"] == .5
    assert result["by_launch_order"] == [3, 2]
    for bad in (candidate[1:], candidate + [1], [0] * 20, [float('nan')] * 20):
        with pytest.raises(ValueError):
            statistics(dict(control=control, exact16=bad))
    with pytest.raises(ValueError):
        statistics(dict(exact16=candidate))
