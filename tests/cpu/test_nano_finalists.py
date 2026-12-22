import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from vllm_cdna2.io import digest, read, save
from vllm_cdna2.models.mistral5_nano import finalists as f
from vllm_cdna2.models.mistral5_nano import run_finalists as cli


def report():
    params = {op: dict(op=op, waves=1, tile=0) for op in f.OPS}
    entries = []
    for i in range(24):
        name = f"gdp-{i}"
        params[name] = dict(op="gdp", waves=i + 2, tile=0)
        entries.append(dict(plan=[name, *f.OPS[1:]], nominated_by="c1" if i < 12 else "c4"))
    rankings = {}
    for tag, order in (("c1", entries), ("c4", reversed(entries))):
        rankings[tag] = dict(finalists=[dict(rank=i, **v) for i, v in enumerate(order, 1)])
    return dict(control=list(f.OPS), parameters=params, rankings=rankings, sources={})


def rehearsal(trace, fail=None):
    def fixture(case, rows, width):
        def bind(settings):
            name = settings["gdp"]["waves"]

            def check():
                trace.append(("check", case, name))
                if (case, name) == fail:
                    raise ValueError("Drift")

            def measure():
                trace.append(("measure", case, name))
                if name == 1:
                    return rows * 10.0
                return rows * (name if rows == 1 else 27 - name)

            return SimpleNamespace(check=check, warm=lambda: None, measure_ms=measure)

        return SimpleNamespace(bind=bind, rows=rows, width=width)

    return {case: fixture(case, *shape) for case, shape in f.CASES.items()}


def test_full_matrix_and_paired_orders():
    trace, log = [], []
    result = f.qualify(f.design(report()), rehearsal(trace), log.append)
    assert len(log) == 100 + 96
    assert all(entry["phase"] == "parity" for entry in log[:100])
    assert [e[0] for e in trace[:100]] == ["check"] * 100
    timed = [e for e in trace if e[0] == "measure"]
    assert len(timed) == 96 * 4 * f.TRIALS
    for start in range(0, len(timed), 4):
        pair = timed[start : start + 4]
        assert pair[0] == pair[3] and pair[1] == pair[2]
        assert pair[0][1] == pair[1][1] and pair[0][2] == 1 < pair[1][2]
    for case, (rows, _) in f.CASES.items():
        assert len(result["cases"][case]) == 24
        for orders in result["cases"][case].values():
            assert set(orders) == {"AB", "BA"}
            for item in orders.values():
                assert item["control"]["batch_ms"]["median"] == rows * 10
                assert item["control"]["component_rows_per_second"]["median"] == 100
    assert result["rankings"]["c1"][0]["plan"].startswith("gdp-0/")
    assert result["rankings"]["c4"][0]["plan"].startswith("gdp-23/")


@pytest.mark.parametrize("bad", [("c1-512", 1), ("c4-2048", 2)])
def test_even_last_mismatch_blocks_all_timing(bad):
    trace, log = [], []
    with pytest.raises(ValueError, match="Drift"):
        f.qualify(f.design(report()), rehearsal(trace, bad), log.append)
    assert not any(e[0] == "measure" for e in trace)
    assert log[-1]["phase"] == "parity_failed"


def test_noisy_or_slow_tail_does_not_advance():
    control = [10] * f.TRIALS
    for candidate in ([9] * 19 + [12, 12], [8] * 10 + [9.99] + [10.5] * 10):
        result = f.paired(dict(control=control, candidate=candidate), 4)
        assert result["paired_speedup"]["median"] > 1
        assert not result["clears_noise_and_tail"]
    for value in (0, float("nan"), float("inf"), -1):
        with pytest.raises(ValueError):
            f.stats([value] * f.TRIALS)
    with pytest.raises(ValueError):
        f.stats(control[:-1])


def test_reject_unverified_or_incomplete_search():
    with pytest.raises(ValueError, match="verified"):
        f.schedule(report())
    data = report()
    data["rankings"]["c4"]["finalists"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        f.design(data)


def test_kit_and_opt_in(tmp_path, monkeypatch):
    from pathlib import Path

    package = Path(f.__file__).resolve().parent
    wheel = tmp_path / "vllm_cdna2-demo.whl"
    with ZipFile(wheel, "w") as archive:
        for module in ("run_4k", "run_finalists", "finalists", "finalist_device"):
            archive.write(package / f"{module}.py", f"vllm_cdna2/models/mistral5_nano/{module}.py")
    path, kit = tmp_path / "screen.json", tmp_path / "kit"
    save(path, report())
    monkeypatch.setattr(f, "SCREEN", digest(read(path)))
    monkeypatch.setattr(cli, "SCREEN", f.SCREEN)
    monkeypatch.setattr(cli, "run", Mock(side_effect=AssertionError("Unexpected device run")))
    checksum = cli.prepare(kit, wheel, path, "a" * 40)
    flags = ["--kit", str(kit), "--sha256", checksum]
    cli.main(["verify", *flags])
    with pytest.raises(SystemExit):
        cli.main(["run", *flags, "--out", str(tmp_path / "unused")])
    with pytest.raises(ValueError, match="checksum"):
        cli.verify(kit, "wrong")
    save(kit / "verified.json", {})
    with pytest.raises(ValueError, match="verified"):
        cli.verify(kit, checksum)
    cli.run.assert_not_called()


def test_timeout_fails_closed(tmp_path, monkeypatch):
    context = Mock()
    process = context.Process.return_value
    process.is_alive.return_value = True
    monkeypatch.setattr(cli.multiprocessing, "get_context", lambda method: context)
    out = tmp_path / "out"
    with pytest.raises(TimeoutError):
        cli.run(tmp_path, "x", out)
    process.kill.assert_called_once()
    assert read(out / "status.json")["status"] == "failed"
    with pytest.raises(FileExistsError):
        cli.run(tmp_path, "x", out)


def test_lazy_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from vllm_cdna2.models.mistral5_nano import run_finalists, "
            "finalist_device; assert not {'torch', 'triton', 'vllm'}.intersection(sys.modules)",
        ],
        check=True,
    )
