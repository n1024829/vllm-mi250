import shlex
from pathlib import Path

import pytest

from scripts.mini_validation import STAGES, commands, example, examples, inspect


def test_worker_controls_exist_and_cannot_submit():
    root = Path(__file__).resolve().parents[2]
    for cmd in commands().values():
        argv = shlex.split(cmd)
        assert argv[0] == "python" and not any(x in cmd for x in ("sbatch", "srun", "ssh"))
        module = argv[argv.index("-m") + 1]
        if module == "pytest":
            assert all((root / file).is_file() for file in argv[-2:])
        else:
            assert (root / (module.replace(".", "/") + ".py")).is_file()
    assert shlex.split(commands()["chats"])[-2:] == ["chats", "/scratch/evidence"]
    assert shlex.split(commands()["shared"])[-2] == "shared"
    assert shlex.split(commands()["paired"])[4:] == [
        "full",
        "$HEAD_SHA",
        "$SIF_SHA256",
        "$SLURM_JOB_ID",
        "$WHEEL",
    ]


def test_decisions_and_two_orders():
    result = examples()
    for name in ("incomplete", "mismatched", "failed"):
        assert result[name]["verdict"] == name
    assert result["valid"]["verdict"] == "consistent synthetic example"
    assert set(result["valid"]["by_order"]) == set(STAGES)
    assert all(set(arms) == {"AB", "BA"} for arms in result["valid"]["by_order"].values())


@pytest.mark.parametrize(
    "key,value",
    [
        ("dispatch", False),
        ("stops", False),
        ("isolated", False),
        ("quality", False),
        ("exact", False),
        ("recovery", False),
        ("gap", 0.02),
        ("gap", float("nan")),
        ("cold_s", float("inf")),
        ("peak_bytes", 64 * 2**30),
        ("prefill_tps", 570),
        ("warm_s", 0.53),
        ("per_user", [22, 22, 22, 1]),
        ("aggregate_tps", 1),
        ("finite", 1),
    ],
)
def test_one_bad_reverse_arm_vetoes_summary(key, value):
    data = example()
    data[-3][key] = value
    assert inspect(data)[0] == "failed"


def test_restore_and_pairing():
    rows = example()
    rows[-1]["per_user"][0] = 15
    assert inspect(rows)[0] == "failed"
    rows = example()
    del rows[0]["outputs"]
    assert inspect(rows)[0] == "incomplete"
    for key in ("sampler", "fixture", "wheel", "order", "proposal", "device", "outputs"):
        rows = example()
        rows[1][key] = "wrong"
        assert inspect(rows)[0] == "mismatched"


@pytest.mark.parametrize(
    "index, key, edge, outside",
    [
        (1, "aggregate_tps", 17.64, 17.639999),
        (1, "per_user", [19.6], [19.599999]),
        (1, "warm_s", 0.525, 0.525001),
        (1, "prefill_tps", 588, 587.999999),
        (1, "peak_bytes", 65000000000 + 256 * 2**20, 65000000001 + 256 * 2**20),
        (4, "per_user", [19.0], [18.999999]),
        (4, "cold_s", 1.05, 1.050001),
        (11, "aggregate_tps", 18.9, 18.899999),
        (11, "per_user", [21.0], [20.999999]),
    ],
)
def test_inclusive_limits_do_not_depend_on_binary_rounding(index, key, edge, outside):
    data = example()
    data[index][key] = edge
    assert inspect(data)[0] == "consistent synthetic example"
    data[index][key] = outside
    assert inspect(data)[0] == "failed"
