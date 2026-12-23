from itertools import product
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.nano_combinations import FAMILIES, PREFIX, Arm, compare
from vllm_cdna2.models.mistral5_nano import layout


@pytest.mark.parametrize("name", ["fixed", "adaptive"])
def test_pair_against_real_checkout(tmp_path, monkeypatch, name):
    wheel = tmp_path / "source.whl"
    with ZipFile(wheel, "w") as z:
        for module in ("layout", "integration", "candidate"):
            path = Path(layout.__file__).with_name(module + ".py")
            z.write(path, "vllm_cdna2/models/mistral5_nano/" + path.name)
    candidate = Arm(family=name)
    plan = compare(candidate, wheel, "a" * 64)
    assert plan["qualified"] is False and plan["orders"] == [["A", "B"], ["B", "A"]]
    for order in plan["orders"]:
        for key in order:
            settings = plan["arms"][key]
            with monkeypatch.context() as env:
                env.delenv(PREFIX + "SINGLE", raising=False)
                for k in ("PETIT_W1", "PETIT_W2"):
                    env.delenv(PREFIX + k, raising=False)
                for k, v in settings["environment"].items():
                    env.setenv(k, v)
                tiles = layout.petit_tiles(candidate=True, draft=False)
                assert tiles == ((0, 0) if key == "A" else (32, 32))
                assert layout.single_widths(tiles) == ((32, 8) if key == "B" and name == "adaptive" else None)
    with pytest.raises(ValueError, match="Missing finalist"):
        compare(Arm(family="c1"), wheel, "a" * 64)


def test_all_policies_reject_ambient_switches():
    for users, mode, name in product((1, 2, 4), ("eager", "graph", "prefill", "combined"), FAMILIES):
        arm = Arm(users, mode, name)
        allowed = (
            name == "control"
            or (name == "writer" and users != 2 and mode in ("prefill", "combined"))
            or (name == "mtp" and users == 1 and mode == "eager")
            or (
                name not in ("writer", "mtp")
                and mode == "combined"
                and users == (4 if name.startswith("c4-") else 1)
            )
        )
        if not allowed:
            with pytest.raises(ValueError):
                arm.settings()
            continue
        settings = arm.settings()
        env = settings["environment"]
        arm.check(dict(env, SLURM_JOB_ID="42"))
        assert settings["slots"] == (4 if users == 4 else 2)
        assert settings["depth"] == int(name == "mtp")
        for stale in (
            "FINALIST",
            "SINGLE",
            "PETIT_W1",
            "FUSION",
            "GRAPH_WRITER",
            "ORDERED_SOFTMAX",
            "WAVE64_DECODE",
        ):
            with pytest.raises(ValueError, match="Stale"):
                arm.check(dict(env, **{PREFIX + stale: "stale"}))


def test_writer_and_stack_do_not_leak():
    env = Arm(4, "combined", "writer").settings()["environment"]
    assert env[PREFIX + "GRAPH_WRITER"] == "1" and env[PREFIX + "FUSION"] == "c4=b128w2"
    assert PREFIX + "C4_REFERENCE" not in env
    assert Arm(4, "eager").settings()["environment"][PREFIX + "C4_REFERENCE"] == "1"
    env = Arm(family="stack").settings()["environment"]
    assert all(env[PREFIX + k] == "1" for k in ("CONV_SILU", "GATED_RMS", "WAVE64_DECODE"))
    assert PREFIX + "ORDERED_SOFTMAX" not in env
