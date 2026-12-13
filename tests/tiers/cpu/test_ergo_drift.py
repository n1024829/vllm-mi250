"""Require all fixed-input witnesses even if the original device errors are small."""
from copy import deepcopy

import pytest

from scripts.mi210.ergo_drift import validate


def test_ergo_drift():
    names = ["control"] + [f"{group}.layer{i}" for group in ("short", "window") for i in range(1, 4)]
    stages = ["up", "down", "shared_up", "fixed_shared_down", "shared_down", "mlp",
              "fixed_routed", "fixed_shared", "fixed_both"]
    records = [dict(case=name, stage=stage, count=128, differing=0, max_abs=0)
               for name in names for stage in stages]
    report = dict(reference_sha256="ref", diagnostic=True, checks=records)
    replay = dict(reference_sha256="ref", cases={k: dict(up=0, down=0, shared_down=0, mlp=0) for k in names})
    records[0].update(differing=1, max_abs=.125, device_closer=1, cpu_closer=0, ties=0)
    replay["cases"]["control"]["up"] = .125
    assert validate(report, replay) == 63
    for changes in (dict(reference_sha256="changed"), dict(checks=records[:-1]),
                    dict(checks=records + records[:1]), dict(checks=records[:-1] + records[:1])):
        with pytest.raises(ValueError):
            validate(dict(report, **changes), replay)
    for changes in (dict(max_abs=.25), dict(differing=0), dict(ties=1), dict(stage="invalid")):
        wrong = deepcopy(report)
        wrong["checks"][0].update(changes)
        with pytest.raises(ValueError):
            validate(wrong, replay)
