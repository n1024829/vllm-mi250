import pytest

from vllm_cdna2.models.mistral5_nano.depth_policy import Evidence, calibration, matched_order, select


def test_fallback_is_conservative_across_orders_and_near_stop():
    fast = {
        0: Evidence(100, 10, (), ()),
        1: Evidence(100, 12, (100,), (80,)),
        2: Evidence(100, 13, (100, 80), (80, 72)),
    }
    slow = {**fast, 1: Evidence(100, 22, (100,), (80,)), 2: Evidence(100, 15, (100, 10), (10, 1))}
    assert select([fast, fast], remaining=64) == 2
    assert select([fast, fast], remaining=2) == 1
    assert select([fast, fast], remaining=1) == 0
    assert select([fast, slow], remaining=64) == 0
    assert select([fast], remaining=64) == 0


def test_policy_rejects_censored_and_nonfinite_data():
    with pytest.raises(ValueError):
        Evidence(5, 1, (5, 4), (1, 0))
    with pytest.raises(ValueError):
        Evidence(5, float("inf"), (), ())
    progress = dict(steps=20, reached=[20, 10], accepted=[10, 4], committed=34)
    assert calibration(progress, 17).seconds == 2
    with pytest.raises(ValueError):
        calibration(progress | dict(committed=35), 17)


def test_matched_order_ignores_holdout_and_pools_time():
    trials = {
        name: [dict(length=12, decode_tps=rate) for rate in (1, speed, 100)]
        for name, speed in (("english", 5), ("code", 10), ("library", 0))
    }
    traces = {name: dict(widths=[6] + [1] * 11, outputs=[1] * 12) for name in ("english", "code")}
    arms = {0: (trials, traces)}
    assert matched_order(arms) == {0: Evidence(20, 3, (), ())}
    trials["code"][0]["length"] = 13
    with pytest.raises(ValueError, match="lengths"):
        matched_order(arms)


def test_admission_resets_deep_flags_on_fallback(tmp_path):
    from vllm_cdna2.models.mistral5_nano.depth_policy import admit

    env = {"VLLM_CDNA2_NANO_4K": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    fast = {
        0: Evidence(100, 10, (), ()),
        1: Evidence(100, 12, (100,), (80,)),
        2: Evidence(100, 13, (100, 80), (80, 72)),
    }
    for budget, expected in [(64, 2), (2, 1), (1, 0)]:
        depth, opts = admit(tmp_path, [fast, fast], remaining=budget, env=env)
        assert depth == expected
        assert opts.get("speculative_config", {}).get("num_speculative_tokens", 0) == expected
        assert env["VLLM_CDNA2_NANO_GRAPH_4K"] == str(int(expected == 0))
        assert (
            env["VLLM_CDNA2_NANO_MTP_BATCH_GDP"] == env["VLLM_CDNA2_NANO_MTP_GRAPH"] == str(int(expected > 0))
        )
        assert env.get("VLLM_CDNA2_NANO_MTP_DEPTH") == ("2" if expected == 2 else None)
    with pytest.raises(ValueError, match="isolated"):
        admit(tmp_path, [fast, fast], remaining=64, env=env | {"VLLM_CDNA2_NANO_GRAPH_512": "1"})


def test_break_even_observations_reset_for_next_owner():
    from vllm_cdna2.models.mistral5_nano.depth_policy import BreakEven

    gate = BreakEven(10, minimum=4)
    for count in (1, 2, 1):
        assert gate.observe(count, 0.15) == 1
    assert gate.observe(2, 0.15) == 0
    with pytest.raises(ValueError):
        gate.observe(1, 0.1)
    gate.reset()
    assert gate.steps == gate.seconds == gate.committed == 0
    assert all(gate.observe(2, 0.15) == 1 for _ in range(10))
    with pytest.raises(ValueError):
        gate.observe(3, 0.1)
    with pytest.raises(ValueError):
        gate.observe(2, float("nan"))


@pytest.mark.parametrize("fail", [False, True])
def test_dynamic_budget_restores_on_terminal_and_failure(monkeypatch, fail):
    from types import SimpleNamespace as NS

    from vllm_cdna2.models.mistral5_nano import depth_policy, nano_full

    scheduler = NS(dynamic_sd_lookup=[0, 1, 1], num_spec_tokens=1)
    engine = NS(
        engine_core=NS(engine_core=NS(scheduler=scheduler)),
        has_unfinished_requests=lambda: False,
        add_request=None,
    )
    gate = depth_policy.BreakEven(10, minimum=2)
    clock = iter([1.0, 1.2, 1.4])
    monkeypatch.setattr(depth_policy, "time", NS(perf_counter=lambda: next(clock)))

    def simulate(proxy, *args, **kwargs):
        assert gate.steps == 0
        for n, budget in [(1, 1), (1, 1), (3, 1), (4, 0), (6, 0)]:
            row = NS(request_id="r", outputs=[NS(token_ids=list(range(n)))], finished=n == 6)
            engine.step = lambda row=row: [row]
            assert proxy.step() == [row]
            assert scheduler.dynamic_sd_lookup == [0, budget, 1]
        if fail:
            raise RuntimeError("interrupted")
        return 6

    monkeypatch.setattr(nano_full, "generate", simulate)
    gate.observe(1, 1)
    if fail:
        with pytest.raises(RuntimeError, match="interrupted"):
            depth_policy.adaptive_generate(engine, [], "r", None, gate=gate)
    else:
        assert depth_policy.adaptive_generate(engine, [], "r", None, gate=gate) == 6
    assert scheduler.dynamic_sd_lookup == [0, 1, 1]
    assert gate.steps == 2 and gate.committed == 3
