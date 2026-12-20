"""Exercise the server policy without importing vLLM, PyTorch or a tokenizer."""

import sys
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers import mini_probe
from vllm_cdna2.io import digest
from vllm_cdna2.models.inkling2_mini import mini_frames


@pytest.mark.parametrize("mode", ["eager", "decode-graph"])
@pytest.mark.parametrize("cache", [True, False])
def test_server_policy_only_changes_native_processor(mode, cache):
    from vllm_cdna2.serve import serve_command

    trial = dict(runtime="plugin", api_validation=True, mode=mode, tp=1, prefix_cache=cache)
    plain = serve_command(trial)
    assert "--logits-processors" not in plain
    assert serve_command(trial, response_policy="reserve64") == [
        *plain,
        "--logits-processors",
        "vllm_cdna2.models.inkling2_mini.response_policy:MiniResponsePolicy",
    ]
    assert serve_command(trial, response_policy="reserve64-zero") == [
        *plain,
        "--logits-processors",
        "vllm_cdna2.models.inkling2_mini.response_policy:MiniZeroBudgetPolicy",
    ]
    assert serve_command(trial) == plain
    for change in (dict(tp=2), dict(chunk_budget=1024), dict(api_validation=False), dict(runtime="stock")):
        with pytest.raises(ValueError, match="Response policy"):
            serve_command({**trial, **change}, response_policy="reserve64")
        with pytest.raises(ValueError, match="Response policy"):
            serve_command({**trial, **change}, response_policy="reserve64-zero")
    with pytest.raises(ValueError, match="Response policy"):
        serve_command(trial, response_policy="unknown")


class BudgetState:
    """Record the native dispatch boundary. No generated tokens or scores."""

    def __init__(self, req_states, config):
        self.requests = req_states
        self.config = config
        self.slots = {}
        self.calls = []

    def add_request(self, req_idx, sampling_params):
        self.slots[req_idx] = sampling_params.thinking_token_budget
        return self.slots[req_idx] is not None

    def apply_staged_writes(self):
        self.calls.append(dict(self.slots))

    def apply(self, logits, ctx):
        self.calls.append((logits, ctx))


def load_policy(monkeypatch):
    base = "vllm.v1.worker.gpu.sample."
    monkeypatch.setitem(sys.modules, base + "logits_processor", SimpleNamespace(LogitsProcessor=object))
    monkeypatch.setitem(
        sys.modules, base + "thinking_budget", SimpleNamespace(ThinkingBudgetState=BudgetState)
    )
    path = Path(mini_frames.__file__).with_name("response_policy.py")
    spec = spec_from_file_location("vllm_cdna2.models.inkling2_mini.response_policy", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def policy(monkeypatch):
    return load_policy(monkeypatch).MiniResponsePolicy


def config():
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="inkling2_loop")),
        reasoning_config=SimpleNamespace(
            reasoning_parser="inkling",
            reasoning_start_token_ids=[mini_frames.THINK],
            reasoning_end_token_ids=[mini_frames.END],
            natural_reasoning_end_token_ids=[mini_frames.END],
        ),
    )


def params(max_tokens=256, **overrides):
    settings = dict(
        max_tokens=max_tokens,
        temperature=0,
        skip_special_tokens=False,
        ignore_eos=False,
        eos_token_id=mini_frames.EOS,
        min_tokens=0,
        stop=[],
        stop_token_ids=[],
        structured_outputs=None,
        allowed_token_ids=None,
        logit_bias=None,
        bad_words=None,
        thinking_token_budget=None,
        trace_decode_token_ids=None,
        prompt_logprobs=None,
    )
    settings.update(overrides)
    return SimpleNamespace(**settings)


def test_locked_controls_and_explicit_budgets(policy):
    processor = policy(config(), object())
    fixtures = mini_probe.fixtures()
    for i, key in enumerate(mini_probe.CONTROLS):
        body = fixtures[key]
        assert digest(body) == mini_probe.LOCKS[key + "/original"]["request"]
        sp = params(body["max_tokens"], seed=body.get("seed"))
        original = deepcopy(sp)
        assert processor.add_request(i, sp)
        assert sp == original
    assert processor.state.slots == {0: 192, 1: 64, 2: 192, 3: 192, 4: 64}

    for key, body in mini_probe.budget_requests():
        sp = params(body["max_tokens"], thinking_token_budget=body["thinking_token_budget"])
        original = deepcopy(sp)
        assert not processor.add_request(0, sp)
        assert processor.state.slots[0] is None and sp == original
        assert body == dict(fixtures[key], thinking_token_budget=sp.thinking_token_budget)


def test_slot_reset_and_stock_processor_protocol(policy):
    states, cfg = object(), config()
    processor = policy(cfg, states)
    assert processor.state.requests is states and processor.state.config is cfg.reasoning_config
    assert processor.add_request(1, params(103))
    assert processor.add_request(0, params(43))
    processor.apply_staged_writes()
    assert not processor.add_request(1, params(103, ignore_eos=True))
    assert processor.add_request(0, params(512))
    processor.apply_staged_writes()
    logits, ctx = object(), object()
    assert processor.apply(logits, ctx) is logits
    assert processor.state.calls == [{1: 39, 0: 0}, {1: None, 0: 448}, (logits, ctx)]


def test_candidate_keeps_controls_and_seven_positive_budgets(monkeypatch):
    processor = load_policy(monkeypatch).MiniZeroBudgetPolicy(
        config(), SimpleNamespace(max_num_reqs=1, device="cpu")
    )
    fixtures = mini_probe.fixtures()
    for key in mini_probe.CONTROLS:
        sp = params(fixtures[key]["max_tokens"])
        assert processor.add_request(0, sp)
        assert processor.zero == [False] and processor.state.slots[0] == sp.max_tokens - 64
    for _, body in mini_probe.budget_requests():
        cap = body["thinking_token_budget"]
        sp = params(body["max_tokens"], thinking_token_budget=cap)
        before = deepcopy(sp)
        assert processor.add_request(0, sp) is (cap == 0)
        assert sp == before and processor.zero == [cap == 0]
        assert processor.state.slots[0] is None


@pytest.mark.parametrize(
    "change",
    [
        dict(ignore_eos=True),
        dict(temperature=0.1),
        dict(skip_special_tokens=True),
        dict(eos_token_id=mini_frames.END),
        dict(stop=["."]),
        dict(stop_token_ids=[mini_frames.END]),
        dict(min_tokens=2),
        dict(structured_outputs=object()),
        dict(allowed_token_ids=[1]),
        dict(bad_words=["word"]),
        dict(logit_bias={1: 2}),
        dict(trace_decode_token_ids=[1]),
        dict(max_tokens=None),
        dict(prompt_logprobs=8),
    ],
)
def test_excluded_requests_clear_previous_budget(policy, change, monkeypatch):
    processor = policy(config(), object())
    assert processor.add_request(3, params())
    assert not processor.add_request(3, params(**change))
    assert processor.state.slots == {3: None}
    candidate = load_policy(monkeypatch).MiniZeroBudgetPolicy(
        config(), SimpleNamespace(max_num_reqs=1, device="cpu")
    )
    assert candidate.add_request(0, params(thinking_token_budget=0))
    assert not candidate.add_request(0, params(thinking_token_budget=0, **change))
    assert candidate.zero == [False] and candidate.state.slots[0] is None


@pytest.mark.parametrize(
    "field",
    [
        "reasoning_start_token_ids",
        "reasoning_end_token_ids",
        "natural_reasoning_end_token_ids",
    ],
)
def test_refuse_incompatible_marker_sequences(policy, field):
    cfg = config()
    setattr(cfg.reasoning_config, field, [mini_frames.END, mini_frames.EOS])
    with pytest.raises(ValueError):
        policy(cfg, object())


def test_refuse_missing_parser_or_wrong_model(policy):
    cfg = config()
    cfg.reasoning_config = None
    with pytest.raises(ValueError):
        policy(cfg, object())
    cfg = config()
    cfg.model_config.hf_config.model_type = "inkling2"
    with pytest.raises(ValueError):
        policy(cfg, object())
