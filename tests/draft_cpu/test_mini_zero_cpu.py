"""Exercise the Mini zero-budget processor with live CPU tensors, without vLLM."""

import sys
from types import SimpleNamespace

import pytest
import torch

from tests.cpu import test_response_policy as helpers
from tests.helpers import mini_zero_cpu as study
from vllm_cdna2.models.inkling2_mini.mini_frames import END, EOS, MODEL, TEXT, THINK


def test_mask_is_per_slot_including_draft_rows_and_reuse(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", SimpleNamespace(async_tensor_h2d=torch.tensor))
    cls = helpers.load_policy(monkeypatch).MiniZeroBudgetPolicy
    processor = cls(helpers.config(), SimpleNamespace(max_num_reqs=5, device="cpu"))
    assert processor.add_request(0, helpers.params(64))
    assert processor.add_request(1, helpers.params(256, thinking_token_budget=0))
    assert not processor.add_request(2, helpers.params(256, thinking_token_budget=1))
    assert not processor.add_request(3, helpers.params(64, ignore_eos=True))
    assert processor.add_request(4, helpers.params(65))
    processor.apply_staged_writes()

    ctx = SimpleNamespace(expanded_idx_mapping=torch.tensor([2, 1, 1, 4, 0, 3], dtype=torch.int32))
    logits = torch.zeros(6, THINK + 64)
    logits[:, THINK] = 9
    logits[:, TEXT] = 6
    logits[2, TEXT] = -torch.inf
    logits[2, EOS] = 4
    expected = logits.clone()
    expected[[1, 2, 4], THINK] = -torch.inf
    assert processor.apply(logits, ctx) is logits
    assert torch.equal(logits, expected)
    assert logits.argmax(-1).tolist() == [THINK, TEXT, EOS, THINK, TEXT, THINK]

    assert processor.add_request(0, helpers.params(128))
    assert not processor.add_request(1, helpers.params(256, thinking_token_budget=0, stop=["."]))
    processor.apply_staged_writes()
    assert processor.mask is None
    logits.zero_()
    assert not processor.apply(logits, ctx).any()


@pytest.mark.parametrize(
    "arm,blocks,changes",
    [
        ("baseline", 3, []),
        ("direct", 0, [1]),
        ("no-reopen", 1, [4]),
    ],
)
def test_empty_loop_and_two_interventions(arm, blocks, changes):
    def language_model(input_ids, cache, use_cache):
        assert use_cache and input_ids.device.type == "cpu"
        token = int(input_ids[0, -1])
        scores = torch.zeros(1, 1, END + 1)
        if token == MODEL:
            scores[..., THINK] = 2
            scores[..., TEXT] = 1
        else:
            scores[..., {7: MODEL, THINK: 42, END: MODEL, TEXT: 8, 8: END}[token]] = 1
            if token == END and cache == 8:
                scores[..., EOS] = 2
        return SimpleNamespace(last_hidden_state=scores, cache=token)

    model = SimpleNamespace(
        model=SimpleNamespace(language_model=language_model), lm_head=lambda x: x, logit_softcap=lambda x: x
    )
    ids, actual = study.generate(model, [7], 9, arm)
    tail = [] if arm == "baseline" else [MODEL, TEXT, 8, END, EOS]
    assert ids == [MODEL, THINK, END] * blocks + tail
    assert actual == changes


def test_cpu_report_separates_content_and_stop_without_exporting_text():
    tokenizer = SimpleNamespace(decode=lambda ids: "example He answer")
    ids = [MODEL, TEXT, 7, END, EOS]

    def score(output, expected):
        return study.measure(
            tokenizer, "tool/none", {"max_tokens": len(output)}, [7], "direct", output, [1], expected
        )

    assert score(ids, "He")["content_match"]
    miss = score(ids, "Ne")
    assert miss["complete"] and not miss["content_match"] and "example" not in str(miss)
    cutoff = score(ids[:-1], "He")
    assert cutoff["finish"] == "length" and not cutoff["complete"] and cutoff["content_match"] is None
