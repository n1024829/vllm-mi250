import json

import pytest

from tests.helpers import mini_live as live
from tests.helpers.mini_live_4k import histories


@pytest.mark.parametrize("sampler", ["greedy", "probabilistic"])
def test_bundled_mini(sampler):
    argv = live.command(sampler)
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    assert argv[2] == spec["model"] == "/model"
    assert spec["draft_sample_method"] == sampler and spec["num_speculative_tokens"] == 7
    assert "--no-enable-prefix-caching" in argv and "--cudagraph-metrics" in argv


def test_proposal_history_stays_with_owner():
    events = [
        dict(
            returned=False, slots=[dict(owner_sha256=i, admitted=True, prompt_sha256=f"p{i}") for i in (0, 1)]
        ),
        dict(
            returned=True,
            slots=[
                dict(owner_sha256=i, retired=False, verified=7, proposed=7, sampled=i + 1) for i in (1, 0)
            ],
        ),
    ]
    assert histories(events) == {"p0": [0], "p1": [1]}
    events[1]["slots"][0]["verified"] = 6
    with pytest.raises(ValueError, match="Clipped"):
        histories(events)


def test_tp_isolation_strips_mini_profile_and_tp1_overrides():
    env = {key: "1" for key in live.TP1_ONLY_ENV}
    env["VLLM_CDNA2_MINI_PROFILE"] = "256k-chat"
    env["UNRELATED"] = "keep"
    assert live.strip_overrides(env, 4) == {"UNRELATED": "keep"}
    kept = {"VLLM_CDNA2_MINI_PROFILE": "256k-chat", "UNRELATED": "keep"}
    assert live.strip_overrides(kept, 1) == {"VLLM_CDNA2_MINI_PROFILE": "256k-chat", "UNRELATED": "keep"}
