from copy import deepcopy

import pytest

from scripts import cpu_context as ctx
from scripts.mini_score_replay import rehearse


def test_bounded_collector():
    m,e = rehearse()
    assert ctx.compare(m,e)["status"] == "scores_equal"
    for i, repeat in enumerate((262624, 262592)):
        turns = e["captures"][i]["turns"]
        assert [turn["cached_tokens"] for turn in turns] == [0,262144,262144,repeat,0,262144,0]
    for fault in ("stale", "evicted", "geometry", "prefix", "reset", "extra"):
        bad = deepcopy(e)
        cap = bad["captures"][0]
        if fault == "stale":
            cap["turns"][4]["cached_tokens"] = 262144
        elif fault == "evicted":
            cap["turns"][3]["cached_tokens"] = 262144
        elif fault == "prefix":
            cap["turns"][2]["rows"][0]["prefix_sha256"] = "1"*64
        elif fault == "reset":
            cap["turns"][0]["reset_success"] = False
        elif fault == "extra":
            cap["turns"][0]["rows"] *= 2
        else:
            cap["cache"]["effective_attention_block_size"] = 64
        with pytest.raises(ValueError):
            ctx.compare(m, bad)
    e["captures"][1]["turns"][3]["rows"][1]["logprob"] -= .125
    assert ctx.compare(m, e)["first_difference"]["first_position"] == 262657
