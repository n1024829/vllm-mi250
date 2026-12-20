# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only configuration and registration tests for Inkling 2 Mini."""

import copy
import json

import pytest
from vllm.models.inkling2.configs import (
    Inkling2DSparkConfig,
    Inkling2LoopMMConfig,
    Inkling2MMConfig,
    Inkling2ModelConfig,
)
from vllm.transformers_utils.config import get_config

from vllm_cdna2.models.inkling2.cache import validate_loop_config

MINI_TEXT_CONFIG = {
    "model_type": "inkling2_loop_text",
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "n_layers_per_attn_res_block": 6,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "intermediate_size": 1152,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "local_layer_ids": [
        0,
        1,
        2,
        3,
        4,
        6,
        7,
        8,
        9,
        10,
        12,
        13,
        14,
        15,
        16,
        18,
        19,
        20,
        21,
        22,
    ],
    "loop_config": {
        "core_start": 6,
        "core_end": 18,
        "num_passes": 3,
        "gate_rank": 64,
        "is_varloop": False,
    },
}


MINI_CONFIG = {
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "text_config": MINI_TEXT_CONFIG,
    "mtp_config": {
        "hidden_size": 2304,
        "num_hidden_layers": 3,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 9216,
        "max_position_embeddings": 1048576,
        "torch_dtype": "bfloat16",
        "q_bias": False,
        "o_bias": False,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "local_layer_ids": [0, 2],
        "sliding_window_size": 1024,
        "block_size": 8,
        "markov_rank": 256,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 23, 41, 48],
    },
}


def test_mini_loop_config_tracks_every_layer_visit():
    config = Inkling2LoopMMConfig(**copy.deepcopy(MINI_CONFIG))
    text = config.text_config
    assert text.loop_core_layers == range(6, 18)
    assert text.num_loop_passes == 3
    assert text.num_layer_visits == 48
    assert text.layer_visit_ids(0) == [0]
    assert text.layer_visit_ids(6) == [6, 18, 30]
    assert text.layer_visit_ids(17) == [17, 29, 41]
    assert text.layer_visit_ids(18) == [42]
    assert text.layer_visit_ids(23) == [47]


def test_mini_config_json_round_trip(tmp_path):
    config = Inkling2LoopMMConfig(**copy.deepcopy(MINI_CONFIG))
    config.save_pretrained(tmp_path)
    restored = Inkling2LoopMMConfig.from_pretrained(tmp_path)
    assert restored.text_config.loop_config == MINI_TEXT_CONFIG["loop_config"]
    assert restored.text_config.num_layer_visits == 48
    assert restored.architectures == ["Inkling2LoopForConditionalGeneration"]
    assert json.loads((tmp_path / "config.json").read_text())["model_type"] == (
        "inkling2_loop"
    )


def test_local_checkpoint_uses_loop_config_class(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(MINI_CONFIG))
    config = get_config(str(tmp_path), trust_remote_code=False)
    assert isinstance(config, Inkling2LoopMMConfig)
    assert config.text_config.num_layer_visits == 48


def test_loop_and_non_loop_checkpoints_cannot_be_mixed():
    text = copy.deepcopy(MINI_TEXT_CONFIG)
    with pytest.raises(ValueError, match="inkling2_loop"):
        Inkling2MMConfig(text_config=text)
    with pytest.raises(ValueError, match="architectures"):
        Inkling2LoopMMConfig(
            text_config=text,
            architectures=["Inkling2ForConditionalGeneration"],
        )
    plain = copy.deepcopy(MINI_TEXT_CONFIG)
    plain.pop("loop_config")
    with pytest.raises(ValueError, match="loop_config"):
        Inkling2LoopMMConfig(text_config=plain)


def test_fixed_loop_rejects_serving_overrides():
    text = copy.deepcopy(MINI_TEXT_CONFIG)
    with pytest.raises(ValueError, match="is_varloop"):
        Inkling2ModelConfig(**text, loop_share_cache=True)
    with pytest.raises(ValueError, match="is_varloop"):
        Inkling2ModelConfig(**text, loop_num_passes=2)
    varloop = copy.deepcopy(text)
    varloop["loop_config"]["is_varloop"] = True
    with pytest.raises(ValueError, match="loop_share_cache is not supported"):
        validate_loop_config(Inkling2ModelConfig(**varloop, loop_share_cache=True))
    one_pass = copy.deepcopy(text)
    one_pass["loop_config"]["num_passes"] = 1
    with pytest.raises(ValueError, match="at least 2 passes"):
        Inkling2ModelConfig(**one_pass)


@pytest.mark.parametrize("block,start,end", [(1, 1, 2), (6, 6, 17), (6, 7, 19)])
def test_loop_core_must_span_two_aligned_attn_res_blocks(block, start, end):
    text = copy.deepcopy(MINI_TEXT_CONFIG)
    text["n_layers_per_attn_res_block"] = block
    text["loop_config"].update(core_start=start, core_end=end)
    with pytest.raises(ValueError, match="two aligned AttnRes blocks"):
        validate_loop_config(Inkling2ModelConfig(**text))


def test_dspark_target_ids_are_layer_visits():
    config = Inkling2LoopMMConfig(**copy.deepcopy(MINI_CONFIG))
    draft = Inkling2DSparkConfig.from_target(config)
    assert draft.target_layer_ids == [5, 23, 41, 48]
    config.text_config.loop_num_passes = 2
    with pytest.raises(ValueError, match="loop passes"):
        Inkling2DSparkConfig.from_target(config)
