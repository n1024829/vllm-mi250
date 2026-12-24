"""Validate the actual command lines against the pinned parser without allocating devices."""

import pytest
from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.utils.argparse_utils import FlexibleArgumentParser

from tests.helpers.mini_live import command


@pytest.mark.parametrize(
    "sampler,config,slots",
    [
        ("greedy", None, 4),
        ("probabilistic", None, 4),
        ("probabilistic", "mini-256k", 2),
        ("probabilistic", "mini-shared-256k", 4),
    ],
)
def test_live_command(sampler, config, slots):
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(command(sampler, config)[2:])
    validate_parsed_serve_args(args)
    assert args.max_num_seqs == slots and args.max_model_len == (262928 if config else 4096)
    assert args.speculative_config["draft_sample_method"] == sampler
    assert args.speculative_config["num_speculative_tokens"] == 7
    assert args.enable_prefix_caching == bool(config)
    assert args.cudagraph_metrics and args.port == 18080
