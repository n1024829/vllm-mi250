"""Opt-in Mini chat server for the pinned plugin image. Planning is offline."""

import argparse
import json
import os

from vllm_cdna2 import serve
from vllm_cdna2.catalog import MINI, checkpoint_check, model_shape, models
from vllm_cdna2.runtime import check_version


def profile(*, budget=2048, retention=16384, checkpoint="/model"):
    trial = dict(
        runtime="plugin",
        checkpoint=str(checkpoint),
        shape=model_shape(models()[MINI]),
        tp=1,
        mode="decode-graph",
        prefix_cache=True,
        api_validation=True,
        chunk_budget=budget,
        max_seqs=1,
        kv_cache_dtype="bfloat16",
    )
    limits = dict(max_model_len=serve.MINI_CHAT_LEN, retention=retention)
    serve.serve_command(trial, **limits)  # Validate before allocating a server or creating output.
    return trial, limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "serve"))
    parser.add_argument("--checkpoint", default="/model")
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--retention", type=int, choices=serve.MINI_CHAT_INTERVALS, default=16384)
    args = parser.parse_args()
    trial, limits = profile(
        budget=args.max_num_batched_tokens, retention=args.retention, checkpoint=args.checkpoint
    )
    command = serve.serve_command(trial, **limits)
    if args.action == "plan":
        print(
            json.dumps(
                dict(
                    execution_authorized=False,
                    input_tokens=serve.MINI_CHAT_INPUT,
                    output_tokens=serve.MINI_CHAT_OUTPUT,
                    argv=command,
                ),
                indent=2,
            )
        )
        return
    check_version()
    if checkpoint_check(args.checkpoint, hash_weights=True):
        parser.error("Mini checkpoint verification failed")
    # Keep the diagnostic server's reset and config endpoints off for normal chat.
    os.environ.update(
        VLLM_USE_RUST_FRONTEND="0",
        VLLM_SERVER_DEV_MODE="0",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_CDNA2_ENABLE="1",
        VLLM_PLUGINS="vllm_cdna2",
        VLLM_ROCM_USE_AITER="0",
    )
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
