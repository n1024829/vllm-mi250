"""Print isolated Mini KV server settings or check a captured worker. Never start a server."""
import argparse
import json
from pathlib import Path

from cdna2.io import read
from cdna2.models import MINI, checkpoint_check, models
from cdna2.numerics import visits
from cdna2.precision import expert_formats
from cdna2.runtime import runtime
from cdna2.serve import MINI_256K, MINI_SCAN_BUDGETS, serve_command
from scripts.mini_kv_stage import prepare


def plan(builds, phase, budget=None):
    long = phase == "256k"
    if phase not in ("4k-eager", "4k-graph", "256k"):
        raise ValueError("Unknown Mini KV phase")
    if long:
        if type(budget) is not int or budget not in MINI_SCAN_BUDGETS or budget <= 512:
            raise ValueError("Supply an explicit tested long-context budget above 512")
    elif budget is not None:
        raise ValueError("The 4K baseline uses budget 512")
    trial = dict(runtime="plugin", tp=1, max_seqs=1, api_validation=True,
                 mode="eager" if phase == "4k-eager" else "decode-graph",
                 prefix_cache=long, chunk_budget=budget if long else 512)
    argv = serve_command(trial, max_model_len=MINI_256K if long else 4096, retention=16384 if long else 0)
    if "--compilation-config" in argv:
        index = argv.index("--compilation-config") + 1
        argv[index] = json.dumps(dict(json.loads(argv[index]), cudagraph_capture_sizes=[1]))
    argv.extend(["--block-size", "32", "--enable-hybrid-kv-cache-manager"])
    env = dict(PYTHONPATH="/opt/cdna2", PYTHONDONTWRITEBYTECODE="1", CDNA2_INKLING="1",
               VLLM_PLUGINS="cdna2", VLLM_ROCM_USE_AITER="0", VLLM_USE_RUST_FRONTEND="0",
               VLLM_SERVER_DEV_MODE="1", HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
               CDNA2_EVIDENCE_DIR="/results")
    sites = {kind: dict(site=str(builds / kind / "site"), site_sha256=identity,
                        env=env if kind == "control" else dict(env, CDNA2_MINI_INT8_KV="1"))
             for kind, identity in prepare(builds).items()}
    return dict(device_execution=False, image=runtime()["stock_image"], phase=phase, argv=argv, sites=sites)


def check_worker(record, kind, identity, formats):
    cfg = models()[MINI]["config"]["text_config"]
    counts = [0] * cfg["num_hidden_layers"]
    for layer, _ in visits(cfg):
        counts[layer] += 1
    expected = dict(site_sha256=identity, model="cdna2.mini", experts="cdna2_inkling.moe", rank=0,
                    visits=counts, loop_passes=3, method="none", formats=list(formats),
                    activation="nvfp4/mxfp8", mini_fusion=None, fusion_enabled=False)
    if kind == "int8":
        expected.update(kv="int8_full_bf16_sliding", kv_scale="fp32_per_token_head")
    elif kind == "control":
        expected.update(kv="bfloat16")
    else:
        raise ValueError("Unknown Mini KV build")
    if (record.get("vllm", "").split("+")[0] != runtime()["vllm"]
            or "dspark_fusion" in record or ("kv_scale" in record) != (kind == "int8")
            or any(k not in record or record[k] != v for k, v in expected.items())):
        raise ValueError("Wrong Mini KV site, worker, passes or precision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path)
    parser.add_argument("phase", choices=["4k-eager", "4k-graph", "256k"])
    parser.add_argument("--budget", type=int)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--kind", choices=["control", "int8"])
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    settings = plan(args.builds, args.phase, args.budget)
    if args.worker or args.kind or args.checkpoint:
        if not (args.worker and args.kind and args.checkpoint) or checkpoint_check(args.checkpoint):
            parser.error("Checking evidence requires --worker, --kind and a valid Mini --checkpoint")
        formats = expert_formats(read(args.checkpoint / "hf_quant_config.json"), 24)
        check_worker(read(args.worker), args.kind, settings["sites"][args.kind]["site_sha256"], formats)
        print(f"Verified {args.kind} worker identity and precision")
    else:
        print(json.dumps(settings, indent=2))
