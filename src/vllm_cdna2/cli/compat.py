"""CPU-only checks against a vLLM source tree. Never imports the candidate."""

import argparse
import ast
import json
import re
import urllib.request
from collections import Counter
from functools import cache
from pathlib import Path

from vllm_cdna2.catalog import git_blob_id, models
from vllm_cdna2.io import digest, sha
from vllm_cdna2.models.ergo.ergo_dspark import check_registry
from vllm_cdna2.models.inkling2.precision import expert_formats
from vllm_cdna2.plugin import TARGETS
from vllm_cdna2.runtime import runtime
from vllm_cdna2.serve import serve_command


def source_identity(upstream):
    tree = {p.relative_to(upstream).as_posix(): sha(p) for p in (upstream / "vllm").rglob("*.py")}
    if not tree:
        raise ValueError(f"No vLLM Python sources in {upstream}")
    return len(tree), digest(tree)


def check_release(upstream):
    lock = runtime()
    count, fingerprint = source_identity(upstream)
    if fingerprint != lock["vllm_python_sha256"]:
        raise ValueError(
            f"Expected exact vLLM {lock['vllm']} Python sources at {lock['vllm_commit']}. "
            "Use --drift only to inspect a different release."
        )
    print(f"Verified {count} Python files for vLLM {lock['vllm']} ({lock['vllm_commit']}).")
    return fingerprint


def source_reader(upstream, errors):
    @cache
    def source(module):
        path = upstream.joinpath(*module.split("."))
        file = path.with_suffix(".py") if not path.is_dir() else path / "__init__.py"
        if not file.is_file():
            errors.append(f"Missing module {module}")
            return ""
        return file.read_text(encoding="utf-8")

    return source


def check_imports(source, packages, errors):
    # Include imports in lazy functions and the generated backend. Some
    # upstream packages export names lazily through module __getattr__.
    imports = set()
    for package in packages:
        if not (package / "__init__.py").is_file():
            raise ValueError(f"Missing plugin package {package}")
        for file in package.rglob("*.py"):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "vllm":
                    imports.update((node.module, alias.name) for alias in node.names)
    for module, symbol in sorted(imports):
        exports = source(module)
        for submodule in re.findall(r"^from \.(\w+) import \*", exports, re.MULTILINE):
            exports += "\n" + source(f"{module}.{submodule}")
        if not re.search(rf"\b{re.escape(symbol)}\b", exports):
            errors.append(f"Review {module}.{symbol}")
    return len(imports)


# Nano also consumes metadata by attribute, including dynamically selected
# speculative/non-speculative fields. Import checks alone cannot cover these.
NANO_FIELDS = {
    ("vllm.v1.attention.backend", "CommonAttentionMetadata"): (
        "num_actual_tokens",
        "num_reqs",
        "query_start_loc",
        "seq_lens",
        "slot_mapping",
        "block_table_tensor",
        "max_seq_len",
    ),
    ("vllm.v1.attention.backends.gdn_attn", "GDNAttentionMetadata"): (
        "has_initial_state",
        "num_accepted_tokens",
        "spec_state_indices_tensor",
        "non_spec_state_indices_tensor",
        "spec_query_start_loc",
        "non_spec_query_start_loc",
        "spec_token_indx",
        "non_spec_token_indx",
    ),
    ("vllm.v1.kv_cache_interface", "AttentionSpec"): ("state_content_bytes", "max_tp_shards"),
}


def check_nano(upstream, package):
    errors = []
    source = source_reader(upstream, errors)
    count = check_imports(source, [package], errors)
    if not count or not (package / "integration.py").is_file():
        raise ValueError(f"Missing Nano bindings in {package}")
    for (module, name), fields in NANO_FIELDS.items():
        declared = {
            item.target.id
            for cls in ast.parse(source(module)).body
            if isinstance(cls, ast.ClassDef) and cls.name == name
            for item in cls.body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
        }
        errors.extend(f"Review {module}.{name}.{field}" for field in fields if field not in declared)
    if errors:
        raise ValueError("\n".join(sorted(set(errors))))
    print(
        f"Nano static check passed for {count} vLLM imports and {sum(map(len, NANO_FIELDS.values()))} cache fields."
    )
    return count


def speculative_metrics_module(upstream, *, drift):
    """Recognize the upstream move only for unqualified candidate inspections."""
    if (
        drift
        and not (upstream / "vllm/v1/spec_decode/metrics.py").exists()
        and (upstream / "vllm/v1/metrics/spec_decode.py").is_file()
    ):
        print("Review speculative metrics relocation to vllm.v1.metrics.spec_decode.")
        return "vllm.v1.metrics.spec_decode"
    return "vllm.v1.spec_decode.metrics"


def check_source(upstream, site=None, *, drift=False):
    if not drift:
        fingerprint = check_release(upstream)
    else:
        count, fingerprint = source_identity(upstream)
        print(f"Unqualified candidate ({count} Python files), vllm_python_sha256={fingerprint}")
    site = Path(__file__).resolve().parents[1]
    errors = []
    source = source_reader(upstream, errors)
    imports = check_imports(source, [site], errors)

    required = {
        "vllm.models.inkling2.speculator": ("model.attach_target(", "self.model.compute_f_rnn("),
        "vllm.config.speculative": (
            "Inkling2DSparkConfig.from_target(hf_config)",
            "config_cls.apply_options(self)",
        ),
        "vllm.v1.worker.gpu.spec_decode.dspark.utils": (
            "get_draft_quant_config(vllm_config)",
            "share_target_lm_head(",
        ),
        "vllm.v1.attention.backends.triton_attn": (
            "def supports_non_causal(",
            "def do_kv_cache_update(",
            "kv_cache.transpose(1, 2).split(self.head_size, dim=-1)",
        ),
        "vllm.model_executor.model_loader.default_loader": ("if allow_patterns_overrides is not None:",),
        "vllm.v1.worker.gpu.spec_decode.speculator_config": ("def register_speculative_method(",),
        "vllm.models.inkling2.speculator_config": ("class Inkling2DSparkSpeculatorConfig",),
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator": ("def load_draft_model(",),
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator": (
            "self._score_candidates(",
            "return self.model.model.candidate_selector(",
        ),
        "vllm.model_executor.models.qwen3_dflash2": ("self.candidate_logits_processor.get_top_k_tokens(",),
        "vllm.model_executor.layers.logits_processor": (
            "self._mask_outside_vocab(logits, lm_head)",
            "cutoff = self.org_vocab_size -",
        ),
        speculative_metrics_module(upstream, drift=drift): (
            "spec_decode_num_verified_tokens",
            "spec_decode_num_drafts",
        ),
        "vllm.v1.metrics.loggers": ("request_prefill_time_seconds", "request_decode_time_seconds"),
        "vllm.v1.worker.gpu.model_runner": (
            "batch_desc.cg_mode == CUDAGraphMode.FULL",
            "run_fullgraph(batch_desc)",
        ),
        "vllm.v1.worker.gpu.cudagraph_utils": ("runtime_mode=str(batch_desc.cg_mode)",),
        "vllm.entrypoints.common.cli_args": ("def make_arg_parser(", "def validate_parsed_serve_args("),
        "vllm.config.model": ("quantization_methods + overrides", "method.override_quantization_method("),
        "vllm.plugins": ("vllm.general_plugins", "def load_general_plugins("),
        "vllm.v1.worker.worker_base": ("load_general_plugins()",),
        "vllm.distributed.kv_transfer.kv_connector.factory": (
            "MooncakeConnector",
            "MooncakeStoreConnector",
            "MultiConnector",
            "def register_connector(",
            "def get_connector_class(",
        ),
        "vllm.distributed.kv_transfer.kv_connector.utils": (
            "class CircuitBreaker",
            "def clip_ssm_state_blocks(",
        ),
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector": (
            "class MooncakeConnector(",
            "SupportsHMA",
            "def _truncate_mamba_request_for_prefill",
            "def request_finished_all_groups",
            "def get_required_kvcache_layout",
            "bootstrap_server_address",
            "kv_lease_duration",
            "projects_draft_context_kv",
            "requires_draft_context_kv",
        ),
        "vllm.v1.worker.gpu.spec_decode.dflash.config": (
            "class DFlashSpeculatorConfig",
            "projects_context_kv = True",
        ),
        "vllm.v1.worker.gpu.spec_decode.dspark.config": ("class DSparkSpeculatorConfig",),
        "vllm.distributed.kv_transfer.kv_connector.v1.multi_connector": (
            "class MultiConnector(",
            "def all_children_support_hma",
            "def supports_lookahead_block_hashes",
            "def request_finished_all_groups",
            "def _get_connector_classes_and_configs",
            "**ktc, engine_id=engine_id",
        ),
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector": (
            "class MooncakeStoreConnector(",
            "def build_kv_connector_stats",
            "def build_prom_metrics",
            "def reset_cache(",
            "def request_finished_all_groups(",
            "reuse_pd_transfer_engine",
            "def supports_sleep_mode",
        ),
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker": (
            "def _resolve_cache_prefix(",
            "def get_kv_connector_stats",
            "MooncakeStoreConnectorStats",
            "class LookupKeyClient",
            "lookup_timeout_s",
            "LOOKUP_BREAKER_FAILURE_THRESHOLD",
            "LOOKUP_BREAKER_COOLDOWN_S",
            "reuse_pd_transfer_engine",
            "def _reused_transfer_engine",
        ),
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout": (
            "class KeyMetadata",
            "class RankLocalStoreLayout",
            "class MambaStoreLayout",
            "cache_prefix",
        ),
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.metrics": (
            "class MooncakeStoreConnectorStats",
            "class MooncakeStorePromMetrics",
        ),
        "vllm.distributed.mooncake_store": ("class MooncakeStoreConfig", "def setup_mooncake_store"),
        "vllm.utils.hashing": ("def sha256(", "def sha256_cbor("),
        "vllm.v1.core.kv_cache_utils": (
            "def hash_block_tokens(",
            "def resolve_kv_cache_block_sizes(",
        ),
        "vllm.v1.core.kv_cache_planning": (
            "def get_kv_cache_groups",
            "def unify_kv_cache_spec_page_size",
        ),
        "vllm.v1.core.single_type_kv_cache_manager": (
            "class SlidingWindowManager(",
            "class FullAttentionManager(",
            "class DFlashSlidingWindowManager(",
            "DFlashSlidingWindowManager.Params",
            "def layer_config(",
        ),
        "vllm.v1.kv_cache_interface": (
            "class KVCacheGroup",
            "class KVCacheConfig",
            "class AttentionSpec",
        ),
        "vllm.config.cache": ("prefix_caching_hash_algo", "use_replayssm"),
        "vllm.config.kv_transfer": (
            "kv_cache_access",
            "kv_load_failure_policy",
            "def _connector_roles",
        ),
        "vllm.envs": (
            "VLLM_MOONCAKE_CONNECTOR_TIMEOUT",
            "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT",
            "VLLM_MOONCAKE_BOOTSTRAP_PORT",
        ),
        "vllm.model_executor.models.registry": ("def register_model(", "def resolve_model_cls("),
        "vllm.model_executor.layers.quantization": (
            "def register_quantization_config(",
            "supported_quantization",
        ),
        "vllm.config.vllm": ("quant_config.maybe_update_config(",),
        "vllm.model_executor.layers.attention_layer_base": ("def get_kv_cache_config(",),
        "vllm.models.inkling2.configs": ("def layer_visit_ids(", "def check_loop_options("),
        "vllm.models.inkling.amd.sconv_swa_attn": ("class InklingConvState", "class InklingSconvMetadata"),
        "vllm.model_executor.layers.fused_moe.moe_align_block_size": (
            "def moe_align_block_size(",
            "ignore_invalid_experts",
            "pad_sorted_ids",
        ),
        "vllm.platforms.rocm": ("def on_gfx90a(",),
        "vllm.entrypoints.openai.completion.protocol": ("prompt_logprobs", "return_token_ids"),
    }
    for module, markers in required.items():
        for marker in markers:
            if marker not in source(module):
                errors.append(f"Review {module} for {marker}")
    registry = source("vllm.model_executor.models.registry")
    try:
        check_registry(registry, source("vllm.config.speculative"))
    except ValueError as exc:
        errors.append(str(exc))
    flags = source("vllm.engine.arg_utils") + source("vllm.entrypoints.common.cli_args")
    for profile in (
        {"mode": "eager"},
        {"prefix_cache": True},
        {"mode": "graph"},
        {"method": "dflash2", "draft": str(site.resolve())},
        {"method": "dspark", "mtp": str(site.resolve()), "mode": "decode-graph"},
    ):
        for flag in serve_command({"runtime": "plugin", **profile}):
            if flag.startswith("--"):
                name = flag.replace("--no-enable-", "--enable-").replace(
                    "--disable-extensible-", "--enable-extensible-"
                )
                if name not in flags and name[2:].replace("-", "_") not in flags:
                    errors.append(f"Review CLI option {flag}")
    if (upstream / "vllm/models/inkling2/amd").is_dir():
        print("Review upstream AMD Inkling support. Retire plugin components after matching gfx90a tests.")
    if "TODO: constrain required and named tool choices to tool calls." not in source("vllm.parser.inkling"):
        print("WARNING: Review Inkling adjust_request and rerun the live tool-choice matrix.")
    if "ErgoForCausalLM" in registry:
        print("Ergo is registered upstream. Check its platform dispatch and expert formats before reuse.")
    if "Mistral5ForCausalLM" in registry or "MistralLarge5ForCausalLM" in registry:
        print("Mistral 5 is registered upstream. Verify gfx90a dispatch separately from model registration.")
    if errors:
        raise ValueError("\n".join(sorted(set(errors))))
    print(f"Static check passed for {imports} vLLM imports, API markers and serve flags.")
    return fingerprint


def check_metadata():
    """Read the pinned Inkling precision sidecars, bounded by the asset lock."""
    for model in models().values():
        config = model.get("config", {})
        if not set(config.get("architectures", [])).intersection(TARGETS):
            continue
        asset = next(a for a in model["assets"] if a["name"] == "hf_quant_config.json")
        url = f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/{asset['name']}"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read(asset["size"] + 1)
        if len(data) != asset["size"] or git_blob_id(data) != asset["git_blob"]:
            raise ValueError(f"Precision metadata differs from the lock for {model['id']}")
        formats = expert_formats(json.loads(data), config["text_config"]["num_hidden_layers"])
        print(f"{model['id']} verified expert layers {dict(Counter(formats))}")


def registry_digest(tag):
    with urllib.request.urlopen(
        f"https://hub.docker.com/v2/repositories/vllm/vllm/tags/{tag}", timeout=30
    ) as response:
        value = json.load(response)["digest"]
    if not re.fullmatch("sha256:[0-9a-f]{64}", value):
        raise ValueError(f"Invalid registry digest for {tag}")
    return value


def check_digest():
    lock = runtime()
    tag = f"v{lock['vllm']}-rocm"
    value = registry_digest(tag)
    if lock["stock_image"].split("@")[1] != value:
        raise ValueError(f"Review changed registry digest for {tag}: {value}")
    print(f"Verified registry digest for {tag}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument(
        "--nano",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models/mistral5_nano",
        help="Nano bindings",
    )
    parser.add_argument(
        "--drift", action="store_true", help="Inspect an unpinned release without certifying it"
    )
    parser.add_argument("--registry", action="store_true")
    parser.add_argument("--metadata", action="store_true")
    args = parser.parse_args(argv)
    check_source(args.upstream, drift=args.drift)
    if args.nano:
        check_nano(args.upstream, args.nano)
    if args.registry:
        check_digest()
    if args.metadata:
        check_metadata()


if __name__ == "__main__":
    main()
