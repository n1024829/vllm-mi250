"""Bounded offline Phase 2 long-context contracts for Mini DSpark.

This module is pure CPU and import-light: importing it never imports torch, vLLM
or transformers. It defines the profile-aware server command/environment,
deterministic prompt recipe/digest, request geometry and capacity arithmetic
contracts for 256K and the offline 1M shared candidate. None of these helpers
makes a device, capacity or performance claim.
"""

import hashlib
import json
import math
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass

from vllm_cdna2.models.inkling2_mini import mini_profiles

PROFILE_ENV = mini_profiles.PROFILE_ENV
# Kept outside the serving registry until worker admission and device qualification.
ONE_M = mini_profiles.MiniDSparkProfile(
    name="1m-shared",
    max_model_len=1048576,
    input_tokens=1047776,
    suffix_tokens=512,
    reply_tokens=256,
    in_flight_tokens=32,
    slots=2,
    tp_slots=((2, 1), (4, 2)),
    batch_tokens=4096,
    prefix_caching=True,
    allowed_tp=(2, 4),
    implicit_tp=(),
    retention_interval=16384,
    scheduler_cls=mini_profiles.SHARED_SCHEDULER,
    async_scheduling=True,
    async_depth=2,
    replay_boundary=1047776,
    caveat=(
        "The publisher limit includes 512 suffix, 256 reply and 32 in-flight positions. "
        "A full 1,048,576-token input plus a reply requires separate position-extension qualification."
    ),
)
_PROFILES = {**mini_profiles.PROFILES, ONE_M.name: ONE_M}
LONG_PROFILES = tuple(name for name, item in _PROFILES.items() if item.max_model_len > 4096)
SAMPLERS = ("greedy", "probabilistic")
MODEL_NAME = "mini-campaign"
DEFAULT_MODEL = "/model"
HOST = "127.0.0.1"
BLOCK_SIZE = mini_profiles.BLOCK_SIZE
DEFAULT_GPU_MEMORY_UTILIZATION = 0.92
READER_SUFFIX_TOKENS = 32
VOCAB_SIZE = 200058
RECIPE_KINDS = ("synthetic",)
TOKEN_ENCODING = "uint32-le"
SCHEMA_VERSION = 1

PINNED_SERVER_ENV = {
    "VLLM_CDNA2_ENABLE": "1",
    "VLLM_PLUGINS": "vllm_cdna2",
    "VLLM_USE_RUST_FRONTEND": "0",
    "VLLM_SERVER_DEV_MODE": "1",
    "HF_HUB_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_ROCM_USE_AITER": "0",
    "VLLM_CDNA2_PROFILE": "default",
}
SELECTED_ENV_KEYS = tuple(PINNED_SERVER_ENV) + (PROFILE_ENV, "VLLM_CDNA2_EVIDENCE_DIR")
FORBIDDEN_SERVER_ENV = (
    "VLLM_CDNA2_FUSION",
    "VLLM_CDNA2_DSPARK_FUSION",
    "VLLM_CDNA2_DSPARK_VARIANT",
    "VLLM_CDNA2_MINI_WIDTH",
    "VLLM_CDNA2_MINI_KV_DSPARK",
    "VLLM_CDNA2_MINI_INT8_KV",
    "VLLM_CDNA2_CONV_TAIL",
    "VLLM_CDNA2_MINI_SNAPSHOT",
    "VLLM_BATCH_INVARIANT",
    "VLLM_CDNA2_TRAFFIC",
    "VLLM_CDNA2_SLOT_DIAGNOSTIC",
    "VLLM_CDNA2_CHUNK_DIAGNOSTIC",
    "VLLM_CDNA2_LAYER_DIAGNOSTIC",
    "VLLM_CDNA2_UNSPLIT_DIAGNOSTIC",
    "VLLM_CDNA2_TEACHER_TILE_DIAGNOSTIC",
)

# One MI250 compute die, as recorded by the Phase 1 inventory verifier. This is
# an arithmetic input only; it is not a measured free-memory reading.
VISIBLE_MEMORY_BYTES = 68_702_699_520
KV_CACHE_COUNTS = {"full": 8, "local": 40, "draft": 3, "conv": 48}
DTYPE_BYTES = {"bfloat16": 2}
CONV_WINDOW_TOKENS = 4
CAPACITY_CAUTION_CONFIGS = {
    (1048576, 2, 1): "TP2 1M×1",
    (1048576, 4, 2): "TP4 1M×2",
    (262928, 2, 2): "TP2 256K×2",
}
NO_DEVICE_CLAIM = (
    "Arithmetic contract only; no device memory, capacity, throughput, prefill "
    "or qualification result is measured or implied."
)


def _strict_int(value, name, *, minimum=1, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {name}")
    return value


def _strict_finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {name}")
    return value


def _long_profile(value):
    profile = _profile(value)
    if profile.max_model_len <= 4096:
        raise ValueError("Expected an explicit long-context Mini DSpark profile")
    if profile.name not in LONG_PROFILES:
        raise ValueError("Unsupported long-context Mini DSpark profile")
    return profile


def _profile(value):
    if isinstance(value, mini_profiles.MiniDSparkProfile):
        profile = value
        if _PROFILES.get(profile.name) is not profile:
            raise ValueError("Expected a registered Mini DSpark profile")
        return profile
    if not isinstance(value, str):
        raise ValueError("Expected a Mini DSpark profile name")
    try:
        return _PROFILES[value]
    except KeyError:
        raise ValueError(f"Unknown Mini DSpark profile: {value!r}") from None


def memory_utilization(profile):
    """Profile memory utilization, or the pinned vLLM default when unset."""
    value = profile.gpu_memory_utilization
    return DEFAULT_GPU_MEMORY_UTILIZATION if value is None else value


def capture_request_sizes(profile, tp):
    """Decode-only FULL graph capture widths up to the advertised slot count."""
    profile = _long_profile(profile)
    _strict_int(tp, "tp")
    if tp not in profile.allowed_tp:
        raise ValueError(f"TP{tp} is not admitted by profile {profile.name}")
    return list(range(1, profile.slots_for(tp) + 1))


def _validate_command_inputs(profile_name, tp, sampler, port, model):
    profile = _long_profile(profile_name)
    _strict_int(tp, "tp")
    if tp not in profile.allowed_tp:
        raise ValueError(f"TP{tp} is not admitted by profile {profile.name}")
    if not isinstance(sampler, str) or sampler not in SAMPLERS:
        raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
    if profile.probabilistic_only and sampler != "probabilistic":
        raise ValueError(f"Profile {profile.name} requires probabilistic sampling")
    _validate_endpoint(port, model)
    return profile


def _validate_endpoint(port, model):
    _strict_int(port, "port", minimum=1024, maximum=65535)
    if not isinstance(model, str) or not model or model.strip() != model:
        raise ValueError("Invalid Mini model path")


def serve_command(profile_name, tp, sampler, port, *, model=DEFAULT_MODEL):
    """Build the exact ``vllm serve`` argv for one explicit long profile."""
    profile = _validate_command_inputs(profile_name, tp, sampler, port, model)
    command = _base_command(profile, tp, port, model, image_limit=0)
    command.extend(
        [
            "--speculative-config",
            json.dumps(
                {
                    "method": "dspark",
                    "model": model,
                    "num_speculative_tokens": 7,
                    "draft_sample_method": sampler,
                    "rejection_sample_method": "standard",
                    "use_local_argmax_reduction": False,
                    "kv_cache_dtype": "bfloat16",
                    "attention_backend": "TRITON_ATTN",
                },
                separators=(",", ":"),
            ),
        ]
    )
    if profile.scheduler_cls is not None:
        command.extend(["--scheduler-cls", profile.scheduler_cls])
    return command


IMAGE_ADMISSION = "vllm_cdna2.models.inkling2_mini.image_admission.ImageChatAdmission"


def image_target_contract(port, *, model=DEFAULT_MODEL, base_env=None, evidence_dir=None):
    """Build the isolated TP1 one-still control for 256K chat qualification."""
    profile = _long_profile("256k-chat")
    _validate_endpoint(port, model)
    env = serve_env(profile.name, base_env, evidence_dir=evidence_dir)
    env["VLLM_MAX_IMAGE_PIXELS"] = "409600"
    command = _base_command(profile, 1, port, model, image_limit=dict(count=1, width=640, height=640))
    command.extend(["--mm-processor-cache-gb", "0", "--middleware", IMAGE_ADMISSION])
    return {"command": command, "env": env}


def _base_command(profile, tp, port, model, *, image_limit):
    slots = profile.slots_for(tp)
    capture = capture_request_sizes(profile, tp)
    long_prefill = profile.long_prefill_threshold or 0
    return [
        "vllm",
        "serve",
        model,
        "--served-model-name",
        MODEL_NAME,
        "--host",
        HOST,
        "--port",
        str(port),
        "--tokenizer-mode",
        "inkling",
        "--reasoning-parser",
        "inkling",
        "--tool-call-parser",
        "inkling",
        "--enable-auto-tool-choice",
        "--model-impl",
        "vllm",
        "--load-format",
        "safetensors",
        "--distributed-executor-backend",
        "mp",
        "--tensor-parallel-size",
        str(tp),
        "--disable-custom-all-reduce",
        "--limit-mm-per-prompt",
        json.dumps({"image": image_limit}, separators=(",", ":")),
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--block-size",
        str(BLOCK_SIZE),
        "--max-model-len",
        str(profile.max_model_len),
        "--max-num-batched-tokens",
        str(profile.batch_tokens),
        "--max-num-seqs",
        str(slots),
        "--gpu-memory-utilization",
        str(memory_utilization(profile)),
        "--long-prefill-token-threshold",
        str(long_prefill),
        "--no-long-prefill-token-threshold-adaptive",
        "--async-scheduling",
        "--async-scheduling-depth",
        str(profile.async_depth),
        "--enable-chunked-prefill",
        "--enable-hybrid-kv-cache-manager",
        "--disable-extensible-kv-cache",
        "--enable-prefix-caching",
        "--prefix-cache-retention-interval",
        str(profile.retention_interval),
        "--enable-prompt-tokens-details",
        "--generation-config",
        "vllm",
        "--override-generation-config",
        json.dumps({"temperature": 1.0, "top_p": 1.0, "top_k": -1}, separators=(",", ":")),
        "--cudagraph-metrics",
        "--compilation-config",
        json.dumps(
            {
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "decode_cudagraph_capture_request_sizes": capture,
                "prefill_cudagraph_capture_token_sizes": [],
            },
            separators=(",", ":"),
        ),
    ]


def serve_env(profile_name, base=None, *, evidence_dir=None):
    """Return the deterministic server environment selection for one profile."""
    profile = _long_profile(profile_name)
    if base is None:
        env = {}
    elif isinstance(base, Mapping):
        env = dict(base)
    else:
        raise ValueError("Expected an environment mapping")
    env.update(PINNED_SERVER_ENV)
    env[PROFILE_ENV] = profile.name
    if evidence_dir is not None:
        if not isinstance(evidence_dir, (str, os.PathLike)):
            raise ValueError("Invalid evidence directory")
        value = os.fspath(evidence_dir)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Invalid evidence directory")
        env["VLLM_CDNA2_EVIDENCE_DIR"] = value
    for key in FORBIDDEN_SERVER_ENV:
        env.pop(key, None)
    return env


def serve_contract(profile_name, tp, sampler, port, *, model=DEFAULT_MODEL, base_env=None, evidence_dir=None):
    """Build the exact command/environment pair for one profile contract."""
    command = serve_command(profile_name, tp, sampler, port, model=model)
    env = serve_env(profile_name, base_env, evidence_dir=evidence_dir)
    return {"command": command, "env": env}


def _command_flag(command, name):
    if type(command) is not list or not command or any(not isinstance(part, str) for part in command):
        raise ValueError("Malformed server command")
    if command.count(name) != 1:
        raise ValueError(f"Expected exactly one {name} flag")
    index = command.index(name)
    if index + 1 >= len(command) or command[index + 1].startswith("--"):
        raise ValueError(f"Missing value for {name}")
    return command[index + 1]


def _validate_selected_env(env, profile, *, evidence_dir=None):
    if not isinstance(env, Mapping):
        raise ValueError("Expected a server environment mapping")
    for key, value in PINNED_SERVER_ENV.items():
        if env.get(key) != value:
            raise ValueError(f"Server environment is not pinned: {key}")
    if env.get(PROFILE_ENV) != profile.name:
        raise ValueError(f"Server environment {PROFILE_ENV} mismatch")
    for key in FORBIDDEN_SERVER_ENV:
        if env.get(key) is not None:
            raise ValueError(f"Forbidden server override set: {key}")
    recorded = env.get("VLLM_CDNA2_EVIDENCE_DIR")
    if recorded is not None and (not isinstance(recorded, str) or not recorded.strip()):
        raise ValueError("Invalid server evidence directory")
    if evidence_dir is not None and recorded != os.fspath(evidence_dir):
        raise ValueError("Server evidence directory mismatch")


def server_config_record(profile_name, tp, sampler, port, *, model=DEFAULT_MODEL, env=None):
    """Return the recomputed exact configuration record for one profile."""
    profile = _validate_command_inputs(profile_name, tp, sampler, port, model)
    command = serve_command(profile_name, tp, sampler, port, model=model)
    slots = profile.slots_for(tp)
    compilation = json.loads(_command_flag(command, "--compilation-config"))
    speculative = json.loads(_command_flag(command, "--speculative-config"))
    record = {
        "schema_version": SCHEMA_VERSION,
        "profile": profile.name,
        "tp": tp,
        "slots": slots,
        "sampler": sampler,
        "model": model,
        "host": HOST,
        "port": port,
        "max_model_len": profile.max_model_len,
        "input_tokens": profile.input_tokens,
        "suffix_tokens": profile.suffix_tokens,
        "reply_tokens": profile.reply_tokens,
        "in_flight_tokens": profile.in_flight_tokens,
        "batch_tokens": profile.batch_tokens,
        "prefix_cache": profile.prefix_caching,
        "retention_interval": profile.retention_interval,
        "scheduler_cls": profile.scheduler_cls,
        "async_scheduling": profile.async_scheduling,
        "async_depth": profile.async_depth,
        "long_prefill_token_threshold": profile.long_prefill_threshold or 0,
        "long_prefill_token_threshold_adaptive": False,
        "gpu_memory_utilization": memory_utilization(profile),
        "kv_cache_dtype": "bfloat16",
        "block_size": BLOCK_SIZE,
        "chunked_prefill": True,
        "hybrid_kv_cache": True,
        "disable_custom_all_reduce": True,
        "mode": compilation["mode"],
        "cudagraph_mode": compilation["cudagraph_mode"],
        "prefill_cudagraph_capture_token_sizes": compilation["prefill_cudagraph_capture_token_sizes"],
        "decode_cudagraph_capture_request_sizes": compilation["decode_cudagraph_capture_request_sizes"],
        "speculative": speculative,
    }
    if env is not None:
        _validate_selected_env(env, profile)
        record["env"] = {key: env.get(key) for key in SELECTED_ENV_KEYS}
        record["forbidden_env"] = {key: env.get(key) for key in FORBIDDEN_SERVER_ENV}
    return record


def validate_serve_contract(
    command,
    env,
    *,
    profile_name=None,
    tp=None,
    sampler=None,
    port=None,
    model=DEFAULT_MODEL,
    evidence_dir=None,
):
    """Recompute and validate an exact long-context command/environment pair."""
    if not isinstance(env, Mapping):
        raise ValueError("Expected a server environment mapping")
    if profile_name is None:
        profile_name = env.get(PROFILE_ENV)
        if not isinstance(profile_name, str) or not profile_name:
            raise ValueError(f"Missing {PROFILE_ENV} selection")
    if tp is None:
        value = _command_flag(command, "--tensor-parallel-size")
        try:
            tp = int(value)
        except ValueError as exc:
            raise ValueError("Invalid tensor parallel size") from exc
    if port is None:
        value = _command_flag(command, "--port")
        try:
            port = int(value)
        except ValueError as exc:
            raise ValueError("Invalid server port") from exc
    if sampler is None:
        try:
            speculative = json.loads(_command_flag(command, "--speculative-config"))
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError("Malformed speculative configuration") from exc
        if not isinstance(speculative, dict):
            raise ValueError("Malformed speculative configuration")
        sampler = speculative.get("draft_sample_method")
    profile = _validate_command_inputs(profile_name, tp, sampler, port, model)
    expected = serve_command(profile.name, tp, sampler, port, model=model)
    if list(command) != expected:
        raise ValueError("Server command differs from the pinned long-context contract")
    _validate_selected_env(env, profile, evidence_dir=evidence_dir)
    return server_config_record(profile.name, tp, sampler, port, model=model, env=env)


# Deterministic prompt recipes. Only the compact recipe and stream SHA-256 are
# recorded; full token arrays stay transient and are never saved as evidence.


def _normalize_markers(markers, length):
    if markers is None:
        return ()
    if not isinstance(markers, (tuple, list)):
        raise ValueError("Invalid recipe markers")
    normalized = []
    seen = set()
    for marker in markers:
        if not isinstance(marker, (tuple, list)) or len(marker) != 2:
            raise ValueError("Invalid recipe marker")
        position, token = marker
        _strict_int(position, "marker position", minimum=0, maximum=length - 1)
        _strict_int(token, "marker token", minimum=0, maximum=VOCAB_SIZE - 1)
        if position in seen:
            raise ValueError("Duplicate recipe marker position")
        seen.add(position)
        normalized.append((position, token))
    return tuple(sorted(normalized))


@dataclass(frozen=True)
class PromptRecipe:
    """Compact deterministic prompt specification for long-context requests."""

    seed: int
    length: int
    kind: str = "synthetic"
    markers: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        _strict_int(self.seed, "seed", minimum=0, maximum=2**31 - 1)
        _strict_int(self.length, "length", minimum=1, maximum=mini_profiles.POSITION_LIMIT)
        if not isinstance(self.kind, str) or self.kind not in RECIPE_KINDS:
            raise ValueError(f"Unknown prompt recipe kind: {self.kind!r}")
        object.__setattr__(self, "markers", _normalize_markers(self.markers, self.length))

    @property
    def prompt_tokens(self):
        return self.length

    def summary(self):
        return {
            "seed": self.seed,
            "length": self.length,
            "kind": self.kind,
            "markers": [[position, token] for position, token in self.markers],
        }


def recipe_from_summary(summary):
    if not isinstance(summary, Mapping):
        raise ValueError("Malformed prompt recipe")
    markers = summary.get("markers", ())
    if isinstance(markers, list):
        markers = [tuple(marker) if isinstance(marker, list) else marker for marker in markers]
    return PromptRecipe(
        seed=summary.get("seed"),
        length=summary.get("length"),
        kind=summary.get("kind", "synthetic"),
        markers=markers,
    )


def _recipe(recipe):
    if not isinstance(recipe, PromptRecipe):
        raise ValueError("Expected a PromptRecipe")
    return recipe


def iter_recipe_tokens(recipe):
    """Yield the exact deterministic token stream without storing a list."""
    recipe = _recipe(recipe)
    state = recipe.seed
    markers = recipe.markers
    marker_index = 0
    marker_count = len(markers)
    for position in range(recipe.length):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        token = 100 + state % 199000
        if marker_index < marker_count and markers[marker_index][0] == position:
            token = markers[marker_index][1]
            marker_index += 1
        yield token


def recipe_tokens(recipe):
    """Materialize the prompt only when a caller must send it in a request body."""
    return list(iter_recipe_tokens(recipe))


def recipe_digest(recipe, *, chunk_tokens=16384):
    """Incremental SHA-256 over 4-byte little-endian uint32 token IDs."""
    recipe = _recipe(recipe)
    _strict_int(chunk_tokens, "chunk_tokens")
    digest = hashlib.sha256()
    buffer = bytearray()
    limit = chunk_tokens * 4
    for token in iter_recipe_tokens(recipe):
        buffer.extend(struct.pack("<I", token))
        if len(buffer) >= limit:
            digest.update(buffer)
            buffer.clear()
    if buffer:
        digest.update(buffer)
    return digest.hexdigest()


def recipe_summary(recipe):
    recipe = _recipe(recipe)
    return {
        **recipe.summary(),
        "token_encoding": TOKEN_ENCODING,
        "prompt_sha256": recipe_digest(recipe),
    }


def request_summary(
    recipe,
    *,
    cap,
    start,
    first,
    last,
    end,
    output_tokens,
    finish_reason=None,
    status="complete",
):
    """Record only recipe/digest/counts/timings; never prompt or output arrays."""
    recipe = _recipe(recipe)
    _strict_int(cap, "cap")
    _strict_int(output_tokens, "output_tokens", minimum=0, maximum=cap)
    for name, value in (("start", start), ("first", first), ("last", last), ("end", end)):
        _strict_finite(value, name)
    if not start <= first <= last <= end:
        raise ValueError("Invalid request timings")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ValueError("Invalid finish reason")
    if not isinstance(status, str) or not status:
        raise ValueError("Invalid request status")
    decode_seconds = last - first
    return {
        "recipe": recipe.summary(),
        "prompt_tokens": recipe.length,
        "prompt_sha256": recipe_digest(recipe),
        "cap": cap,
        "completion_tokens": output_tokens,
        "finish_reason": finish_reason,
        "status": status,
        "timings": {
            "start": start,
            "first": first,
            "last": last,
            "end": end,
            "ttft_s": first - start,
            "decode_s": decode_seconds,
            "elapsed_s": end - start,
            "decode_tps": (
                (output_tokens - 1) / decode_seconds if output_tokens > 1 and decode_seconds > 0 else None
            ),
        },
    }


# Request geometry. Long profiles reserve suffix, reply and in-flight positions
# inside max_model_len.


def prompt_limit(profile_name, role="producer"):
    profile = _long_profile(profile_name)
    if role == "producer":
        return profile.input_tokens + profile.suffix_tokens
    if role == "reader":
        return profile.input_tokens + READER_SUFFIX_TOKENS
    raise ValueError(f"Unknown prompt role: {role!r}")


def _geometry_error(profile, message):
    if profile.caveat:
        raise ValueError(f"{message}. {profile.caveat}")
    raise ValueError(message)


def validate_image_prompt(prompt_ids, *, width, height, suffix_tokens, reply_tokens):
    """Check expanded Inkling2 IDs before sending one still in a 256K chat.

    The caller renders the history and its continuation with the locked
    tokenizer. Only the continuation can spend the suffix reserve.
    """
    _strict_int(width, "width", maximum=640)
    _strict_int(height, "height", maximum=640)
    _strict_int(suffix_tokens, "suffix_tokens", minimum=0)
    _strict_int(reply_tokens, "reply_tokens")
    geometry = validate_request_geometry(
        "256k-chat",
        input_tokens=len(prompt_ids) - suffix_tokens,
        suffix_tokens=suffix_tokens,
        reply_tokens=reply_tokens,
        role="producer",
    )
    marker, pad = 200005, 200054
    patches = ((width + 39) // 40) * ((height + 39) // 40)
    if prompt_ids.count(marker) != 1 or prompt_ids.count(pad) != patches:
        raise ValueError("Expected one image with the exact Mini patch count")
    offset = prompt_ids.index(marker)
    end = offset + 1 + patches
    if end > geometry["input_tokens"] or any(token != pad for token in prompt_ids[offset + 1 : end]):
        raise ValueError("Expected a contiguous image span inside the history")
    return dict(
        geometry,
        image_offset=offset,
        image_tokens=1 + patches,
        text_tokens=geometry["input_tokens"] - 1 - patches,
    )


def validate_request_geometry(
    profile_name,
    *,
    prompt_tokens=None,
    input_tokens=None,
    suffix_tokens=None,
    reply_tokens=0,
    in_flight_tokens=None,
    role=None,
):
    """Enforce profile input/suffix/reply/in-flight and max-position limits."""
    profile = _long_profile(profile_name)
    if role is not None and role not in ("producer", "reader"):
        raise ValueError(f"Unknown prompt role: {role!r}")
    if prompt_tokens is not None:
        if input_tokens is not None or suffix_tokens is not None:
            raise ValueError("Specify prompt_tokens or input_tokens/suffix_tokens, not both")
        _strict_int(prompt_tokens, "prompt_tokens")
        input_component = prompt_tokens
        suffix_component = 0
    else:
        if input_tokens is None:
            raise ValueError("Missing input_tokens or prompt_tokens")
        _strict_int(input_tokens, "input_tokens", minimum=0)
        if suffix_tokens is None:
            suffix_component = 0
        else:
            _strict_int(suffix_tokens, "suffix_tokens", minimum=0)
            suffix_component = suffix_tokens
        input_component = input_tokens
        prompt_tokens = input_tokens + suffix_tokens
        if prompt_tokens < 1:
            raise ValueError("Missing prompt tokens")
        if input_tokens > profile.input_tokens:
            _geometry_error(
                profile,
                f"Request input tokens {input_tokens} exceed {profile.name} limit {profile.input_tokens}",
            )
        if suffix_tokens is not None and suffix_component > profile.suffix_tokens:
            _geometry_error(
                profile,
                f"Request suffix tokens {suffix_component} exceed {profile.name} limit "
                f"{profile.suffix_tokens}",
            )
    _strict_int(prompt_tokens, "prompt_tokens")
    _strict_int(reply_tokens, "reply_tokens", minimum=0)
    maximum = profile.input_tokens + profile.suffix_tokens
    if role == "reader":
        maximum = profile.input_tokens + READER_SUFFIX_TOKENS
    elif role == "producer":
        maximum = profile.input_tokens + profile.suffix_tokens
    if prompt_tokens > maximum:
        _geometry_error(
            profile,
            f"Request prompt {prompt_tokens} exceeds {profile.name} {role or 'producer'} limit {maximum}",
        )
    if reply_tokens > profile.reply_tokens:
        _geometry_error(
            profile,
            f"Request reply {reply_tokens} exceeds {profile.name} limit {profile.reply_tokens}",
        )
    if in_flight_tokens is None:
        effective_in_flight = profile.in_flight_tokens
    else:
        _strict_int(in_flight_tokens, "in_flight_tokens", minimum=0)
        if in_flight_tokens > profile.in_flight_tokens:
            _geometry_error(
                profile,
                f"Request in-flight tokens {in_flight_tokens} exceed {profile.name} limit "
                f"{profile.in_flight_tokens}",
            )
        effective_in_flight = in_flight_tokens
    total = prompt_tokens + reply_tokens + effective_in_flight
    if total > profile.max_model_len:
        _geometry_error(
            profile,
            f"Request total {total} exceeds {profile.name} max_model_len {profile.max_model_len}",
        )
    return {
        "profile": profile.name,
        "role": role,
        "input_tokens": input_component,
        "suffix_tokens": suffix_component,
        "prompt_tokens": prompt_tokens,
        "prompt_limit": maximum,
        "reply_tokens": reply_tokens,
        "in_flight_tokens": effective_in_flight,
        "total_tokens": total,
        "max_model_len": profile.max_model_len,
    }


# Capacity arithmetic. The attention estimate deliberately treats full, local
# and draft attention caches as full-history upper bounds; conv pages are small
# fixed-window caches. This is arithmetic, not a device capacity claim.


def kv_layout_geometry(tp):
    """Per-rank BF16 page/block/token geometry from the verified TP layout."""
    _strict_int(tp, "tp")
    if tp not in mini_profiles.ALLOWED_TP:
        raise ValueError(f"Unsupported Mini DSpark TP{tp}")
    return _page_geometry(tp)


def _page_geometry(tp):
    from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint

    layout = joint.bf16_page_geometry(tp)
    result = {}
    for kind in ("full", "local", "draft", "conv"):
        dtype, shape = layout[kind]
        if dtype not in DTYPE_BYTES or not isinstance(shape, tuple) or len(shape) != 3:
            raise ValueError("Unexpected Mini KV cache layout")
        heads, tokens_per_block, cells = shape
        page_bytes = heads * tokens_per_block * cells * DTYPE_BYTES[dtype]
        bytes_per_token = heads * cells * DTYPE_BYTES[dtype]
        result[kind] = {
            "dtype": dtype,
            "shape": list(shape),
            "page_bytes": page_bytes,
            "block_tokens": tokens_per_block,
            "bytes_per_token": bytes_per_token,
            "count": KV_CACHE_COUNTS[kind],
        }
    return result


def kv_capacity(
    profile_name,
    tp,
    *,
    slots=None,
    tokens=None,
    visible_bytes=VISIBLE_MEMORY_BYTES,
    utilization=None,
):
    """Return pure per-rank/token/slot KV byte arithmetic and cautions."""
    profile = _profile(profile_name)
    if profile.max_model_len <= 4096:
        raise ValueError("Expected a long-context Mini DSpark profile")
    _strict_int(tp, "tp")
    if tp not in profile.allowed_tp:
        raise ValueError(f"TP{tp} is not admitted by profile {profile.name}")
    advertised = profile.slots_for(tp)
    if slots is None:
        slots = advertised
    else:
        _strict_int(slots, "slots", maximum=advertised)
    if tokens is None:
        tokens = profile.max_model_len
    else:
        _strict_int(tokens, "tokens", maximum=profile.max_model_len)
    _strict_int(visible_bytes, "visible_bytes")
    if utilization is None:
        utilization = memory_utilization(profile)
    if type(utilization) not in (int, float) or not math.isfinite(utilization):
        raise ValueError("Invalid utilization")
    if not 0 < utilization <= 1:
        raise ValueError("Invalid utilization")

    geometry = _page_geometry(tp) if profile is ONE_M else kv_layout_geometry(tp)
    for kind, count in KV_CACHE_COUNTS.items():
        if geometry[kind]["count"] != count:
            raise ValueError("Unexpected Mini KV cache counts")

    attention_bytes_per_token = sum(
        geometry[kind]["count"] * geometry[kind]["bytes_per_token"] for kind in ("full", "local", "draft")
    )
    conv = geometry["conv"]
    conv_blocks_per_slot = max(1, math.ceil(CONV_WINDOW_TOKENS / conv["block_tokens"]))
    conv_bytes_per_slot = conv["count"] * conv["page_bytes"] * conv_blocks_per_slot
    slot_bytes = attention_bytes_per_token * tokens + conv_bytes_per_slot
    total_bytes = slot_bytes * slots
    budget_bytes = int(visible_bytes * utilization)
    headroom_bytes = budget_bytes - total_bytes
    fits = total_bytes <= budget_bytes
    percent = 100.0 * total_bytes / budget_bytes if budget_bytes > 0 else None

    cautions = [
        "Conservative arithmetic upper bound: full=8, local=40 and draft=3 "
        "attention caches are all counted as full-history per slot; sliding-window "
        "local/draft reuse, prefix-cache retention, weights, workspaces, graph "
        "buffers, allocator overhead and eviction behavior are not credited.",
        NO_DEVICE_CLAIM,
    ]
    label = CAPACITY_CAUTION_CONFIGS.get((profile.max_model_len, tp, slots))
    if label is not None:
        if fits:
            detail = (
                f"estimated KV {total_bytes} bytes uses the {utilization:.2%} "
                f"visible-memory budget {budget_bytes} bytes leaving {headroom_bytes} "
                "bytes headroom"
            )
        else:
            detail = (
                f"estimated KV {total_bytes} bytes exceeds the {utilization:.2%} "
                f"visible-memory budget {budget_bytes} bytes by {-headroom_bytes} bytes"
            )
        cautions.append(
            f"{label} arithmetic caution ({profile.name}): {detail} on each TP{tp} "
            "rank; device capacity and sliding-window behavior remain unmeasured."
        )
    elif not fits:
        cautions.append(
            f"Estimated KV {total_bytes} bytes exceeds the {utilization:.2%} "
            f"visible-memory budget {budget_bytes} bytes on each TP{tp} rank."
        )
    elif fits and total_bytes * 4 > budget_bytes * 3:
        cautions.append(
            f"Estimated KV uses {percent:.1f}% of the {utilization:.2%} "
            f"visible-memory budget before weights and workspace overhead."
        )
    return {
        "profile": profile.name,
        "tp": tp,
        "slots": slots,
        "tokens_per_slot": tokens,
        "visible_bytes": visible_bytes,
        "utilization": utilization,
        "kv_budget_bytes": budget_bytes,
        "layout": geometry,
        "attention_bytes_per_token": attention_bytes_per_token,
        "conv_bytes_per_slot": conv_bytes_per_slot,
        "slot_bytes": slot_bytes,
        "total_bytes": total_bytes,
        "headroom_bytes": headroom_bytes,
        "fits_budget": fits,
        "budget_percent": percent,
        "cautions": cautions,
        "device_claim": False,
    }


def capacity_cautions(profile_name, tp, **kwargs):
    return list(kv_capacity(profile_name, tp, **kwargs)["cautions"])
