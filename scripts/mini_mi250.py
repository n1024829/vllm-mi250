"""Fail-closed MI250 Phase 1 inventory and TP2 gate with offline review.

No torch, vLLM or transformers module is imported until a device worker or
engine path actually needs it. ``--help`` and ``review`` stay pure CPU.
"""

import argparse
import concurrent.futures
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from vllm_cdna2 import catalog, runtime, telemetry
from vllm_cdna2.io import append, digest, read, rows, save, save_rows, sha

SCHEMA_VERSION = 1
GATE = "inventory"
TP_GATES = ("tp2",)
TP_SIZES = (2,)
TP_COUNT_WORDS = {2: "two"}
PINNED_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PINNED_TARGET_SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
PINNED_MTP_SHA256 = "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"
TARGET_WEIGHT = "model-00001-of-00001.safetensors"
MTP_WEIGHT = "mtp.safetensors"
EXPECTED_PARTITION = "MI250"
EXPECTED_HOSTNAME = "electra018"
EXPECTED_GPU_COUNT = 8
EXPECTED_PACKAGES = 4
EXPECTED_DIES_PER_PACKAGE = 2
GPU_IDS = tuple(range(EXPECTED_GPU_COUNT))
GPU_MASK = ",".join(str(index) for index in GPU_IDS)
GATE_GPU_COUNTS = {"inventory": 8, "tp2": 2}
ALL_PAIRS = tuple((a, b) for a in GPU_IDS for b in GPU_IDS if a < b)
XGMI_LINK_TYPE = 11
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
BDF_SEARCH = re.compile(r"([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])")
ALLOCATION_KEYS = (
    "SLURM_JOB_ID",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_NUM_NODES",
    "SLURM_NNODES",
    "SLURMD_NODENAME",
    "SLURM_GPUS_ON_NODE",
    "SLURM_JOB_GPUS",
    "SLURM_STEP_GPUS",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)
OPTIONAL_MASK_KEYS = (
    "SLURM_STEP_GPUS",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)
PROVENANCE_KEYS = {
    "head_sha": ("HEAD_SHA", HEX40),
    "source_sha256": ("SOURCE_SHA256", HEX64),
    "sif_sha256": ("SIF_SHA256", HEX64),
    "wheel_sha256": ("WHEEL_SHA256", HEX64),
}
PLACEHOLDERS = {"", "n/a", "na", "none", "null", "unknown", "-1", "0xffffffff", "0xffffffffffffffff"}
DRM_ATTRS = (
    "uevent",
    "vendor",
    "device",
    "subsystem_vendor",
    "subsystem_device",
    "class",
    "revision",
    "numa_node",
    "mem_info_vram_total",
    "mem_info_vram_used",
    "serial_number",
    "product_name",
    "product_number",
    "unique_id",
    "board_info",
    "xgmi_num_hops",
    "xgmi_physical_id",
    "xgmi_hive_id",
    "xgmi_device_id",
    "vbios_version",
)
TOOL_COMMANDS = (
    ("rocminfo", ["rocminfo"]),
    ("amd-smi-list", ["amd-smi", "list", "--json"]),
    ("amd-smi-static", ["amd-smi", "static", "--json"]),
    ("amd-smi-topology", ["amd-smi", "topology", "--json"]),
    (
        "rocm-smi",
        [
            "rocm-smi",
            "--showtopo",
            "--showtopoweight",
            "--showtopohops",
            "--showtopotype",
            "--showtopoaccess",
            "--showtoponuma",
            "--showbus",
            "--showuniqueid",
            "--showserial",
            "--shownodesbw",
        ],
    ),
    ("lspci", ["lspci", "-Dnn"]),
    ("modinfo-amdgpu", ["modinfo", "-F", "version", "amdgpu"]),
)
OPTIONAL_SOURCES = ("rocminfo", "amd-smi", "rocm-smi", "lspci")
NON_RESULTS = [
    "No model weights were loaded on GPU; no serving, correctness, capacity or performance result is implied.",
    "Inventory evidence covers one allocated eight-die MI250 node only; TP2 placement, 256K context profiles and sampler behavior remain unqualified.",
]
PACKAGE_SOURCE_PRIORITY = {
    "amd-smi:oam_id": 0,
    "sysfs:serial_number": 1,
    "amd-smi:serial": 2,
    "kfd:xgmi_bandwidth": 3,
    "amd-smi:xgmi_bandwidth": 4,
    "rocm-smi:xgmi_bandwidth": 5,
    "xgmi:bandwidth": 6,
}
BANDWIDTH_PACKAGE_SOURCES = {
    "kfd:xgmi_bandwidth",
    "amd-smi:xgmi_bandwidth",
    "rocm-smi:xgmi_bandwidth",
    "xgmi:bandwidth",
}
MAX_RAW_FILE_BYTES = 8 << 20


def gate_gpu_count(gate):
    if gate not in GATE_GPU_COUNTS:
        raise ValueError(f"Unsupported gate {gate}")
    return GATE_GPU_COUNTS[gate]


def gate_tp(gate):
    if gate not in TP_GATES:
        raise ValueError(f"Expected a TP gate, got {gate}")
    return gate_gpu_count(gate)


def parse_gpu_mask(value, count=None):
    """Parse a comma-separated ROCr/Slurm GPU mask without reordering or remapping."""
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("Malformed GPU mask")
    parts = value.split(",")
    if any(re.fullmatch(r"[0-7]", part) is None for part in parts):
        raise ValueError("Malformed GPU mask")
    ids = tuple(int(part) for part in parts)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate GPU mask entry")
    if count is not None and len(ids) != count:
        raise ValueError("Unexpected GPU count in mask")
    return ids


def allocation_environment(environment):
    """Capture allocation env, deriving the effective ROCr mask when absent."""
    env = {}
    for key in ALLOCATION_KEYS:
        if key in environment:
            env[key] = environment[key]
        elif key == "ROCR_VISIBLE_DEVICES":
            mask = environment.get("SLURM_JOB_GPUS")
            if not isinstance(mask, str) or not mask:
                raise ValueError("Missing SLURM_JOB_GPUS for effective ROCr visibility")
            env[key] = mask
    return env


def export_effective_rocr(environment, allocation):
    """Expose the validated effective ROCr mask to device child processes."""
    if "ROCR_VISIBLE_DEVICES" not in environment:
        environment["ROCR_VISIBLE_DEVICES"] = allocation["env"]["ROCR_VISIBLE_DEVICES"]


def allocation_error(environment, hostname=None, gate=GATE, *, gpus=None):
    """Return why an allocation is not the expected MI250 job for the gate."""
    if gpus is None:
        count = gate_gpu_count(gate)
    else:
        if type(gpus) is not int or gpus not in TP_SIZES:
            raise ValueError("Expected two GPUs")
        count = gpus
    host = socket.gethostname().split(".")[0] if hostname is None else hostname
    if not re.fullmatch(r"[1-9][0-9]*", str(environment.get("SLURM_JOB_ID", ""))):
        return "Expected allocated Slurm job ID"
    if environment.get("SLURM_JOB_PARTITION") != EXPECTED_PARTITION:
        return "Expected an allocated MI250 partition"
    for key in ("SLURM_JOB_NUM_NODES", "SLURM_NNODES"):
        if key in environment and environment[key] != "1":
            return "Expected one allocated node"
    if host != EXPECTED_HOSTNAME:
        return "Expected electra018 host"
    if "SLURMD_NODENAME" in environment and environment["SLURMD_NODENAME"] != EXPECTED_HOSTNAME:
        return "Expected electra018 Slurm node"
    on_node = environment.get("SLURM_GPUS_ON_NODE")
    if count == 8:
        if on_node != str(EXPECTED_GPU_COUNT):
            return f"Expected eight allocated GPUs: got {on_node!r}, expected '8'"
        job_mask = environment.get("SLURM_JOB_GPUS")
        if job_mask != GPU_MASK:
            return f"Expected unchanged eight-GPU Slurm job mask: got {job_mask!r}, expected {GPU_MASK!r}"
        for key in OPTIONAL_MASK_KEYS:
            if key in environment and environment[key] != GPU_MASK:
                return f"Ambiguous or narrowed {key} mask: got {environment[key]!r}, expected {GPU_MASK!r}"
        return None
    word = TP_COUNT_WORDS[count]
    if on_node != str(count):
        return f"Expected {word} allocated GPUs: got {on_node!r}, expected '{count}'"
    job_mask = environment.get("SLURM_JOB_GPUS")
    try:
        job_ids = parse_gpu_mask(job_mask, count)
    except ValueError:
        return (
            f"Expected {word}-GPU Slurm job mask and unchanged visibility: "
            f"got SLURM_JOB_GPUS={job_mask!r}, expected {word} unique GPU IDs in 0..7"
        )
    for key in OPTIONAL_MASK_KEYS:
        if key not in environment:
            continue
        value = environment[key]
        try:
            optional = parse_gpu_mask(value, count)
        except ValueError:
            return (
                f"Ambiguous or narrowed {key} mask: got {value!r}, "
                f"expected {job_mask!r} ({word} unique GPU IDs)"
            )
        if optional != job_ids:
            return f"Ambiguous or narrowed {key} mask: got {value!r}, expected {job_mask!r}"
    return None


def validate_allocation(environment, hostname=None, gate=GATE, *, gpus=None):
    host = socket.gethostname().split(".")[0] if hostname is None else hostname
    error = allocation_error(environment, host, gate, gpus=gpus)
    if error:
        raise ValueError(error)
    env = allocation_environment(environment)
    record = {
        "job_id": env["SLURM_JOB_ID"],
        "partition": env["SLURM_JOB_PARTITION"],
        "hostname": host,
        "env": env,
    }
    if gpus is not None:
        if type(gpus) is not int or gpus not in TP_SIZES:
            raise ValueError("Expected two GPUs")
        count = gpus
        effective_gate = f"tp{count}"
    else:
        count = gate_gpu_count(gate)
        effective_gate = gate
    if effective_gate in TP_GATES:
        mask = env["SLURM_JOB_GPUS"]
        ids = parse_gpu_mask(mask, count)
        record.update(
            gate=effective_gate,
            tp=count,
            gpu_count=count,
            gpu_mask=mask,
            gpu_ids=list(ids),
            placement=[{"rank": rank, "gpu_id": gpu_id} for rank, gpu_id in enumerate(ids)],
        )
    return record


def validate_worker_environment(environment, hostname=None, tp=4):
    """Validate one single-node torchrun rank environment within a TP allocation."""
    if type(tp) is not int or tp not in TP_SIZES:
        raise ValueError("Expected TP2")
    gate = f"tp{tp}"
    allocation = validate_allocation(environment, hostname, gate=gate)
    values = {}
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        raw = environment.get(key)
        if not isinstance(raw, str) or re.fullmatch(r"[0-9]+", raw) is None:
            raise ValueError(f"Missing or invalid {key}")
        values[key] = int(raw)
    rank = values["RANK"]
    if (
        values["LOCAL_RANK"] != rank
        or values["WORLD_SIZE"] != tp
        or values["LOCAL_WORLD_SIZE"] != tp
        or not 0 <= rank < tp
    ):
        raise ValueError("Expected one single-node local rank per assigned GPU")
    distributed = {key: environment[key] for key in values if key in environment}
    for key in ("MASTER_ADDR", "MASTER_PORT", "LOCAL_ADDR", "TORCHELASTIC_RUN_ID"):
        if key in environment:
            distributed[key] = environment[key]
    if "MASTER_ADDR" in environment and environment["MASTER_ADDR"] not in (
        "127.0.0.1",
        "localhost",
        "::1",
    ):
        raise ValueError("Expected a loopback distributed master address")
    if "MASTER_PORT" in environment and not re.fullmatch(r"[1-9][0-9]{0,4}", str(environment["MASTER_PORT"])):
        raise ValueError("Invalid distributed master port")
    if "MASTER_PORT" in environment and int(environment["MASTER_PORT"]) > 65535:
        raise ValueError("Invalid distributed master port")
    return {
        "allocation": allocation,
        "rank": rank,
        "local_rank": values["LOCAL_RANK"],
        "world_size": values["WORLD_SIZE"],
        "local_world_size": values["LOCAL_WORLD_SIZE"],
        "distributed": distributed,
    }


def validate_provenance(environment):
    provenance = {}
    for field, (key, pattern) in PROVENANCE_KEYS.items():
        value = environment.get(key, "")
        if pattern.fullmatch(value) is None:
            raise ValueError(f"Missing or invalid {key}")
        provenance[field] = value
    return provenance


def expected_build_identity(site_hash):
    return {
        "build_sha256": site_hash,
        "mini_fusion": None,
        "mini_expert_warps": 2,
        "mini_projection": "lut-32x128+lut-32x64",
        "mini_linear": read(catalog.DATA / "mini-mi210-linear.json"),
        "mini_decode_waves": 3,
    }


def device_errors(devices, torch_count=None):
    if not isinstance(devices, list):
        return "Expected an eight-device list"
    if len(devices) != EXPECTED_GPU_COUNT:
        return f"Expected {EXPECTED_GPU_COUNT} visible GPU dies, observed {len(devices)}"
    if torch_count is not None and torch_count != EXPECTED_GPU_COUNT:
        return f"Expected {EXPECTED_GPU_COUNT} visible ROCm devices, observed {torch_count}"
    indices = []
    for device in devices:
        if not isinstance(device, dict):
            return "Malformed device record"
        index = device.get("index")
        if type(index) is not int or index < 0:
            return "Malformed device index"
        indices.append(index)
        if device.get("arch") != "gfx90a" or device.get("supported") is not True:
            return "Expected supported gfx90a dies"
        size = device.get("bytes")
        if type(size) is not int or size <= 0:
            return "Expected positive visible memory"
        name = device.get("name")
        if not isinstance(name, str) or not name.strip():
            return "Missing device name"
    if len(set(indices)) != EXPECTED_GPU_COUNT or sorted(indices) != list(GPU_IDS):
        return "Expected eight unique zero-based device indices"
    return None


def validate_devices(devices, torch_count=None):
    error = device_errors(devices, torch_count)
    if error:
        raise ValueError(error)
    return [dict(device) for device in devices]


TP_COUNTS = {"full": 8, "local": 40, "draft": 3, "conv": 48}
COLLECTIVE_LOGICAL_LANES = 8
COLLECTIVE_PADDED_LANES = 8
COLLECTIVE_LANES = COLLECTIVE_LOGICAL_LANES + COLLECTIVE_PADDED_LANES
COLLECTIVE_STAGES = ("initial", "changed", "restored")
COLLECTIVE_DTYPES = ("bfloat16", "float32")
PAGED_ATTENTION_CASES = tuple(
    (page, splits, window) for page in (16, 64) for splits in (1, 5) for window in (0, 1032)
)
PINNED_SERVER_ENV_VALUES = {
    "VLLM_CDNA2_ENABLE": "1",
    "VLLM_PLUGINS": "vllm_cdna2",
    "VLLM_USE_RUST_FRONTEND": "0",
    "VLLM_SERVER_DEV_MODE": "1",
    "HF_HUB_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_ROCM_USE_AITER": "0",
    "VLLM_CDNA2_PROFILE": "default",
}
PINNED_SERVER_ENV_KEYS = tuple(PINNED_SERVER_ENV_VALUES) + ("VLLM_CDNA2_EVIDENCE_DIR",)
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
TP_NON_RESULTS = [
    "Phase 1 TP2 evidence covers only the direct 4096-token greedy profile on one MI250 node; "
    "256K profiles, probabilistic sampling, topology choice and performance are not qualified.",
    "TP2 intra-package placement is established only by comparing recorded worker rank BDFs with the "
    "passed inventory package map; it is never inferred from the Slurm GPU mask.",
]
PROMPT_TOKENS = 1024
CAP_LENGTH = 32
GRAPH_DRAIN_SECONDS = 12.0
STARTUP_TIMEOUT_SECONDS = 900.0
REQUEST_TIMEOUT_SECONDS = 600.0
COHORT_SPECS = (
    ("c1-first", 1, None),
    ("c4-first", 4, None),
    ("c1-repeat", 1, "c1-first"),
    ("c4-repeat", 4, "c4-first"),
)


def expected_mini_formats():
    """Derive the locked Mini expert format per layer from the catalog lock."""
    item = catalog.models()[catalog.MINI]
    layers = item["config"]["text_config"]["num_hidden_layers"]
    formats = [None] * layers
    for group in item.get("quant_groups", []):
        compute = group.get("compute")
        if compute not in ("nvfp4", "mxfp8"):
            continue
        first = None
        for name in group.get("examples", []):
            match = re.search(r"\.layers\.(\d+)\.", name)
            if match:
                first = int(match.group(1))
                break
        tensors = group.get("tensors")
        if first is None or type(tensors) is not int or tensors % 2:
            raise ValueError("Malformed Mini quantisation group")
        for layer in range(first, min(first + tensors // 2, layers)):
            if formats[layer] is not None:
                raise ValueError("Overlapping Mini expert format groups")
            formats[layer] = compute
    if any(fmt is None for fmt in formats):
        raise ValueError("Incomplete Mini expert format lock")
    return tuple(formats)


def expected_mini_visits():
    from vllm_cdna2.kernels.common.reference.numerics import visits

    cfg = catalog.models()[catalog.MINI]["config"]["text_config"]
    counts = [0] * cfg["num_hidden_layers"]
    for layer, _ in visits(cfg):
        counts[layer] += 1
    return counts


TP2_LAYOUT = {
    "full": ["bfloat16", [4, 32, 256]],
    "local": ["bfloat16", [4, 32, 256]],
    "draft": ["bfloat16", [4, 32, 256]],
    "conv": ["bfloat16", [4, 4, 2048]],
}


def expected_tp2_layout():
    """Return the TP2 BF16 KV layout, cross-checking the runtime helper when it supports TP."""
    try:
        from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint

        layout = json.loads(json.dumps(joint.layout("bf16", 2)))
    except TypeError:
        return json.loads(json.dumps(TP2_LAYOUT))
    if layout != TP2_LAYOUT:
        raise ValueError("Runtime TP2 KV layout differs from the pinned gate geometry")
    return layout


def expected_joint_receipt(tp, rank, sampler="greedy"):
    if sampler not in ("greedy", "probabilistic"):
        raise ValueError("Unexpected sampler")
    if tp != 2:
        raise ValueError("Expected TP2")
    layout = expected_tp2_layout()
    return {
        "target": "bf16",
        "sampler": sampler,
        "rejection": "standard",
        "logits_shape": [4, 7, 200058] if sampler == "probabilistic" else None,
        "bound": dict(TP_COUNTS),
        "layout": layout,
        "rank": rank,
        "tp": tp,
        "status": "verified",
    }


def canonical_collective_dtype(name):
    if name in ("bfloat16", "bf16"):
        return "bfloat16"
    if name in ("float32", "fp32"):
        return "float32"
    raise ValueError("Expected BF16 or FP32 collective evidence")


def collective_values(tp, rank, stage="initial"):
    if type(tp) is not int or tp not in TP_SIZES:
        raise ValueError("Expected TP2")
    if type(rank) is not int or not 0 <= rank < tp:
        raise ValueError("Invalid tensor-parallel rank")
    if stage not in COLLECTIVE_STAGES:
        raise ValueError("Unknown collective stage")
    values = []
    for lane in range(COLLECTIVE_LANES):
        if lane < COLLECTIVE_LOGICAL_LANES:
            value = 1 + rank + (lane % 3)
        else:
            value = 1 + (tp - 1 - rank) + ((lane - COLLECTIVE_LOGICAL_LANES) % 3)
        values.append(value)
    if stage == "changed":
        return [value + 1 for value in values]
    return values


def collective_expected(tp, stage="initial"):
    samples = [collective_values(tp, rank, stage) for rank in range(tp)]
    return [sum(sample[lane] for sample in samples) for lane in range(COLLECTIVE_LANES)]


def collective_case_specs(tp):
    if type(tp) is not int or tp not in TP_SIZES:
        raise ValueError("Expected TP2")
    return [(dtype, stage) for dtype in COLLECTIVE_DTYPES for stage in COLLECTIVE_STAGES]


def bf16_value(value):
    """Round a Python float to IEEE bfloat16 (nearest, ties to even)."""
    number = float(value)
    bits = struct.unpack(">I", struct.pack(">f", number))[0]
    if (bits & 0x7F800000) == 0x7F800000:
        return number
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    bits = rounded & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", bits))[0]


def attention_expected_values(page, splits, window):
    if (page, splits, window) not in PAGED_ATTENTION_CASES:
        raise ValueError("Unexpected paged attention case")
    raw = 2048 / 1032 if window else 3072 / 1033
    return [bf16_value(raw), bf16_value(3.0)]


def validate_tp_devices(devices, tp):
    if not isinstance(devices, list) or len(devices) != tp:
        raise ValueError(f"Expected {tp} visible TP devices")
    indices = []
    normalized = []
    for device in devices:
        if not isinstance(device, dict):
            raise ValueError("Malformed TP device record")
        index = device.get("index")
        if type(index) is not int or not 0 <= index < tp:
            raise ValueError("Malformed TP device index")
        indices.append(index)
        if device.get("arch") != "gfx90a" or device.get("supported") is not True:
            raise ValueError("Expected supported gfx90a TP devices")
        size = device.get("bytes")
        if type(size) is not int or size <= 0:
            raise ValueError("Expected positive TP visible memory")
        name = device.get("name")
        if not isinstance(name, str) or "MI250" not in name:
            raise ValueError("Expected MI250 TP devices")
        normalized.append(dict(device))
    if sorted(indices) != list(range(tp)) or len(set(indices)) != tp:
        raise ValueError("Expected unique zero-based TP device indices")
    return normalized


def collect_tp_devices(torch, tp):
    from vllm_cdna2.plugin import capability

    devices = capability(torch)
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count != tp:
        raise ValueError(f"Expected {tp} visible ROCm devices, observed {count}")
    return validate_tp_devices(devices, tp)


def resolve_device_bdf(kfd_nodes, drm_cards, rank, tp, mask_ids, unique_id=None):
    """Resolve the BDF for one visible rank without silently remapping devices."""
    if unique_id:
        matches = [
            normalize_bdf(card.get("bdf"))
            for card in drm_cards
            if meaningful(card.get("unique_id"))
            and str(card["unique_id"]).strip().lower() == str(unique_id).strip().lower()
        ]
        matches = [value for value in matches if value]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError("Ambiguous BDF for device unique ID")
    if len(mask_ids) != tp or not 0 <= rank < tp:
        raise ValueError("Invalid device placement mask")
    physical = mask_ids[rank]
    if kfd_nodes:
        if len(kfd_nodes) == EXPECTED_GPU_COUNT and physical < len(kfd_nodes):
            bdf = normalize_bdf(kfd_nodes[physical].get("bdf"))
            if bdf:
                return bdf
        if len(kfd_nodes) == tp and rank < len(kfd_nodes):
            bdf = normalize_bdf(kfd_nodes[rank].get("bdf"))
            if bdf:
                return bdf
    if drm_cards:
        bdfs = sorted(bdf for bdf in (normalize_bdf(card.get("bdf")) for card in drm_cards) if bdf)
        if len(bdfs) == EXPECTED_GPU_COUNT and physical < len(bdfs):
            return bdfs[physical]
        if len(bdfs) == tp and rank < len(bdfs):
            return bdfs[rank]
    raise ValueError("Cannot resolve visible device BDF")


def read_optional_text(path, limit=MAX_RAW_FILE_BYTES):
    path = Path(path)
    try:
        if not path.is_file():
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) > limit:
        data = data[:limit]
    return data.decode("utf-8", "replace")


def _read_bytes_checked(path, limit=MAX_RAW_FILE_BYTES):
    """Read a sysfs file, distinguishing absence from permission/IO denial."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return None, False
    except OSError:
        return None, True
    if len(data) > limit:
        data = data[:limit]
    return data, False


def _write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _write_text(path, text):
    _write_bytes(path, text.encode("utf-8"))


def collect_host_metadata():
    uname = platform.uname()
    cpuinfo = read_optional_text("/proc/cpuinfo")
    cpu_model = None
    if cpuinfo:
        match = re.search(r"(?m)^\s*(?:model name|Hardware)\s*:\s*(.+?)\s*$", cpuinfo)
        if match:
            cpu_model = match.group(1)
    amdgpu_version = read_optional_text("/sys/module/amdgpu/version", limit=4096)
    if amdgpu_version:
        amdgpu_version = amdgpu_version.strip() or None
    if not amdgpu_version and shutil.which("modinfo"):
        try:
            result = subprocess.run(
                ["modinfo", "-F", "version", "amdgpu"],
                capture_output=True,
                timeout=15,
                check=False,
            )
            if result.returncode == 0:
                value = result.stdout.decode("utf-8", "replace").strip()
                amdgpu_version = value or None
        except (OSError, subprocess.SubprocessError):
            pass
    rocm_version = None
    for candidate in (
        "/opt/rocm/.info/version",
        "/opt/rocm/share/doc/rocm-version",
    ):
        value = read_optional_text(candidate, limit=4096)
        if value and value.strip():
            rocm_version = value.strip()
            break
    return {
        "uname": {
            "sysname": uname.system,
            "nodename": uname.node,
            "release": uname.release,
            "version": uname.version,
            "machine": uname.machine,
        },
        "kernel_release": uname.release,
        "cpu_model": cpu_model,
        "amdgpu_driver_version": amdgpu_version,
        "rocm_version": rocm_version,
        "cpu_count": os.cpu_count(),
    }


def collect_runtime_identity(torch, host_metadata):
    lock = runtime.runtime()
    installed = runtime.check_version()
    build = runtime.rocm_build()
    if installed != build:
        raise ValueError(f"Unexpected vLLM runtime build {installed}; expected {build}")
    site = runtime.site_hash()
    build_identity = runtime.build_identity()
    if build_identity != expected_build_identity(site):
        raise ValueError("Unexpected runtime build profile")
    return {
        "lock": lock,
        "check_version": installed,
        "rocm_build": build,
        "match": True,
        "site_hash": site,
        "build_identity": build_identity,
        "torch_version": str(torch.__version__),
        "hip_version": str(getattr(torch.version, "hip", None) or ""),
        "host": {
            "hostname": atomic_hostname(),
            "kernel_release": host_metadata["kernel_release"],
            "uname": host_metadata["uname"],
        },
        "hardware": {
            "cpu_model": host_metadata["cpu_model"],
            "cpu_count": host_metadata["cpu_count"],
            "amdgpu_driver_version": host_metadata["amdgpu_driver_version"],
            "rocm_version": host_metadata["rocm_version"],
        },
    }


def atomic_hostname():
    return socket.gethostname().split(".")[0]


def _model_assets():
    item = catalog.models()[catalog.MINI]
    files = {entry["name"]: entry for entry in item["files"]}
    return item, files


def verify_checkpoint(model):
    from vllm_cdna2.models.inkling2 import dspark

    root = Path(model)
    if not root.is_dir():
        raise ValueError("Missing model snapshot directory")
    item, files = _model_assets()
    if item["revision"] != PINNED_REVISION:
        raise ValueError("Unexpected locked Mini revision")
    if files[TARGET_WEIGHT]["sha256"] != PINNED_TARGET_SHA256:
        raise ValueError("Unexpected locked target weight SHA-256")
    if files[MTP_WEIGHT]["sha256"] != PINNED_MTP_SHA256:
        raise ValueError("Unexpected locked MTP weight SHA-256")
    target = root / TARGET_WEIGHT
    mtp = root / MTP_WEIGHT
    for path in (target, mtp):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing regular checkpoint file {path.name}")
    target_sha = sha(target)
    if target_sha != PINNED_TARGET_SHA256:
        raise ValueError("Mini target weight SHA-256 mismatch")
    mtp_sha = sha(mtp)
    if mtp_sha != PINNED_MTP_SHA256:
        raise ValueError("Mini DSpark MTP SHA-256 mismatch")
    errors = catalog.checkpoint_check(str(root), hash_weights=True)
    if errors:
        raise ValueError(f"Mini checkpoint lock mismatch: {errors}")
    draft = dspark.verify_draft(str(root))
    if (
        draft.get("sha256") != PINNED_MTP_SHA256
        or draft.get("target_revision") != PINNED_REVISION
        or draft.get("name") != MTP_WEIGHT
        or draft.get("size") != files[MTP_WEIGHT]["size"]
    ):
        raise ValueError("Mini DSpark draft lock mismatch")
    return {
        "path": str(root),
        "revision": item["revision"],
        "target": {
            "name": TARGET_WEIGHT,
            "sha256": target_sha,
            "size": target.stat().st_size,
        },
        "mtp": {
            "name": MTP_WEIGHT,
            "sha256": mtp_sha,
            "size": mtp.stat().st_size,
        },
        "checkpoint_check": errors,
        "draft": draft,
        "identity": catalog.checkpoint_identity(str(root)),
    }


def collect_devices(torch):
    from vllm_cdna2.plugin import capability

    devices = capability(torch)
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return validate_devices(devices, torch_count=count)


def snapshot_kfd(raw_dir, source=None):
    source = Path("/sys/class/kfd/kfd/topology") if source is None else Path(source)
    meta = {
        "available": source.is_dir(),
        "collected": False,
        "nodes": 0,
        "files": 0,
    }
    if not source.is_dir():
        return meta
    dest = Path(raw_dir) / "kfd" / "topology"
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in ("generation_id", "system_properties"):
        data, denied = _read_bytes_checked(source / name)
        if data is not None and not denied:
            _write_bytes(dest / name, data)
            count += 1
    nodes_dir = source / "nodes"
    nodes = 0
    if nodes_dir.is_dir():
        try:
            node_dirs = sorted(nodes_dir.iterdir(), key=_numeric_dir_key)
        except OSError:
            node_dirs = []
        for node_dir in node_dirs:
            if not node_dir.is_dir() or not re.fullmatch(r"[0-9]+", node_dir.name):
                continue
            node_files = {}
            denied = False
            for name in ("gpu_id", "name", "properties"):
                data, error = _read_bytes_checked(node_dir / name)
                if error:
                    denied = True
                    break
                if data is not None:
                    node_files[name] = data
            # KFD may deny reads for GPUs hidden by ROCr visibility; skip
            # inaccessible non-visible nodes but keep visible nodes complete.
            if denied or "gpu_id" not in node_files or "properties" not in node_files:
                continue
            nodes += 1
            for name, data in node_files.items():
                _write_bytes(dest / "nodes" / node_dir.name / name, data)
                count += 1
            links_dir = node_dir / "io_links"
            if links_dir.is_dir():
                try:
                    link_dirs = sorted(links_dir.iterdir(), key=_numeric_dir_key)
                except OSError:
                    link_dirs = []
                for link_dir in link_dirs:
                    if not link_dir.is_dir():
                        continue
                    data, error = _read_bytes_checked(link_dir / "properties")
                    if data is None or error:
                        continue
                    target = dest / "nodes" / node_dir.name / "io_links" / link_dir.name / "properties"
                    _write_bytes(target, data)
                    count += 1
    meta.update(collected=count > 0 and nodes > 0, nodes=nodes, files=count)
    return meta


def _numeric_dir_key(path):
    return (0, int(path.name)) if path.name.isdigit() else (1, path.name)


def snapshot_drm(raw_dir, source=None):
    source = Path("/sys/class/drm") if source is None else Path(source)
    raw_dir = Path(raw_dir)
    meta = {"available": source.is_dir(), "collected": False, "cards": 0, "renders": 0}
    if not source.is_dir():
        return meta
    try:
        entries = list(source.iterdir())
    except OSError:
        entries = []
    cards = []
    for entry in sorted(entries, key=_numeric_dir_key):
        if not re.fullmatch(r"card[0-9]+", entry.name):
            continue
        device_link = entry / "device"
        try:
            if not device_link.exists():
                continue
            resolved = str(device_link.resolve())
        except OSError:
            continue
        bdf = _bdf_from_path(resolved)
        attrs = {}
        missing = []
        denied = False
        for name in DRM_ATTRS:
            data, error = _read_bytes_checked(device_link / name, limit=1 << 20)
            if error:
                denied = True
                break
            if data is None:
                missing.append(name)
            else:
                attrs[name] = data.decode("utf-8", "replace").strip()
        if denied:
            continue
        hive = {}
        hive_dir = device_link / "xgmi_hive_info"
        try:
            if hive_dir.is_dir():
                for path in sorted(hive_dir.rglob("*")):
                    if path.is_file() and len(hive) < 64:
                        data, error = _read_bytes_checked(path, limit=4096)
                        if error:
                            denied = True
                            break
                        if data is not None:
                            hive[path.relative_to(hive_dir).as_posix()] = data.decode(
                                "utf-8", "replace"
                            ).strip()
        except OSError:
            denied = True
        if denied:
            continue
        cards.append(
            {
                "card": entry.name,
                "device_link": resolved,
                "bdf": bdf,
                "attrs": attrs,
                "attrs_missing": sorted(missing),
                "xgmi_hive_info": hive,
            }
        )
    renders = {}
    for entry in sorted(entries, key=_numeric_dir_key):
        if not re.fullmatch(r"renderD[0-9]+", entry.name):
            continue
        device_link = entry / "device"
        try:
            if not device_link.exists():
                continue
            resolved = str(device_link.resolve())
        except OSError:
            continue
        renders[entry.name] = {"device_link": resolved, "bdf": _bdf_from_path(resolved)}
    if cards or renders:
        save(raw_dir / "drm" / "cards.json", {"cards": cards})
        save(raw_dir / "drm" / "renders.json", renders)
    meta.update(
        collected=bool(cards),
        cards=len(cards),
        renders=len(renders),
    )
    return meta


def _bdf_from_path(text):
    matches = BDF_SEARCH.findall(text)
    return matches[-1].lower() if matches else None


def _find_executable(name):
    executable = shutil.which(name)
    if executable:
        return executable
    candidates = ("/opt/rocm/bin", "/usr/bin", "/usr/sbin", "/bin", "/sbin")
    for directory in candidates:
        path = Path(directory) / name
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def collect_commands(raw_dir):
    entries = []
    for name, argv in TOOL_COMMANDS:
        entry = {"name": name, "argv": list(argv), "available": False, "collected": False}
        executable = _find_executable(argv[0])
        if not executable:
            entry["detail"] = "not installed"
            entries.append(entry)
            continue
        entry["available"] = True
        try:
            result = subprocess.run(
                [executable, *argv[1:]],
                capture_output=True,
                timeout=60,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            entry["detail"] = "timeout"
            entry["timed_out"] = True
            stdout = exc.stdout or b""
            stderr = exc.stderr or b""
            _write_bytes(raw_dir / "tools" / f"{name}.out", stdout)
            _write_bytes(raw_dir / "tools" / f"{name}.err", stderr)
            entry["stdout_file"] = f"tools/{name}.out"
            entry["stderr_file"] = f"tools/{name}.err"
            entries.append(entry)
            continue
        except OSError as exc:
            entry["detail"] = f"unavailable: {type(exc).__name__}"
            entries.append(entry)
            continue
        stdout = result.stdout or b""
        stderr = result.stderr or b""
        _write_bytes(raw_dir / "tools" / f"{name}.out", stdout)
        _write_bytes(raw_dir / "tools" / f"{name}.err", stderr)
        entry["stdout_file"] = f"tools/{name}.out"
        entry["stderr_file"] = f"tools/{name}.err"
        entry["returncode"] = result.returncode
        entry["collected"] = result.returncode == 0
        if result.returncode != 0:
            entry["detail"] = f"exit {result.returncode}"
        entries.append(entry)
    save(raw_dir / "tools" / "commands.json", entries)
    return entries


def collect_raw_evidence(raw_dir, host_metadata=None):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    host = collect_host_metadata() if host_metadata is None else host_metadata
    _write_text(
        raw_dir / "host" / "uname.txt",
        " ".join(str(part) for part in platform.uname()) + "\n",
    )
    cpuinfo = read_optional_text("/proc/cpuinfo")
    if cpuinfo is not None:
        _write_text(raw_dir / "host" / "cpuinfo.txt", cpuinfo)
    meminfo = read_optional_text("/proc/meminfo", limit=1 << 20)
    if meminfo is not None:
        _write_text(raw_dir / "host" / "meminfo.txt", meminfo)
    if host.get("amdgpu_driver_version"):
        _write_text(raw_dir / "host" / "amdgpu-version.txt", host["amdgpu_driver_version"] + "\n")
    if host.get("rocm_version"):
        _write_text(raw_dir / "host" / "rocm-version.txt", host["rocm_version"] + "\n")
    kfd = snapshot_kfd(raw_dir)
    drm = snapshot_drm(raw_dir)
    commands = collect_commands(raw_dir)
    return {"host": host, "kfd": kfd, "drm": drm, "commands": commands}


def parse_kv(text):
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        values[parts[0]] = parts[1].split()[0] if parts[1].split() else parts[1]
    return values


def _as_int(value):
    if type(value) is int:
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text, 0) if text.lower().startswith("0x") else int(text, 10)
        except ValueError:
            return None
    return None


def decode_bdf(domain, location_id):
    bus = (location_id >> 8) & 0xFF
    devfn = location_id & 0xFF
    device = (devfn >> 3) & 0x1F
    function = devfn & 0x07
    return f"{domain:04x}:{bus:02x}:{device:02x}.{function}"


def parse_kfd(raw_dir):
    nodes_root = Path(raw_dir) / "kfd" / "topology" / "nodes"
    nodes = []
    links = []
    if not nodes_root.is_dir():
        return nodes, links
    for node_dir in sorted(nodes_root.iterdir(), key=_numeric_dir_key):
        if not node_dir.is_dir() or not node_dir.name.isdigit():
            continue
        props_path = node_dir / "properties"
        if not props_path.is_file():
            continue
        props = parse_kv(props_path.read_text(encoding="utf-8", errors="replace"))
        gpu_id = None
        gpu_id_path = node_dir / "gpu_id"
        if gpu_id_path.is_file():
            gpu_id = _as_int(gpu_id_path.read_text(encoding="utf-8", errors="replace").strip())
        if gpu_id is None:
            gpu_id = _as_int(props.get("gpu_id"))
        if not gpu_id:
            continue
        location_id = _as_int(props.get("location_id"))
        domain = _as_int(props.get("domain", "0"))
        if location_id is None or domain is None:
            raise ValueError("Malformed KFD node location")
        node_id = int(node_dir.name)
        node = {
            "node_id": node_id,
            "gpu_id": gpu_id,
            "bdf": decode_bdf(domain, location_id),
            "domain": domain,
            "location_id": location_id,
            "drm_render_minor": _as_int(props.get("drm_render_minor")),
            "hive_id": _as_int(props.get("hive_id")),
            "gfx_target_version": _as_int(props.get("gfx_target_version")),
            "properties": props,
        }
        nodes.append(node)
        io_root = node_dir / "io_links"
        if io_root.is_dir():
            for props_file in sorted(io_root.rglob("properties")):
                if not props_file.is_file():
                    continue
                link_props = parse_kv(props_file.read_text(encoding="utf-8", errors="replace"))
                if not link_props:
                    continue
                if "type" not in link_props or "node_to" not in link_props:
                    raise ValueError("Malformed KFD io_link properties")
                flags = _as_int(link_props.get("flags", "0")) or 0
                links.append(
                    {
                        "node": node_id,
                        "type": _as_int(link_props.get("type")),
                        "node_from": _as_int(link_props.get("node_from", str(node_id))),
                        "node_to": _as_int(link_props.get("node_to")),
                        "weight": _as_int(link_props.get("weight")),
                        "min_bandwidth": _as_int(link_props.get("min_bandwidth")),
                        "max_bandwidth": _as_int(link_props.get("max_bandwidth")),
                        "flags": flags,
                        "enabled": bool(flags & 1),
                    }
                )
    return nodes, links


def _is_amd_gpu_card(card):
    attrs = card.get("attrs") if isinstance(card.get("attrs"), dict) else {}
    vendor = meaningful(attrs.get("vendor"))
    uevent = attrs.get("uevent") if isinstance(attrs.get("uevent"), str) else ""
    driver = re.search(r"(?m)^DRIVER=([^\s]+)", uevent)
    if driver is not None and driver.group(1).lower() != "amdgpu":
        return False
    if vendor is not None:
        value = _as_int(vendor)
        if value is not None:
            return value == 0x1002
        return False
    pci_id = re.search(r"(?m)^PCI_ID=([0-9A-Fa-f]{4}):", uevent)
    if pci_id is not None:
        return pci_id.group(1).lower() == "1002"
    # Minimal snapshots may omit vendor/uevent; the BDF join below still fails closed.
    return True


def parse_drm(raw_dir):
    cards_path = Path(raw_dir) / "drm" / "cards.json"
    if not cards_path.is_file():
        raise ValueError("Missing DRM card snapshot")
    doc = read(cards_path)
    cards = doc.get("cards") if isinstance(doc, dict) else doc
    if not isinstance(cards, list):
        raise ValueError("Malformed DRM card snapshot")
    if any(not isinstance(card, dict) for card in cards):
        raise ValueError("Malformed DRM card record")
    cards = [card for card in cards if _is_amd_gpu_card(card)]
    renders = {}
    renders_path = Path(raw_dir) / "drm" / "renders.json"
    if renders_path.is_file():
        raw_renders = read(renders_path)
        if not isinstance(raw_renders, dict):
            raise ValueError("Malformed DRM render snapshot")
        for name, entry in raw_renders.items():
            if isinstance(entry, dict):
                renders[name] = {
                    "bdf": normalize_bdf(entry.get("bdf")),
                    "device_link": entry.get("device_link"),
                }
    by_bdf = {}
    for card in cards:
        bdf = normalize_bdf(card.get("bdf"))
        if bdf:
            by_bdf[bdf] = card
    return cards, by_bdf, renders


def normalize_bdf(value):
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if BDF_RE.fullmatch(normalized) else None


def parse_tools(raw_dir, commands):
    by_name = {entry.get("name"): entry for entry in commands if isinstance(entry, dict)}
    results = {}
    for name, _ in TOOL_COMMANDS:
        entry = by_name.get(name, {})
        available = bool(entry.get("available"))
        collected = bool(entry.get("collected"))
        text = None
        if collected and isinstance(entry.get("stdout_file"), str):
            path = Path(raw_dir) / entry["stdout_file"]
            if path.is_file():
                text = path.read_text(encoding="utf-8", errors="replace")
        results[name] = {
            "available": available,
            "collected": collected and text is not None,
            "detail": entry.get("detail"),
            "text": text,
        }
    return results


def parse_rocminfo(text):
    if not text:
        return []
    blocks = re.split(r"(?m)^\s*Agent\s+[0-9]+\s*$", text)
    agents = []
    for block in blocks[1:]:
        name_match = re.search(r"(?m)^\s*Name:\s*(.+?)\s*$", block)
        if not name_match:
            continue
        raw_name = name_match.group(1)
        if not re.match(r"^gfx[0-9a-z]+", raw_name, re.IGNORECASE):
            continue
        marketing = re.search(r"(?m)^\s*Marketing Name:\s*(.+?)\s*$", block)
        agents.append(
            {
                "name": raw_name.split(":")[0],
                "isa": raw_name,
                "marketing_name": marketing.group(1) if marketing else None,
            }
        )
    return agents


def meaningful(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value)
    text = str(value).strip()
    if text.lower() in PLACEHOLDERS or re.fullmatch(r"0x[xX]+", text):
        return None
    return text


def flatten_scalars(value):
    out = {}

    def walk(item):
        if isinstance(item, dict):
            for key, child in item.items():
                normalized = str(key).strip().lower().replace(" ", "_").replace("-", "_")
                if isinstance(child, dict):
                    walk(child)
                elif isinstance(child, list):
                    continue
                elif child is not None and normalized not in out:
                    out[normalized] = child

    walk(value)
    return out


def top_level_records(document):
    if isinstance(document, list):
        return [item for item in document if isinstance(item, dict)]
    if isinstance(document, dict):
        flat = {str(key).lower() for key in document}
        if "bdf" in flat:
            return [document]
        for key in ("gpus", "gpu_data", "data", "devices", "result"):
            value = document.get(key)
            if isinstance(value, list):
                records = [item for item in value if isinstance(item, dict)]
                if records:
                    return records
            if isinstance(value, dict):
                records = [item for item in value.values() if isinstance(item, dict)]
                if records:
                    return records
        for value in document.values():
            if isinstance(value, list):
                records = [item for item in value if isinstance(item, dict)]
                if records:
                    return records
    return []


def parse_amd_smi_document(document):
    info = {}
    for record in top_level_records(document):
        flat = flatten_scalars(record)
        bdf = normalize_bdf(flat.get("bdf") or flat.get("pci_bdf") or flat.get("bdfid"))
        if not bdf:
            continue
        target = info.setdefault(bdf, {})
        for key in ("oam_id", "oamid", "oam"):
            value = meaningful(flat.get(key))
            if value is not None:
                target["oam_id"] = value
                break
        for key in ("board_serial", "serial_number", "serial", "fru_id"):
            value = meaningful(flat.get(key))
            if value is not None:
                target["serial"] = value
                break
        asic_serial = meaningful(flat.get("asic_serial"))
        if asic_serial is not None:
            target.setdefault("asic_serial", asic_serial)
            target.setdefault("serial", asic_serial)
        for key in ("numa_node", "numa"):
            value = _as_int(flat.get(key))
            if value is not None and value >= 0:
                target["numa"] = value
                break
    return info


def parse_bandwidth(value):
    if type(value) is int:
        return value if value > 0 else None
    if isinstance(value, float) and value > 0:
        return int(value)
    if isinstance(value, str):
        numbers = [int(token) for token in re.findall(r"[0-9]+", value)]
        if numbers:
            value = max(numbers)
            return value if value > 0 else None
    return None


def parse_amd_smi_topology(document, bdf_by_ordinal):
    edges = {}
    for record in top_level_records(document):
        if not isinstance(record, dict):
            continue
        flat = flatten_scalars(record)
        source_bdf = normalize_bdf(record.get("bdf")) or normalize_bdf(flat.get("bdf"))
        source_gpu = _as_int(record.get("gpu", flat.get("gpu")))
        if source_bdf is None and source_gpu is not None:
            source_bdf = bdf_by_ordinal.get(source_gpu)
        if source_bdf is None:
            continue
        links = record.get("links")
        if isinstance(links, list):
            for link in links:
                if not isinstance(link, dict):
                    continue
                link_flat = flatten_scalars(link)
                target_bdf = normalize_bdf(link.get("bdf")) or normalize_bdf(link_flat.get("bdf"))
                target_gpu = _as_int(link.get("gpu", link_flat.get("gpu")))
                if target_bdf is None and target_gpu is not None:
                    target_bdf = bdf_by_ordinal.get(target_gpu)
                if target_bdf is None or target_bdf == source_bdf:
                    continue
                link_type = str(link.get("link_type", link_flat.get("link_type", ""))).upper()
                status = str(link.get("link_status", link_flat.get("link_status", "ENABLED"))).upper()
                pair = tuple(sorted((source_bdf, target_bdf)))
                edges[pair] = {
                    "link_type": link_type,
                    "status": status,
                    "weight": _as_int(link.get("weight", link_flat.get("weight"))),
                    "hops": _as_int(link.get("num_hops", link_flat.get("num_hops"))),
                    "bandwidth": parse_bandwidth(link.get("bandwidth", link_flat.get("bandwidth"))),
                }
        else:
            link_types = record.get("link_type")
            weights = record.get("weight")
            hops = record.get("hops")
            if isinstance(link_types, dict):
                for key, link_type in link_types.items():
                    match = re.search(r"([0-9]+)$", str(key))
                    if not match:
                        continue
                    target_gpu = int(match.group(1))
                    target_bdf = bdf_by_ordinal.get(target_gpu)
                    if target_bdf is None or target_bdf == source_bdf:
                        continue
                    pair = tuple(sorted((source_bdf, target_bdf)))
                    edges[pair] = {
                        "link_type": str(link_type).upper(),
                        "status": "ENABLED",
                        "weight": _as_int(weights.get(key)) if isinstance(weights, dict) else None,
                        "hops": _as_int(hops.get(key)) if isinstance(hops, dict) else None,
                        "bandwidth": None,
                    }
    return edges


def parse_lspci(text):
    devices = {}
    if not text:
        return devices
    for line in text.splitlines():
        match = re.match(r"\s*([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])\s+(.*)$", line)
        if match:
            devices[match.group(1).lower()] = match.group(2)
    return devices


def _parse_json_text(text):
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min(
            (index for index in (text.find("["), text.find("{")) if index >= 0),
            default=-1,
        )
        if start < 0:
            raise
        return json.loads(text[start:])


def _tool_sources(tools):
    amd_available = any(
        tools[name]["available"] for name in ("amd-smi-list", "amd-smi-static", "amd-smi-topology")
    )
    amd_collected = any(
        tools[name]["collected"] for name in ("amd-smi-list", "amd-smi-static", "amd-smi-topology")
    )
    sources = {
        "rocminfo": {
            "available": tools["rocminfo"]["available"],
            "collected": tools["rocminfo"]["collected"],
        },
        "amd-smi": {"available": amd_available, "collected": amd_collected},
        "rocm-smi": {
            "available": tools["rocm-smi"]["available"],
            "collected": tools["rocm-smi"]["collected"],
        },
        "lspci": {"available": tools["lspci"]["available"], "collected": tools["lspci"]["collected"]},
    }
    for name in ("rocminfo", "rocm-smi", "lspci"):
        detail = tools[name]["detail"]
        if detail:
            sources[name]["detail"] = detail
    amd_detail = sorted(
        {
            tools[name]["detail"]
            for name in ("amd-smi-list", "amd-smi-static", "amd-smi-topology")
            if tools[name]["detail"]
        }
    )
    if amd_detail:
        sources["amd-smi"]["detail"] = "; ".join(amd_detail)
    return sources


def _group_pairs(values):
    if len(values) != EXPECTED_GPU_COUNT:
        return None
    if any(meaningful(value) is None for value in values):
        return None
    groups = {}
    for index, value in enumerate(values):
        groups.setdefault(str(value), []).append(index)
    if len(groups) != EXPECTED_PACKAGES or any(
        len(members) != EXPECTED_DIES_PER_PACKAGE for members in groups.values()
    ):
        return None
    return frozenset(tuple(sorted(members)) for members in groups.values())


def bandwidth_package_pairs(edges):
    if set(edges) != set(ALL_PAIRS):
        return None
    if any(type(value) is not int or value <= 0 for value in edges.values()):
        return None
    ordered = sorted(edges.items(), key=lambda item: (-item[1], item[0]))
    top = ordered[:EXPECTED_PACKAGES]
    rest = ordered[EXPECTED_PACKAGES:]
    vertices = [vertex for pair, _ in top for vertex in pair]
    if len(set(vertices)) != EXPECTED_GPU_COUNT or len(vertices) != EXPECTED_GPU_COUNT:
        return None
    if min(value for _, value in top) <= max(value for _, value in rest):
        return None
    return frozenset(tuple(sorted(pair)) for pair, _ in top)


def compute_criteria(dies, devices, packages, links, package_source):
    return {
        "device_count": len(devices),
        "die_count": len(dies),
        "supported_gfx90a": sum(
            1 for die in dies if die.get("arch") == "gfx90a" and die.get("supported") is True
        ),
        "unique_indices": len({die.get("index") for die in dies}) == len(dies) == EXPECTED_GPU_COUNT,
        "unique_rocr": len({die.get("rocr") for die in dies}) == len(dies) == EXPECTED_GPU_COUNT,
        "unique_bdf": len({die.get("bdf") for die in dies}) == len(dies) == EXPECTED_GPU_COUNT,
        "visible_memory_positive": all(type(die.get("bytes")) is int and die["bytes"] > 0 for die in dies),
        "numa_recorded": all(type(die.get("numa")) is int and die["numa"] >= 0 for die in dies),
        "package_count": len(packages),
        "dies_per_package": sorted(len(package["dies"]) for package in packages),
        "xgmi_edges": len(links),
        "xgmi_complete": len(links) == len(ALL_PAIRS),
        "package_source": package_source,
    }


def build_topology(raw_dir, devices, raw_meta=None):
    raw_dir = Path(raw_dir)
    devices = validate_devices(devices)
    nodes, kfd_links = parse_kfd(raw_dir)
    if len(nodes) != EXPECTED_GPU_COUNT:
        raise ValueError(f"Expected {EXPECTED_GPU_COUNT} visible KFD GPU nodes, observed {len(nodes)}")
    nodes.sort(key=lambda node: node["node_id"])
    bdfs = [node["bdf"] for node in nodes]
    if len(set(bdfs)) != EXPECTED_GPU_COUNT or any(BDF_RE.fullmatch(bdf) is None for bdf in bdfs):
        raise ValueError("Missing or duplicate KFD BDF mapping")
    cards, cards_by_bdf, renders = parse_drm(raw_dir)
    if set(cards_by_bdf) != set(bdfs):
        raise ValueError("DRM card BDFs do not match KFD GPU BDFs")
    for node in nodes:
        minor = node.get("drm_render_minor")
        if minor is not None and minor >= 0:
            render_name = f"renderD{minor}"
            if render_name in renders and renders[render_name]["bdf"] != node["bdf"]:
                raise ValueError("DRM render mapping contradicts KFD BDF")
    commands_path = raw_dir / "tools" / "commands.json"
    if not commands_path.is_file():
        raise ValueError("Missing raw command evidence record")
    commands = read(commands_path)
    if not isinstance(commands, list):
        raise ValueError("Malformed raw command evidence record")
    tools = parse_tools(raw_dir, commands)
    sources = _tool_sources(tools)
    if raw_meta:
        for key in ("kfd", "drm"):
            if isinstance(raw_meta.get(key), dict):
                sources[key] = {
                    "available": bool(raw_meta[key].get("available")),
                    "collected": bool(raw_meta[key].get("collected")),
                }
                for extra in ("nodes", "files", "cards", "renders"):
                    if extra in raw_meta[key]:
                        sources[key][extra] = raw_meta[key][extra]
    if "kfd" not in sources:
        sources["kfd"] = {"available": True, "collected": bool(nodes)}
    if "drm" not in sources:
        sources["drm"] = {"available": True, "collected": bool(cards)}

    roc_agents = None
    if tools["rocminfo"]["collected"]:
        roc_agents = parse_rocminfo(tools["rocminfo"]["text"])
        if len(roc_agents) != EXPECTED_GPU_COUNT:
            raise ValueError("rocminfo does not report eight gfx90a agents")
        if any(agent["name"].split(":")[0] != "gfx90a" for agent in roc_agents):
            raise ValueError("rocminfo reports a non-gfx90a GPU agent")
        sources["rocminfo"]["agents"] = len(roc_agents)

    amd_info = {}
    amd_parse_errors = []
    for name in ("amd-smi-list", "amd-smi-static"):
        if tools[name]["collected"]:
            try:
                document = _parse_json_text(tools[name]["text"])
                parsed = parse_amd_smi_document(document)
            except Exception as exc:
                amd_parse_errors.append(f"{name}: {type(exc).__name__}")
                continue
            for bdf, info in parsed.items():
                amd_info.setdefault(bdf, {}).update(
                    {key: value for key, value in info.items() if key not in amd_info.get(bdf, {})}
                )
    tool_edges = {}
    if tools["amd-smi-topology"]["collected"]:
        bdf_by_ordinal = {index: node["bdf"] for index, node in enumerate(nodes)}
        try:
            document = _parse_json_text(tools["amd-smi-topology"]["text"])
            tool_edges = parse_amd_smi_topology(document, bdf_by_ordinal)
        except Exception as exc:
            amd_parse_errors.append(f"amd-smi-topology: {type(exc).__name__}")
    if amd_parse_errors:
        sources["amd-smi"]["detail"] = "; ".join(amd_parse_errors)

    if tools["lspci"]["collected"]:
        lspci = parse_lspci(tools["lspci"]["text"])
        missing = [bdf for bdf in bdfs if bdf not in lspci]
        if missing:
            raise ValueError("lspci evidence is missing visible BDFs")
        sources["lspci"]["matched_bdfs"] = len(bdfs)

    cards_by_bdf = {bdf: cards_by_bdf[bdf] for bdf in bdfs}
    dies = []
    for index, node in enumerate(nodes):
        device = devices[index]
        bdf = node["bdf"]
        card = cards_by_bdf[bdf]
        attrs = card.get("attrs") if isinstance(card.get("attrs"), dict) else {}
        numa = _as_int(attrs.get("numa_node"))
        if numa is None or numa < 0:
            numa = amd_info.get(bdf, {}).get("numa")
        if type(numa) is not int or numa < 0:
            raise ValueError(f"Missing NUMA node for {bdf}")
        serial = meaningful(attrs.get("serial_number"))
        serial_source = "sysfs:serial_number" if serial is not None else None
        if serial is None:
            serial = meaningful(amd_info.get(bdf, {}).get("serial"))
            if serial is not None:
                serial_source = "amd-smi:serial"
        oam_id = meaningful(amd_info.get(bdf, {}).get("oam_id"))
        vram = _as_int(attrs.get("mem_info_vram_total"))
        if vram is not None and vram <= 0:
            vram = None
        hive = attrs.get("xgmi_hive_id")
        hive_info = card.get("xgmi_hive_info") if isinstance(card.get("xgmi_hive_info"), dict) else {}
        dies.append(
            {
                "index": index,
                "rocr": index,
                "kfd_node": node["node_id"],
                "gpu_id": node["gpu_id"],
                "bdf": bdf,
                "drm_render_minor": node.get("drm_render_minor"),
                "card": card.get("card"),
                "package": None,
                "die": None,
                "numa": numa,
                "bytes": device["bytes"],
                "vram_total_bytes": vram,
                "arch": device["arch"],
                "name": device["name"],
                "supported": device["supported"],
                "oam_id": oam_id,
                "serial": serial,
                "serial_source": serial_source,
                "unique_id": meaningful(attrs.get("unique_id")),
                "hive_id": node.get("hive_id"),
                "xgmi_hive_id": hive if hive is not None else hive_info.get("xgmi_hive_id"),
                "kfd_gfx_target_version": node.get("gfx_target_version"),
            }
        )

    node_to_index = {node["node_id"]: index for index, node in enumerate(nodes)}
    observed = {}
    for link in kfd_links:
        if link.get("type") != XGMI_LINK_TYPE:
            continue
        source_node = link.get("node_from")
        target_node = link.get("node_to")
        if source_node not in node_to_index or target_node not in node_to_index:
            continue
        if source_node == target_node:
            continue
        pair = tuple(sorted((node_to_index[source_node], node_to_index[target_node])))
        entry = observed.setdefault(
            pair,
            {
                "type": "XGMI",
                "enabled": False,
                "source": "kfd_io_links",
                "weight": None,
                "min_bandwidth": None,
                "max_bandwidth": None,
                "bandwidth_source": None,
            },
        )
        if link.get("enabled"):
            entry["enabled"] = True
        for field in ("weight", "min_bandwidth", "max_bandwidth"):
            value = link.get(field)
            if type(value) is int and value > 0:
                if entry[field] is None:
                    entry[field] = value
                elif field == "max_bandwidth":
                    entry[field] = max(entry[field], value)
                elif field == "min_bandwidth":
                    entry[field] = min(entry[field], value)
        if entry["max_bandwidth"] is not None and entry["bandwidth_source"] is None:
            entry["bandwidth_source"] = "kfd_io_links"

    if set(observed) != set(ALL_PAIRS):
        raise ValueError("Incomplete observed xGMI link graph")
    if any(not entry["enabled"] for entry in observed.values()):
        raise ValueError("Disabled or ambiguous xGMI link")

    bdf_to_index = {bdf: index for index, bdf in enumerate(bdfs)}
    tool_xgmi = set()
    if tool_edges:
        for (bdf_a, bdf_b), info in tool_edges.items():
            if bdf_a not in bdf_to_index or bdf_b not in bdf_to_index:
                continue
            if info["link_type"] == "XGMI":
                if info["status"] not in ("ENABLED", "OK", ""):
                    raise ValueError("Disabled xGMI link in amd-smi topology")
                pair = tuple(sorted((bdf_to_index[bdf_a], bdf_to_index[bdf_b])))
                tool_xgmi.add(pair)
                entry = observed.get(pair)
                if entry is not None and entry["max_bandwidth"] is None and info["bandwidth"]:
                    entry["max_bandwidth"] = info["bandwidth"]
                    entry["bandwidth_source"] = "amd-smi"
        if tool_xgmi != set(ALL_PAIRS):
            raise ValueError("amd-smi topology contradicts complete xGMI mesh")

    links = []
    for pair in ALL_PAIRS:
        entry = observed[pair]
        links.append(
            {
                "a": pair[0],
                "b": pair[1],
                "type": "XGMI",
                "enabled": entry["enabled"],
                "source": entry["source"],
                "weight": entry["weight"],
                "min_bandwidth": entry["min_bandwidth"],
                "max_bandwidth": entry["max_bandwidth"],
                "bandwidth_source": entry["bandwidth_source"],
            }
        )
    bandwidth_edges = {
        (link["a"], link["b"]): link["max_bandwidth"]
        for link in links
        if type(link["max_bandwidth"]) is int and link["max_bandwidth"] > 0
    }
    bandwidth_sources = {link["bandwidth_source"] for link in links if link["bandwidth_source"] is not None}

    candidates = []
    oam_pairs = _group_pairs([die["oam_id"] for die in dies])
    if oam_pairs is not None:
        candidates.append({"source": "amd-smi:oam_id", "pairs": oam_pairs})
    serial_pairs = _group_pairs([die["serial"] for die in dies])
    if serial_pairs is not None:
        serial_sources = {die["serial_source"] for die in dies if die["serial_source"]}
        source = next(iter(serial_sources)) if len(serial_sources) == 1 else "sysfs:serial_number"
        if source not in ("sysfs:serial_number", "amd-smi:serial"):
            source = "amd-smi:serial"
        candidates.append({"source": source, "pairs": serial_pairs})
    bw_pairs = bandwidth_package_pairs(bandwidth_edges)
    if bw_pairs is not None:
        if bandwidth_sources == {"kfd_io_links"}:
            bw_source = "kfd:xgmi_bandwidth"
        elif bandwidth_sources == {"amd-smi"}:
            bw_source = "amd-smi:xgmi_bandwidth"
        else:
            bw_source = "xgmi:bandwidth"
        candidates.append({"source": bw_source, "pairs": bw_pairs})
    if not candidates:
        raise ValueError("Cannot establish four packages of two distinct dies from observed evidence")
    pair_sets = {candidate["pairs"] for candidate in candidates}
    if len(pair_sets) != 1:
        raise ValueError("Conflicting package pairing evidence")
    candidates.sort(key=lambda item: PACKAGE_SOURCE_PRIORITY.get(item["source"], 99))
    chosen = candidates[0]
    package_source = chosen["source"]

    groups = sorted((sorted(pair) for pair in chosen["pairs"]), key=lambda members: members[0])
    packages = []
    for package_index, members in enumerate(groups):
        label = f"package{package_index}"
        for die_index, member in enumerate(members):
            dies[member]["package"] = label
            dies[member]["die"] = die_index
        packages.append(
            {
                "package": label,
                "dies": members,
                "bdfs": [dies[member]["bdf"] for member in members],
            }
        )
    rocr_mapping = [
        {
            "index": die["index"],
            "rocr": die["rocr"],
            "kfd_node": die["kfd_node"],
            "gpu_id": die["gpu_id"],
            "bdf": die["bdf"],
            "drm_render_minor": die["drm_render_minor"],
        }
        for die in dies
    ]
    criteria = compute_criteria(dies, devices, packages, links, package_source)
    return {
        "fabric": "XGMI",
        "rocr_source": "kfd_node_order+rocminfo" if roc_agents else "kfd_node_order",
        "rocr_mapping": rocr_mapping,
        "sources": sources,
        "package_source": package_source,
        "package_sources": sorted(candidate["source"] for candidate in candidates),
        "dies": dies,
        "packages": packages,
        "xgmi": {
            "observed": True,
            "type": "XGMI",
            "complete": len(links) == len(ALL_PAIRS),
            "edges": [[a, b] for a, b in ALL_PAIRS],
            "links": links,
        },
        "criteria": criteria,
    }


def _write_manifest(out, gate):
    out = Path(out)
    files = {}
    for path in sorted(out.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(out).as_posix()
        if relative in ("manifest.json", "review.json"):
            continue
        files[relative] = sha(path)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "gate": gate,
        "algorithm": "sha256",
        "files": files,
    }
    save(out / "manifest.json", manifest)
    return manifest


def inventory(model, output):
    out = Path(output)
    if out.exists():
        if not out.is_dir() or any(out.iterdir()):
            raise FileExistsError(f"Use a fresh empty inventory directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    events_path = out / "events.jsonl"
    identity = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "status": "failed",
        "failure": None,
    }
    topology = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "status": "failed",
        "failure": None,
    }
    append(events_path, {"event": "start", "gate": GATE})
    stage = "allocation"
    try:
        allocation = validate_allocation(os.environ)
        export_effective_rocr(os.environ, allocation)
        identity["allocation"] = allocation
        append(events_path, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "provenance"
        identity["provenance"] = validate_provenance(os.environ)
        append(events_path, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "runtime"
        host_metadata = collect_host_metadata()
        import torch

        identity["runtime"] = collect_runtime_identity(torch, host_metadata)
        append(events_path, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "checkpoint"
        identity["checkpoint"] = verify_checkpoint(model)
        append(events_path, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "devices"
        identity["devices"] = collect_devices(torch)
        append(events_path, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "raw"
        raw_meta = collect_raw_evidence(out / "raw", host_metadata=host_metadata)
        append(events_path, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "topology"
        topology.update(build_topology(out / "raw", identity["devices"], raw_meta))
        topology["status"] = "complete"
        topology["failure"] = None
        identity["status"] = "complete"
        identity["failure"] = None
        append(events_path, {"event": "complete", "status": "complete"})
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        identity["status"] = "failed"
        identity["failure"] = failure
        topology["status"] = "failed"
        topology["failure"] = failure
        append(
            events_path,
            {
                "event": "failed",
                "status": "failed",
                "stage": stage,
                "failure": failure,
            },
        )
        print(f"Inventory failed at {stage}: {failure}", file=sys.stderr)
    save(out / "identity.json", identity)
    save(out / "topology.json", topology)
    _write_manifest(out, GATE)
    return 0 if identity["status"] == "complete" else 1


def collect_worker_device_identity(torch, rank, tp, environment, raw_dir):
    devices = collect_tp_devices(torch, tp)
    device = devices[rank]
    torch.cuda.set_device(rank)
    raw_dir = Path(raw_dir)
    snapshot_kfd(raw_dir)
    snapshot_drm(raw_dir)
    kfd_nodes, _ = parse_kfd(raw_dir)
    cards, _, _ = parse_drm(raw_dir)
    drm_cards = []
    for card in cards:
        attrs = card.get("attrs") if isinstance(card.get("attrs"), dict) else {}
        drm_cards.append(
            {
                "bdf": normalize_bdf(card.get("bdf")),
                "unique_id": meaningful(attrs.get("unique_id")),
            }
        )
    props = torch.cuda.get_device_properties(rank)
    raw_uuid = getattr(props, "uuid", None)
    unique_id = str(raw_uuid) if raw_uuid not in (None, "") else None
    allocation = environment["allocation"]
    bdf = resolve_device_bdf(
        sorted(kfd_nodes, key=lambda node: node["node_id"]),
        drm_cards,
        rank,
        tp,
        allocation["gpu_ids"],
        unique_id,
    )
    relevant_env = {
        key: os.environ[key]
        for key in (*ALLOCATION_KEYS, "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR")
        if key in os.environ
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "tp": tp,
        "rank": rank,
        "index": rank,
        "rocr_index": rank,
        "placement": allocation["gpu_ids"][rank],
        "name": device["name"],
        "arch": device["arch"],
        "bytes": device["bytes"],
        "supported": device["supported"],
        "bdf": bdf,
        "unique_id": unique_id,
        "env": relevant_env,
    }


def _exercise_collectives(torch, rank, tp):
    from datetime import timedelta

    import torch.distributed as dist

    cases = []
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        if dist.get_world_size() != tp or dist.get_rank() != rank:
            raise ValueError("Unexpected distributed process group rank or size")
        torch.cuda.set_device(rank)
        for dtype_name, dtype in (("bfloat16", torch.bfloat16), ("float32", torch.float32)):
            tensor = None
            for stage in COLLECTIVE_STAGES:
                values = collective_values(tp, rank, stage)
                expected = [float(value) for value in collective_expected(tp, stage)]
                fresh = torch.tensor(values, dtype=dtype, device=f"cuda:{rank}")
                if tensor is None:
                    tensor = fresh
                else:
                    tensor.copy_(fresh)
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                observed = [float(value) for value in tensor.cpu().tolist()]
                exact = observed == expected
                cases.append(
                    {
                        "dtype": dtype_name,
                        "stage": stage,
                        "shape": [COLLECTIVE_LANES],
                        "logical_lanes": COLLECTIVE_LOGICAL_LANES,
                        "padded_lanes": COLLECTIVE_PADDED_LANES,
                        "input": values,
                        "expected": expected,
                        "observed": observed,
                        "exact": exact,
                    }
                )
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return cases


def _exercise_attention(torch, rank):
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    from vllm_cdna2.kernels.common.attention import block_decode_attention

    device = torch.device("cuda", rank)
    cases = []
    lengths = [1033, 9]
    for page, splits, window in PAGED_ATTENTION_CASES:
        pages = (lengths[0] + page - 1) // page
        cache = torch.zeros(2 * pages + 1, 8, page, 256, dtype=torch.bfloat16, device=device)
        k, v = cache.transpose(1, 2).split(128, -1)
        table = torch.arange(1, 2 * pages + 1, dtype=torch.int32, device=device).view(2, pages)
        slots = [page, page + 1024, page + 1032, -1, (pages + 1) * page, (pages + 1) * page + 8]
        value = torch.tensor([1024, 1024, 1024, 999, 9, 18], device=device, dtype=torch.bfloat16)
        value = value[:, None, None].expand(-1, 8, 128).contiguous()
        scale = torch.ones(1, device=device)
        triton_reshape_and_cache_flash(
            torch.zeros_like(value),
            value,
            k,
            v,
            torch.tensor(slots, device=device),
            "bfloat16",
            scale,
            scale,
        )
        null_page_zero = not bool(cache[0].count_nonzero().item())
        q = torch.zeros(16, 24, 128, dtype=torch.bfloat16, device=device)
        y = torch.empty(16, 3072, dtype=q.dtype, device=device)
        block_decode_attention(
            q,
            k,
            v,
            y,
            block_table=table,
            cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device=device),
            cu_seqlens_q=torch.tensor([0, 8, 16], dtype=torch.int32, device=device),
            block=8,
            window=window,
            num_splits=splits,
        )
        raw_expected = [2048 / 1032 if window else 3072 / 1033, 3.0]
        expected = attention_expected_values(page, splits, window)
        observed = []
        passed = null_page_zero
        for batch, target in enumerate(raw_expected):
            rows_out = y[batch * 8 : (batch + 1) * 8]
            if not torch.equal(rows_out, torch.full_like(rows_out, target)):
                passed = False
            observed.append(float(rows_out[0, 0].item()))
        if observed != expected:
            passed = False
        cases.append(
            {
                "page": page,
                "splits": splits,
                "window": window,
                "expected": expected,
                "observed": observed,
                "null_page_zero": null_page_zero,
                "passed": passed,
            }
        )
    return cases


def worker_identity_record(environment, tp):
    """Build the top-level worker identity from the validated rank environment."""
    if type(tp) is not int or tp not in TP_SIZES:
        raise ValueError("Expected TP2 worker")
    gate = f"tp{tp}"
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": gate,
        "kind": "worker",
        "status": "failed",
        "failure": None,
        "tp": tp,
        "rank": environment["rank"],
        "local_rank": environment["local_rank"],
        "world_size": environment["world_size"],
        "local_world_size": environment["local_world_size"],
        "allocation": environment["allocation"],
        "distributed": environment["distributed"],
    }


def worker(tp, output):
    if tp not in TP_SIZES:
        raise ValueError("Expected TP2 worker")
    gate = f"tp{tp}"
    out = Path(output)
    rank = None
    rank_dir = None
    events = None
    identity = None
    stage = "environment"
    try:
        environment = validate_worker_environment(os.environ, tp=tp)
        export_effective_rocr(os.environ, environment["allocation"])
        rank = environment["rank"]
        out.mkdir(parents=True, exist_ok=True)
        rank_dir = out / f"rank-{rank}"
        if rank_dir.exists():
            raise FileExistsError(f"Use a fresh worker rank directory: {rank_dir}")
        rank_dir.mkdir(parents=True)
        events = rank_dir / "events.jsonl"
        identity = worker_identity_record(environment, tp)
        append(events, {"event": "start", "gate": gate, "kind": "worker", "rank": rank})
        append(events, {"event": "progress", "gate": gate, "stage": "allocation"})
        stage = "provenance"
        identity["provenance"] = validate_provenance(os.environ)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "runtime"
        host_metadata = collect_host_metadata()
        import torch

        identity["runtime"] = collect_runtime_identity(torch, host_metadata)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "device"
        device = collect_worker_device_identity(torch, rank, tp, environment, rank_dir / "raw")
        save(rank_dir / "device.json", device)
        identity["device"] = device
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "collectives"
        cases = _exercise_collectives(torch, rank, tp)
        save(
            rank_dir / "collectives.json",
            {"schema_version": SCHEMA_VERSION, "tp": tp, "rank": rank, "cases": cases},
        )
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        if not all(case["exact"] for case in cases):
            raise ValueError(f"Collective mismatch on rank {rank}")
        stage = "attention"
        attention = _exercise_attention(torch, rank)
        save(
            rank_dir / "attention.json",
            {"schema_version": SCHEMA_VERSION, "tp": tp, "rank": rank, "cases": attention},
        )
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        if not all(case["passed"] for case in attention):
            raise ValueError(f"Paged attention mismatch on rank {rank}")
        identity["status"] = "complete"
        identity["failure"] = None
        append(events, {"event": "complete", "status": "complete"})
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        print(f"TP worker rank {rank} failed at {stage}: {failure}", file=sys.stderr)
        if identity is not None:
            identity["status"] = "failed"
            identity["failure"] = failure
            if events is not None:
                append(
                    events,
                    {"event": "failed", "status": "failed", "stage": stage, "failure": failure},
                )
            save(rank_dir / "identity.json", identity)
            _write_manifest(rank_dir, gate)
        return 1
    save(rank_dir / "identity.json", identity)
    _write_manifest(rank_dir, gate)
    return 0


def _free_loopback_port():
    while True:
        with socket.socket() as port_check:
            port_check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            port_check.bind(("127.0.0.1", 0))
            port = port_check.getsockname()[1]
        if port != 18080:
            return port


def _server_env(out, base):
    env = dict(base)
    env.update(PINNED_SERVER_ENV_VALUES)
    env["VLLM_CDNA2_EVIDENCE_DIR"] = str(Path(out).resolve())
    for key in FORBIDDEN_SERVER_ENV:
        env.pop(key, None)
    return env


def _mark_phase(out, start_id, phase):
    save(
        Path(out) / "draft-phase.json",
        {"start_id": start_id, "phase": phase, "observe_requested_steps": True},
    )


def _http_json(base, path, body=None, timeout=120):
    request = urllib.request.Request(
        base + path,
        json.dumps(body).encode("utf-8") if body is not None else None,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as stream:
        payload = stream.read()
        return json.loads(payload) if payload else None


def _completion_request(base, prompt, cap, timeout=REQUEST_TIMEOUT_SECONDS):
    body = {
        "model": "mini-campaign",
        "prompt": list(prompt),
        "max_tokens": cap,
        "temperature": 0,
        "seed": 7,
        "ignore_eos": True,
        "stream": True,
        "add_special_tokens": False,
        "skip_special_tokens": False,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    ids = []
    events = []
    times = []
    prompt_ids = usage = finish = None
    done = False
    error = None
    try:
        request = urllib.request.Request(
            base + "/v1/completions",
            json.dumps(body).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(payload)
                if chunk.get("error"):
                    raise ValueError(str(chunk["error"]))
                for choice in chunk.get("choices", []):
                    if choice.get("index") != 0 or finish is not None or usage is not None:
                        raise ValueError("Unexpected completion stream choice")
                    if choice.get("prompt_token_ids") is not None:
                        if prompt_ids is not None or choice["prompt_token_ids"] != list(prompt):
                            raise ValueError("Completion prompt token sequence changed")
                        prompt_ids = choice["prompt_token_ids"]
                    part = choice.get("token_ids") or []
                    if part:
                        now = time.perf_counter()
                        if any(type(token) is not int or not 0 <= token < 200058 for token in part):
                            raise ValueError("Invalid completion token ID")
                        events.append((now, len(part)))
                        times.append(now)
                        ids.extend(part)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                if chunk.get("usage"):
                    if not finish or usage is not None:
                        raise ValueError("Premature or repeated completion usage")
                    usage = chunk["usage"]
        if not done:
            raise ValueError("Missing completion stream terminator")
        end = time.perf_counter()
    except Exception as exc:
        end = time.perf_counter()
        error = f"{type(exc).__name__}: {exc}"
    first = times[0] if times else None
    last = times[-1] if times else None
    complete = (
        error is None
        and done
        and prompt_ids == list(prompt)
        and finish == "length"
        and len(ids) == cap
        and isinstance(usage, dict)
        and usage.get("prompt_tokens") == len(prompt)
        and usage.get("completion_tokens") == len(ids)
        and bool(events)
    )
    if not complete and error is None:
        error = "Incomplete fixed-cap completion response"
    return {
        "prompt_token_ids": list(prompt),
        "input_tokens": len(prompt),
        "cap": cap,
        "output_token_ids": ids,
        "completion_tokens": len(ids),
        "finish_reason": finish,
        "done": done,
        "status": "pass" if complete else "failed",
        "error": error,
        "first_event_tokens": events[0][1] if events else 0,
        "token_events": len(events),
        "start": start,
        "first": first if first is not None else start,
        "last": last if last is not None else (first if first is not None else start),
        "end": end,
        "ttft_s": first - start if first is not None else None,
        "tpot_s": (last - first) / (len(ids) - 1)
        if first is not None and last is not None and len(ids) > 1 and len(events) > 1
        else None,
    }


def _run_completion_cohort(base, cohort, concurrency, repeat_base):
    barrier = threading.Barrier(concurrency, timeout=60)

    def send(slot):
        case = f"{cohort}-{slot}"
        prompt_name = f"{repeat_base}-{slot}" if repeat_base else case
        prompt = synthetic_prompt(prompt_name)
        barrier.wait()
        row = _completion_request(base, prompt, CAP_LENGTH)
        row.update(
            case=case,
            cohort=cohort,
            concurrency=concurrency,
            repeat_of=f"{repeat_base}-{slot}" if repeat_base else None,
            slot=slot,
        )
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(send, range(concurrency)))
    return sorted(results, key=lambda row: row["slot"])


class _MemorySampler:
    def __init__(self, out):
        self.path = Path(out) / "hbm.jsonl"
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            try:
                append(self.path, dict(time=time.time(), **telemetry.snapshot()))
            except OSError:
                pass
            self.stop_event.wait(1.0)

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5)


def _prepare_tp_output(out, tp):
    if tp not in TP_SIZES:
        raise ValueError("Expected TP2")
    if out.exists():
        if not out.is_dir():
            raise FileExistsError(f"Use a fresh TP evidence directory: {out}")
        existing = {path.name for path in out.iterdir()}
        if not existing <= {"worker"}:
            raise FileExistsError(f"Use a fresh TP evidence directory except worker phase: {out}")
    else:
        out.mkdir(parents=True)


PROCESS_TERM_TIMEOUT_SECONDS = 30.0
PROCESS_KILL_TIMEOUT_SECONDS = 10.0


def _process_group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_process_group(
    process,
    *,
    term_timeout=PROCESS_TERM_TIMEOUT_SECONDS,
    kill_timeout=PROCESS_KILL_TIMEOUT_SECONDS,
):
    """Signal the recorded process group, escalating after bounded waits."""
    pgid = process.pid
    for sig, timeout in ((signal.SIGTERM, term_timeout), (signal.SIGKILL, kill_timeout)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + timeout
        while True:
            process.poll()
            if not _process_group_alive(pgid):
                process.poll()
                return process.returncode
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    process.poll()
    raise RuntimeError(f"Process group {pgid} did not exit after SIGKILL")


def tp_gate(tp, model, output, reference=None, inventory=None):
    if tp not in TP_SIZES:
        raise ValueError("Expected TP2 gate")
    gate = f"tp{tp}"
    out = Path(output)
    _prepare_tp_output(out, tp)
    events = out / "events.jsonl"
    identity = {
        "schema_version": SCHEMA_VERSION,
        "gate": gate,
        "kind": "engine",
        "status": "failed",
        "failure": None,
        "tp": tp,
    }
    append(events, {"event": "start", "gate": gate})
    stage = "allocation"
    try:
        allocation = validate_allocation(os.environ, gate=gate)
        export_effective_rocr(os.environ, allocation)
        identity["allocation"] = allocation
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "provenance"
        identity["provenance"] = validate_provenance(os.environ)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "runtime"
        host_metadata = collect_host_metadata()
        import torch

        identity["runtime"] = collect_runtime_identity(torch, host_metadata)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "checkpoint"
        identity["checkpoint"] = verify_checkpoint(model)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "devices"
        identity["devices"] = collect_tp_devices(torch, tp)
        probe = dict(identity, status="complete", failure=None)
        identity_summary = validate_tp_identity(probe, gate)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "worker"
        worker_summary = validate_worker_phase(
            out / "worker",
            gate,
            root_provenance=identity["provenance"],
            root_runtime=identity_summary["runtime"],
            root_devices=identity_summary["devices"],
        )
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "placement"
        placement = validate_tp2_placement(worker_summary, inventory)
        save(out / "placement.json", placement)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "server"
        from vllm_cdna2.models.inkling2_mini import dspark_observe as obs

        start_id = uuid.uuid4().hex
        obs.arm_native(out, start_id)
        _mark_phase(out, start_id, "startup")
        port = _free_loopback_port()
        command = expected_server_command(tp, port)
        save(out / "server-command.json", command)
        env = _server_env(out, os.environ)
        save(out / "server-config.json", server_config_record(command, tp, env))
        logs_dir = out / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / "server.log"
        base = f"http://127.0.0.1:{port}"
        process = None
        log_handle = None
        sampler = _MemorySampler(out)
        try:
            log_handle = log_path.open("w", encoding="utf-8")
            sampler.start()
            process = subprocess.Popen(
                command,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            started = time.monotonic()
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Mini exited during startup; see logs/server.log")
                try:
                    _http_json(base, "/health", timeout=2)
                except (OSError, ValueError):
                    if time.monotonic() - started > STARTUP_TIMEOUT_SECONDS:
                        raise TimeoutError("Mini startup deadline") from None
                    time.sleep(2)
                else:
                    break
            save(out / "startup.json", {"seconds": time.monotonic() - started})
            append(events, {"event": "progress", "gate": gate, "stage": "server_ready"})
            stage = "requests"
            collected = []
            from vllm_cdna2.models.inkling2_mini.dspark_observe import wait_for_returns

            for index, (cohort, concurrency, repeat_base) in enumerate(COHORT_SPECS):
                phase = f"measured-{index}"
                _mark_phase(out, start_id, phase)
                batch = _run_completion_cohort(base, cohort, concurrency, repeat_base)
                for row in batch:
                    row["phase"] = phase
                collected.extend(batch)
                save_rows(out / "requests.jsonl", collected)
                wait_for_returns(out, phase, timeout=60, native_size=concurrency)
            append(events, {"event": "progress", "gate": gate, "stage": stage})
            time.sleep(GRAPH_DRAIN_SECONDS)
        finally:
            try:
                if process is not None:
                    stop_process_group(process)
            finally:
                if log_handle is not None:
                    log_handle.close()
                sampler.stop()
        stage = "receipts"
        validate_engine_receipts(out, gate, identity_summary)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "draft"
        draft_summary = analyze_draft_evidence(out, tp)
        save(out / "draft-evidence.json", draft_summary)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "completion"
        records = rows(out / "requests.jsonl")
        summary = completion_summary(records)
        save(out / "completion-gate.json", summary)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "graphs"
        graphs = build_graph_summary(out, tp)
        save(out / "graphs.json", graphs)
        if not graphs["observed"]:
            raise ValueError("Missing target FULL replay counts")
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "memory"
        memory = build_memory_record(out, worker_summary)
        save(out / "memory.json", memory)
        if memory.get("available") and memory.get("missing"):
            raise ValueError("Incomplete per-rank HBM mapping")
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "parity"
        parity = build_parity_record(out, records, reference)
        save(out / "parity.json", parity)
        if parity["status"] == "mismatch":
            raise ValueError("TP1 reference parity mismatch")
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        validate_worker_phase(
            out / "worker",
            gate,
            root_provenance=identity["provenance"],
            root_runtime=identity_summary["runtime"],
            root_devices=identity_summary["devices"],
        )
        if validate_tp2_placement(worker_summary, inventory) != placement:
            raise ValueError("TP2 placement evidence changed during validation")
        if read(out / "placement.json") != placement:
            raise ValueError("TP2 placement evidence mismatch")
        validate_engine_receipts(out, gate, identity_summary)
        if analyze_draft_evidence(out, tp) != draft_summary:
            raise ValueError("Draft evidence changed during validation")
        if completion_summary(records) != summary:
            raise ValueError("Completion evidence changed during validation")
        validate_graphs(out, tp)
        validate_memory(out, gate, worker_summary)
        validate_parity(out, records)
        identity["status"] = "complete"
        identity["failure"] = None
        append(events, {"event": "complete", "status": "complete"})
        rc = 0
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        identity["status"] = "failed"
        identity["failure"] = failure
        append(
            events,
            {"event": "failed", "status": "failed", "stage": stage, "failure": failure},
        )
        print(f"TP{tp} gate failed at {stage}: {failure}", file=sys.stderr)
        rc = 1
    save(out / "identity.json", identity)
    _write_manifest(out, gate)
    return rc


def validate_tp_identity(record, gate):
    if gate not in TP_GATES:
        raise ValueError(f"Expected a TP gate, got {gate}")
    tp = gate_gpu_count(gate)
    if not isinstance(record, dict):
        raise ValueError("Missing identity.json")
    if record.get("schema_version") != SCHEMA_VERSION or record.get("gate") != gate:
        raise ValueError("Invalid TP identity schema")
    if record.get("kind") != "engine":
        raise ValueError("Unexpected TP identity kind")
    if record.get("tp") != tp:
        raise ValueError("TP identity gate mismatch")
    if record.get("status") != "complete":
        raise ValueError(f"TP gate status is {record.get('status')!r}")
    if record.get("failure") is not None:
        raise ValueError("Complete TP gate records a failure")
    allocation = record.get("allocation")
    if not isinstance(allocation, dict) or not isinstance(allocation.get("env"), dict):
        raise ValueError("Missing allocation record")
    host = allocation.get("hostname")
    if allocation_error(allocation["env"], host, gate=gate) is not None:
        raise ValueError("Invalid allocation record")
    expected_allocation = validate_allocation(allocation["env"], host, gate=gate)
    for key in ("job_id", "partition", "hostname", "gpu_mask", "gpu_ids", "placement"):
        if allocation.get(key) != expected_allocation.get(key):
            raise ValueError(f"Allocation {key} mismatch")
    if allocation.get("partition") != EXPECTED_PARTITION or host != EXPECTED_HOSTNAME:
        raise ValueError("Allocation host or partition mismatch")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Missing provenance pins")
    for field, (_, pattern) in PROVENANCE_KEYS.items():
        value = provenance.get(field)
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise ValueError(f"Invalid provenance {field}")
    checkpoint = validate_checkpoint(record.get("checkpoint"))
    runtime_summary = validate_runtime(record.get("runtime"))
    devices = validate_tp_devices(record.get("devices"), tp)
    return {
        "job_id": allocation["job_id"],
        "partition": allocation["partition"],
        "hostname": host,
        "tp": tp,
        "gate": gate,
        "head_sha": provenance["head_sha"],
        "source_sha256": provenance["source_sha256"],
        "sif_sha256": provenance["sif_sha256"],
        "wheel_sha256": provenance["wheel_sha256"],
        "checkpoint": checkpoint,
        "runtime": runtime_summary,
        "site_hash": record["runtime"]["site_hash"],
        "devices": devices,
        "allocation": {
            "gpu_count": allocation["gpu_count"],
            "gpu_mask": allocation["gpu_mask"],
            "gpu_ids": allocation["gpu_ids"],
            "placement": allocation["placement"],
            "env": dict(allocation["env"]),
        },
    }


def _require_hex(value, label):
    if not isinstance(value, str) or HEX64.fullmatch(value) is None:
        raise ValueError(f"Invalid {label}")


def _validate_joint_receipt(record, tp, rank):
    if not isinstance(record, dict):
        raise ValueError(f"Missing rank-{rank}/joint.json")
    expected = expected_joint_receipt(tp, rank)
    layout = record.get("layout")
    if not isinstance(layout, dict) or layout != expected["layout"]:
        raise ValueError(f"Unexpected rank-{rank} joint layout")
    for kind, shape in layout.items():
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or shape[0] != expected["layout"][kind][0]
            or not isinstance(shape[1], list)
            or shape[1] != expected["layout"][kind][1]
        ):
            raise ValueError(f"Unexpected rank-{rank} {kind} KV geometry")
    for field, value in expected.items():
        if field == "layout":
            continue
        if record.get(field) != value or type(record.get(field)) is not type(value):
            raise ValueError(f"Unexpected rank-{rank} joint {field}")
    if record.get("bound") != expected["bound"]:
        raise ValueError(f"Unexpected rank-{rank} cache counts")
    return {
        "rank": rank,
        "target": record["target"],
        "sampler": record["sampler"],
        "rejection": record["rejection"],
        "bound": record["bound"],
        "layout": record["layout"],
        "status": record["status"],
        "tp": tp,
    }


def validate_worker_device(record, gate, rank, allocation):
    if not isinstance(record, dict):
        raise ValueError(f"Missing rank-{rank} device identity")
    if record.get("index") != rank or record.get("rocr_index") != rank:
        raise ValueError(f"Rank-{rank} device index mismatch")
    if record.get("placement") != allocation["gpu_ids"][rank]:
        raise ValueError(f"Rank-{rank} placement mismatch")
    if record.get("arch") != "gfx90a" or record.get("supported") is not True:
        raise ValueError(f"Rank-{rank} device is not a supported gfx90a die")
    if type(record.get("bytes")) is not int or record["bytes"] <= 0:
        raise ValueError(f"Rank-{rank} device memory is invalid")
    if not isinstance(record.get("name"), str) or "MI250" not in record["name"]:
        raise ValueError(f"Rank-{rank} device is not an MI250 die")
    bdf = normalize_bdf(record.get("bdf"))
    if bdf is None:
        raise ValueError(f"Rank-{rank} device BDF is missing or malformed")
    env = record.get("env")
    if not isinstance(env, dict):
        raise ValueError(f"Rank-{rank} device environment is missing")
    for key in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_GPUS", "SLURM_GPUS_ON_NODE"):
        if env.get(key) != allocation["env"].get(key):
            raise ValueError(f"Rank-{rank} device environment differs from allocation")
    if env.get("ROCR_VISIBLE_DEVICES") != allocation["env"].get("ROCR_VISIBLE_DEVICES"):
        raise ValueError(f"Rank-{rank} ROCr visibility differs from allocation")
    return {
        "rank": rank,
        "placement": record["placement"],
        "name": record["name"],
        "arch": record["arch"],
        "bytes": record["bytes"],
        "bdf": bdf,
        "rocr_visible_devices": env.get("ROCR_VISIBLE_DEVICES"),
    }


def validate_worker_identity(record, gate, rank, root_provenance=None, root_runtime=None, root_devices=None):
    tp = gate_gpu_count(gate)
    if not isinstance(record, dict):
        raise ValueError(f"Missing rank-{rank} identity")
    if record.get("schema_version") != SCHEMA_VERSION or record.get("gate") != gate:
        raise ValueError(f"Invalid rank-{rank} schema")
    if record.get("kind") != "worker":
        raise ValueError(f"Invalid rank-{rank} kind")
    if record.get("status") != "complete":
        raise ValueError(f"Rank-{rank} status is {record.get('status')!r}")
    if record.get("failure") is not None:
        raise ValueError(f"Complete rank-{rank} records a failure")
    if record.get("tp") != tp or record.get("rank") != rank:
        raise ValueError(f"Rank-{rank} TP identity mismatch")
    if (
        record.get("local_rank") != rank
        or record.get("world_size") != tp
        or record.get("local_world_size") != tp
    ):
        raise ValueError(f"Rank-{rank} distributed identity mismatch")
    allocation = record.get("allocation")
    if not isinstance(allocation, dict) or not isinstance(allocation.get("env"), dict):
        raise ValueError(f"Rank-{rank} allocation missing")
    host = allocation.get("hostname")
    if allocation_error(allocation["env"], host, gate=gate) is not None:
        raise ValueError(f"Rank-{rank} allocation invalid")
    expected_allocation = validate_allocation(allocation["env"], host, gate=gate)
    for key in ("job_id", "partition", "hostname", "gpu_mask", "gpu_ids", "placement"):
        if allocation.get(key) != expected_allocation.get(key):
            raise ValueError(f"Rank-{rank} allocation {key} mismatch")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"Rank-{rank} provenance missing")
    for field, (_, pattern) in PROVENANCE_KEYS.items():
        value = provenance.get(field)
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise ValueError(f"Rank-{rank} provenance {field} invalid")
        if root_provenance is not None and value != root_provenance.get(field):
            raise ValueError(f"Rank-{rank} provenance differs from engine")
    runtime_summary = validate_runtime(record.get("runtime"))
    if root_runtime is not None and runtime_summary != root_runtime:
        raise ValueError(f"Rank-{rank} runtime differs from engine")
    device_summary = validate_worker_device(record.get("device"), gate, rank, expected_allocation)
    if root_devices is not None:
        if rank >= len(root_devices):
            raise ValueError(f"Rank-{rank} has no engine device identity")
        root = root_devices[rank]
        device = record["device"]
        if (
            root.get("index") != rank
            or root.get("arch") != device.get("arch")
            or root.get("name") != device.get("name")
            or root.get("bytes") != device.get("bytes")
        ):
            raise ValueError(f"Rank-{rank} device differs from engine identity")
    return {
        **device_summary,
        "allocation": expected_allocation,
        "runtime": runtime_summary,
        "provenance": {key: provenance[key] for key in PROVENANCE_KEYS if key in provenance},
    }


def validate_collectives(record, tp, rank):
    if not isinstance(record, dict):
        raise ValueError(f"Missing rank-{rank} collective evidence")
    if record.get("schema_version") != SCHEMA_VERSION or record.get("tp") != tp:
        raise ValueError(f"Invalid rank-{rank} collective schema")
    if record.get("rank") != rank:
        raise ValueError(f"Rank-{rank} collective identity mismatch")
    cases = record.get("cases")
    expected_specs = collective_case_specs(tp)
    if not isinstance(cases, list) or len(cases) != len(expected_specs):
        raise ValueError(f"Incomplete rank-{rank} collective cases")
    for case, (expected_dtype, stage) in zip(cases, expected_specs, strict=True):
        if not isinstance(case, dict):
            raise ValueError(f"Malformed rank-{rank} collective case")
        try:
            dtype = canonical_collective_dtype(case.get("dtype"))
        except ValueError as exc:
            raise ValueError(f"Invalid rank-{rank} collective dtype") from exc
        if dtype != expected_dtype or case.get("stage") != stage:
            raise ValueError(f"Unexpected rank-{rank} collective order or stage")
        if (
            case.get("shape") != [COLLECTIVE_LANES]
            or case.get("logical_lanes") != COLLECTIVE_LOGICAL_LANES
            or case.get("padded_lanes") != COLLECTIVE_PADDED_LANES
        ):
            raise ValueError(f"Unexpected rank-{rank} collective geometry")
        values = collective_values(tp, rank, stage)
        expected = [float(value) for value in collective_expected(tp, stage)]
        if case.get("input") != values or case.get("expected") != expected:
            raise ValueError(f"Rank-{rank} collective input or expected sum mismatch")
        observed = case.get("observed")
        if (
            not isinstance(observed, list)
            or len(observed) != COLLECTIVE_LANES
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in observed)
            or [float(value) for value in observed] != expected
        ):
            raise ValueError(f"Rank-{rank} collective observed sum mismatch")
        if case.get("exact") is not True:
            raise ValueError(f"Rank-{rank} collective did not verify exactly")
    return {
        "rank": rank,
        "cases": len(cases),
        "dtypes": list(COLLECTIVE_DTYPES),
        "stages": list(COLLECTIVE_STAGES),
    }


def validate_attention(record, tp, rank):
    if not isinstance(record, dict):
        raise ValueError(f"Missing rank-{rank} attention evidence")
    if record.get("schema_version") != SCHEMA_VERSION or record.get("tp") != tp:
        raise ValueError(f"Invalid rank-{rank} attention schema")
    if record.get("rank") != rank:
        raise ValueError(f"Rank-{rank} attention identity mismatch")
    cases = record.get("cases")
    if not isinstance(cases, list) or len(cases) != len(PAGED_ATTENTION_CASES):
        raise ValueError(f"Incomplete rank-{rank} attention cases")
    for case, (page, splits, window) in zip(cases, PAGED_ATTENTION_CASES, strict=True):
        if not isinstance(case, dict):
            raise ValueError(f"Malformed rank-{rank} attention case")
        if (case.get("page"), case.get("splits"), case.get("window")) != (page, splits, window):
            raise ValueError(f"Unexpected rank-{rank} attention case order")
        expected = attention_expected_values(page, splits, window)
        observed = case.get("observed")
        if (
            case.get("expected") != expected
            or not isinstance(observed, list)
            or len(observed) != len(expected)
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in observed)
            or [float(value) for value in observed] != expected
        ):
            raise ValueError(f"Rank-{rank} attention expected/observed mismatch")
        if case.get("null_page_zero") is not True or case.get("passed") is not True:
            raise ValueError(f"Rank-{rank} attention null-page or boundary check failed")
    return {"rank": rank, "cases": len(cases), "passed": True}


def validate_worker_phase(worker_dir, gate, *, root_provenance=None, root_runtime=None, root_devices=None):
    worker_dir = Path(worker_dir)
    tp = gate_gpu_count(gate)
    if not worker_dir.is_dir():
        raise ValueError("Missing TP worker phase evidence")
    names = sorted(path.name for path in worker_dir.iterdir())
    expected = sorted(f"rank-{rank}" for rank in range(tp))
    if names != expected:
        raise ValueError("Missing or unexpected TP worker rank directories")
    summaries = []
    bdfs = []
    for rank in range(tp):
        rank_dir = worker_dir / f"rank-{rank}"
        validate_manifest(rank_dir, gate)
        manifest = read(rank_dir / "manifest.json")
        required = {"identity.json", "device.json", "collectives.json", "attention.json", "events.jsonl"}
        if not required <= set(manifest.get("files", {})):
            raise ValueError(f"Rank-{rank} worker manifest is incomplete")
        identity = read(rank_dir / "identity.json")
        summary = validate_worker_identity(
            identity,
            gate,
            rank,
            root_provenance=root_provenance,
            root_runtime=root_runtime,
            root_devices=root_devices,
        )
        device = read(rank_dir / "device.json")
        if device != identity.get("device"):
            raise ValueError(f"Rank-{rank} device evidence differs from identity")
        validate_events(rank_dir, identity.get("status"))
        validate_collectives(read(rank_dir / "collectives.json"), tp, rank)
        validate_attention(read(rank_dir / "attention.json"), tp, rank)
        bdf = summary["bdf"]
        if bdf in bdfs:
            raise ValueError("Duplicate worker BDF across ranks")
        bdfs.append(bdf)
        summaries.append(summary)
    return {
        "ranks": summaries,
        "bdfs": bdfs,
        "placements": [item["placement"] for item in summaries],
        "collectives": list(COLLECTIVE_DTYPES),
        "attention_cases": len(PAGED_ATTENTION_CASES),
    }


def expected_server_command(tp, port):
    if tp != 2:
        raise ValueError("Expected TP2")
    from vllm_cdna2 import serve

    try:
        command = list(serve.mini_dspark_command("greedy", 4096, bundled=True, tp=tp))
    except TypeError:
        # #327 owns the TP-aware serve signature; the TP2 4K command only changes the TP flag.
        command = list(serve.mini_dspark_command("greedy", 4096, bundled=True))
        index = command.index("--tensor-parallel-size")
        command[index + 1] = "2"
    index = command.index("--port")
    command[index + 1] = str(port)
    return command


def server_command_config(command, tp):
    if not isinstance(command, list) or not command or any(not isinstance(part, str) for part in command):
        raise ValueError("Malformed server command")
    expected = expected_server_command(tp, 18080)
    port_index = command.index("--port") if "--port" in command else -1
    expected_index = expected.index("--port")
    if port_index < 0 or port_index + 1 >= len(command):
        raise ValueError("Missing server port")
    try:
        port = int(command[port_index + 1])
    except ValueError as exc:
        raise ValueError("Invalid server port") from exc
    if not 1024 <= port <= 65535:
        raise ValueError("Invalid isolated loopback port")
    normalized = list(command)
    normalized[port_index + 1] = "<port>"
    reference = list(expected)
    reference[expected_index + 1] = "<port>"
    if normalized != reference:
        raise ValueError("Server command differs from the pinned Mini DSpark command")

    def flag(flag_name):
        index = command.index(flag_name)
        if index + 1 >= len(command):
            raise ValueError(f"Missing value for {flag_name}")
        return command[index + 1]

    host = flag("--host")
    if host != "127.0.0.1":
        raise ValueError("Server must bind loopback 127.0.0.1")
    spec = json.loads(flag("--speculative-config"))
    compilation = json.loads(flag("--compilation-config"))
    if (
        spec.get("model") != "/model"
        or spec.get("method") != "dspark"
        or spec.get("num_speculative_tokens") != 7
        or spec.get("draft_sample_method") != "greedy"
        or spec.get("rejection_sample_method") != "standard"
        or spec.get("use_local_argmax_reduction") is not False
        or spec.get("kv_cache_dtype") != "bfloat16"
        or spec.get("attention_backend") != "TRITON_ATTN"
    ):
        raise ValueError("Unexpected Mini DSpark speculative configuration")
    if (
        compilation.get("mode") != 0
        or compilation.get("cudagraph_mode") != "FULL_DECODE_ONLY"
        or compilation.get("prefill_cudagraph_capture_token_sizes") != []
        or compilation.get("decode_cudagraph_capture_request_sizes") != [1, 2, 3, 4]
    ):
        raise ValueError("Unexpected decode-only graph configuration")
    return {
        "tp": tp,
        "sampler": "greedy",
        "max_model_len": 4096,
        "bundled": True,
        "host": host,
        "port": port,
        "prefix_cache": False,
        "kv_cache_dtype": "bfloat16",
        "disable_custom_all_reduce": True,
        "mode": compilation["mode"],
        "cudagraph_mode": compilation["cudagraph_mode"],
        "prefill_cudagraph_capture_token_sizes": compilation["prefill_cudagraph_capture_token_sizes"],
        "decode_cudagraph_capture_request_sizes": compilation["decode_cudagraph_capture_request_sizes"],
        "speculative": spec,
    }


def server_config_record(command, tp, env):
    fields = server_command_config(command, tp)
    fields.update(
        schema_version=SCHEMA_VERSION,
        env={key: env.get(key) for key in PINNED_SERVER_ENV_KEYS},
        forbidden_env={key: env.get(key) for key in FORBIDDEN_SERVER_ENV},
    )
    return fields


def validate_server_evidence(evidence_dir, gate):
    evidence_dir = Path(evidence_dir)
    tp = gate_gpu_count(gate)
    command_path = evidence_dir / "server-command.json"
    config_path = evidence_dir / "server-config.json"
    if not command_path.is_file():
        raise ValueError("Missing server-command.json")
    if not config_path.is_file():
        raise ValueError("Missing server-config.json")
    command = read(command_path)
    recorded = read(config_path)
    expected = server_command_config(command, tp)
    if not isinstance(recorded, dict):
        raise ValueError("Malformed server-config.json")
    for key, value in expected.items():
        if recorded.get(key) != value:
            raise ValueError(f"Server config {key} mismatch")
    env = recorded.get("env")
    if not isinstance(env, dict):
        raise ValueError("Missing server environment evidence")
    for key, value in PINNED_SERVER_ENV_VALUES.items():
        if env.get(key) != value:
            raise ValueError(f"Server environment is not pinned: {key}")
    evidence_value = env.get("VLLM_CDNA2_EVIDENCE_DIR")
    if not isinstance(evidence_value, str) or not evidence_value.strip():
        raise ValueError("Server evidence directory is not set")
    for key in FORBIDDEN_SERVER_ENV:
        if env.get(key) is not None:
            raise ValueError(f"Forbidden server override set: {key}")
    forbidden = recorded.get("forbidden_env")
    if (
        not isinstance(forbidden, dict)
        or set(forbidden) != set(FORBIDDEN_SERVER_ENV)
        or any(value is not None for value in forbidden.values())
    ):
        raise ValueError("Fusion or diagnostic override evidence is invalid")
    return expected


def synthetic_prompt(name, length=PROMPT_TOKENS):
    if not isinstance(name, str) or not name or type(length) is not int or length < 1 or length > 4064:
        raise ValueError("Invalid synthetic prompt request")
    state = int(digest(name)[:8], 16) & 0xFFFFFFFF
    tokens = []
    for _ in range(length):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        tokens.append(100 + (state % 199000))
    return tokens


def completion_summary(records):
    if not isinstance(records, list) or not records:
        raise ValueError("Missing completion requests")
    cases = {}
    repeats = {}
    cohorts = {}
    positions = {}
    repeat_checks = []
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError("Malformed completion record")
        case = row.get("case")
        cohort = row.get("cohort")
        if not isinstance(case, str) or not case or case in cases:
            raise ValueError("Invalid or duplicate completion case")
        if not isinstance(cohort, str) or not cohort:
            raise ValueError("Missing completion cohort")
        concurrency = row.get("concurrency")
        if type(concurrency) is not int or concurrency not in (1, 4):
            raise ValueError("Invalid completion concurrency")
        prompt = row.get("prompt_token_ids")
        if (
            not isinstance(prompt, list)
            or len(prompt) != row.get("input_tokens")
            or not 1 <= len(prompt) <= 4064
            or any(type(token) is not int or not 0 <= token < 200058 for token in prompt)
        ):
            raise ValueError("Invalid completion prompt tokens")
        cap = row.get("cap")
        if type(cap) is not int or cap < 1 or len(prompt) + cap > 4096:
            raise ValueError("Invalid completion cap for the 4K profile")
        output = row.get("output_token_ids")
        finish_reason = row.get("finish_reason")
        if (
            row.get("status") != "pass"
            or row.get("done") is not True
            or row.get("error") is not None
            or finish_reason != "length"
            or not isinstance(output, list)
            or len(output) != cap
            or row.get("completion_tokens") != cap
            or any(type(token) is not int or not 0 <= token < 200058 for token in output)
            or row.get("first_event_tokens") != 1
            or type(row.get("token_events")) is not int
            or row["token_events"] < 1
        ):
            raise ValueError("Incomplete completion cap or stop evidence")
        for key in ("start", "first", "last", "end"):
            if type(row.get(key)) not in (int, float) or not math.isfinite(row[key]):
                raise ValueError("Invalid completion timing evidence")
        if not 0 <= row["start"] <= row["first"] <= row["last"] <= row["end"]:
            raise ValueError("Completion timing order mismatch")
        if cap > 1 and not row["first"] < row["last"]:
            raise ValueError("Completion stream did not span decode")
        key = (tuple(prompt), cap)
        identity = (tuple(output), finish_reason)
        if key in repeats and repeats[key] != identity:
            raise ValueError("Non-deterministic repeated completion")
        repeats[key] = identity
        group = cohorts.setdefault(cohort, {"concurrency": concurrency, "cap": cap, "cases": []})
        if group["concurrency"] != concurrency or group["cap"] != cap:
            raise ValueError("Mixed cohort concurrency or cap")
        group["cases"].append(case)
        repeat_of = row.get("repeat_of")
        if repeat_of is not None:
            if not isinstance(repeat_of, str) or repeat_of not in cases:
                raise ValueError("Repeat references a missing earlier case")
            target = cases[repeat_of]
            if (
                target["prompt_token_ids"] != prompt
                or target["cap"] != cap
                or target["output_token_ids"] != output
                or target["finish_reason"] != finish_reason
            ):
                raise ValueError("Repeat or recovery output differed")
            repeat_checks.append({"case": case, "repeat_of": repeat_of, "matches": True})
        cases[case] = row
        positions[case] = index
    cohort_records = []
    for name, group in cohorts.items():
        if len(group["cases"]) != group["concurrency"]:
            raise ValueError("Incomplete C1 or C4 completion cohort")
        prompts = {tuple(cases[case]["prompt_token_ids"]) for case in group["cases"]}
        if len(prompts) != len(group["cases"]):
            raise ValueError("Duplicate prompt within a completion cohort")
        cohort_records.append(
            {
                "name": name,
                "concurrency": group["concurrency"],
                "cap": group["cap"],
                "cases": group["cases"],
            }
        )
    if not any(item["concurrency"] == 1 for item in cohort_records) or not any(
        item["concurrency"] == 4 for item in cohort_records
    ):
        raise ValueError("Missing C1 or C4 completion cohort")
    if not repeat_checks:
        raise ValueError("Missing deterministic repeat or recovery evidence")
    recovery = False
    for check in repeat_checks:
        target_case = check["repeat_of"]
        repeat_pos = positions[check["case"]]
        target_pos = positions[target_case]
        target_concurrency = cases[target_case]["concurrency"]
        if target_pos < repeat_pos and target_concurrency == 1:
            if any(cases[other]["concurrency"] == 4 and positions[other] < repeat_pos for other in cases):
                recovery = True
    if not recovery:
        raise ValueError("Missing C1 recovery after a C4 cohort")
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "pass",
        "requests": len(records),
        "cohorts": cohort_records,
        "complete": True,
        "exact_caps": True,
        "stops": {"length": len(records)},
        "deterministic": True,
        "recovery": True,
        "repeat_checks": repeat_checks,
    }


def _rank_directories(evidence_dir, tp):
    """Validate and return per-rank DSpark evidence directories without mixing TP1 files."""
    evidence_dir = Path(evidence_dir)
    expected = [evidence_dir / f"rank-{rank}" for rank in range(tp)]
    if not all(path.is_dir() for path in expected):
        raise ValueError("Incomplete per-rank DSpark evidence")
    extra = sorted(
        path.name
        for path in evidence_dir.iterdir()
        if path.is_dir() and re.fullmatch(r"rank-[0-9]+", path.name) and path not in expected
    )
    if extra:
        raise ValueError("Unexpected per-rank DSpark evidence")
    for name in draft_evidence_root_files():
        if (evidence_dir / name).exists():
            raise ValueError("Mixed TP1 and per-rank DSpark evidence")
    return expected


def analyze_draft_evidence(evidence_dir, tp):
    from vllm_cdna2.models.inkling2_mini import draft_evidence

    evidence_dir = Path(evidence_dir)
    if tp not in TP_SIZES:
        raise ValueError("Expected TP2")
    marker_path = evidence_dir / "draft-observe.json"
    phase_path = evidence_dir / "draft-phase.json"
    schedule_path = evidence_dir / "draft-schedule.jsonl"
    if not marker_path.is_file() or not phase_path.is_file() or not schedule_path.is_file():
        raise ValueError("Missing DSpark observation evidence")
    marker = read(marker_path)
    if (
        not isinstance(marker, dict)
        or marker.get("version") != 3
        or marker.get("smoke") is not False
        or not isinstance(marker.get("start_id"), str)
        or not marker["start_id"]
    ):
        raise ValueError("Invalid DSpark native marker")
    start_id = marker["start_id"]
    phase_marker = read(phase_path)
    if (
        not isinstance(phase_marker, dict)
        or phase_marker.get("start_id") != start_id
        or not isinstance(phase_marker.get("phase"), str)
        or not phase_marker["phase"]
    ):
        raise ValueError("Stale DSpark phase marker")
    schedule = rows(schedule_path)
    if not schedule:
        raise ValueError("Empty DSpark scheduler evidence")
    issued, returned = [], []
    for event in schedule:
        if not isinstance(event, dict) or type(event.get("returned")) is not bool:
            raise ValueError("Malformed DSpark scheduler event")
        (returned if event["returned"] else issued).append(event)
    if not issued or len(issued) != len(returned):
        raise ValueError("Incomplete DSpark scheduler events")
    if [event.get("seq") for event in issued] != list(range(len(issued))):
        raise ValueError("Missing or reordered DSpark scheduler issues")
    if [event.get("seq") for event in returned] != list(range(len(returned))):
        raise ValueError("Missing or reordered DSpark scheduler returns")
    start_sha = digest(start_id)
    for event in schedule:
        if event.get("start_sha256") != start_sha:
            raise ValueError("Stale DSpark scheduler start")
        if not isinstance(event.get("phase"), str) or not event["phase"]:
            raise ValueError("Missing DSpark scheduler phase")
        slots = event.get("slots")
        if not isinstance(slots, list) or not slots:
            raise ValueError("Missing DSpark scheduler slots")
    for event in issued:
        if event.get("preempted") is not False or event.get("configured_steps") != 7:
            raise ValueError("Unexpected DSpark scheduler preemption or depth")
        if type(event.get("skip_drafts")) is not bool:
            raise ValueError("Missing DSpark skip-drafts evidence")
        for slot in event["slots"]:
            if not isinstance(slot, dict):
                raise ValueError("Malformed scheduled slot")
            _require_hex(slot.get("owner_sha256"), "scheduled owner")
            for key in ("prompt_tokens", "max_tokens", "output_tokens", "computed", "width", "incoming"):
                if type(slot.get(key)) is not int or slot[key] < 0:
                    raise ValueError(f"Invalid scheduled slot {key}")
            if slot["width"] <= 0 or slot["incoming"] > 7 or slot["prompt_tokens"] <= 0:
                raise ValueError("Invalid scheduled slot geometry")
            for key in ("placeholders", "pending_steps", "minimum"):
                if type(slot.get(key)) is not int or slot[key] < 0:
                    raise ValueError(f"Invalid scheduled slot {key}")
            for key in ("admitted", "unused", "intermediate", "cap_guaranteed"):
                if type(slot.get(key)) is not bool:
                    raise ValueError(f"Invalid scheduled slot {key}")
    for event in returned:
        for slot in event["slots"]:
            if not isinstance(slot, dict):
                raise ValueError("Malformed returned slot")
            _require_hex(slot.get("owner_sha256"), "returned owner")
            if (
                type(slot.get("retired")) is not bool
                or type(slot.get("sampled")) is not int
                or slot["sampled"] < 0
            ):
                raise ValueError("Invalid returned slot")
            for key in ("proposed", "verified"):
                value = slot.get(key)
                if value is not None and (type(value) is not int or not 0 <= value <= 7):
                    raise ValueError(f"Invalid returned slot {key}")
            if "computed" in slot and slot["computed"] is not None:
                if type(slot["computed"]) is not int or slot["computed"] < 0:
                    raise ValueError("Invalid returned computed position")

    directories = _rank_directories(evidence_dir, tp)
    rank_summaries = []
    first_signatures = None
    issue_phases = [event["phase"] for event in issued]
    for rank, rank_dir in enumerate(directories):
        calls_path = rank_dir / "draft-calls.jsonl"
        workers_path = rank_dir / "draft-worker.jsonl"
        execution_path = rank_dir / "draft-execution.json"
        for path in (calls_path, workers_path, execution_path):
            if not path.is_file():
                raise ValueError(f"Missing rank-{rank} DSpark worker evidence")
        calls = rows(calls_path)
        workers = rows(workers_path)
        if not calls or len(calls) != len(workers):
            raise ValueError(f"Incomplete rank-{rank} DSpark worker calls")
        if [row.get("seq") for row in calls] != list(range(len(calls))):
            raise ValueError(f"Missing or reordered rank-{rank} DSpark calls")
        if [row.get("seq") for row in workers] != list(range(len(workers))):
            raise ValueError(f"Missing or reordered rank-{rank} DSpark workers")
        execution = read(execution_path)
        if (
            not isinstance(execution, dict)
            or execution.get("speculator") != "MiniDSparkSpeculator"
            or execution.get("width") != 8
            or not isinstance(execution.get("modes"), list)
            or not execution["modes"]
            or execution["modes"] != sorted(set(execution["modes"]))
            or any(mode not in ("eager", "decode-graph") for mode in execution["modes"])
            or "decode-graph" not in execution["modes"]
        ):
            raise ValueError(f"Invalid rank-{rank} DSpark lifetime execution")
        call_signatures, worker_signatures = [], []
        graph_calls = 0
        for seq, (call, worker) in enumerate(zip(calls, workers, strict=True)):
            if not isinstance(call, dict) or not isinstance(worker, dict):
                raise ValueError(f"Malformed rank-{rank} DSpark call")
            if (
                call.get("start_id") != start_id
                or call.get("seq") != seq
                or not isinstance(call.get("phase"), str)
                or not call["phase"]
                or call.get("speculator") != "MiniDSparkSpeculator"
                or call.get("query_width") != 8
                or type(call.get("requested_steps")) is not int
                or call["requested_steps"] not in (0, 7)
            ):
                raise ValueError(f"Invalid rank-{rank} DSpark call identity")
            num_reqs = call.get("num_reqs")
            scheduled = call.get("scheduled")
            prefilling = call.get("is_prefilling")
            if (
                type(num_reqs) is not int
                or num_reqs < 1
                or not isinstance(scheduled, list)
                or len(scheduled) != num_reqs
                or any(type(value) is not int or value <= 0 for value in scheduled)
                or type(call.get("width")) is not int
                or call["width"] != sum(scheduled)
                or type(call.get("padded")) is not int
                or not call["width"] <= call["padded"] <= 512
                or type(call.get("draft_tokens")) is not int
                or not 0 <= call["draft_tokens"] <= 7 * num_reqs
                or not isinstance(prefilling, list)
                or len(prefilling) != num_reqs
                or any(type(flag) is not bool for flag in prefilling)
                or call.get("has_prefill") is not any(prefilling)
                or type(call.get("decode_graph_eligible")) is not bool
                or call.get("execution") not in (None, "eager", "decode-graph")
            ):
                raise ValueError(f"Malformed rank-{rank} DSpark call geometry")
            if call["phase"] != "startup":
                if call["requested_steps"] > 0:
                    if call["execution"] not in ("eager", "decode-graph"):
                        raise ValueError(f"Missing rank-{rank} DSpark execution")
                    if (
                        not (
                            all(prefilling)
                            and call["draft_tokens"] == 0
                            and not call["decode_graph_eligible"]
                        )
                        and call["execution"] != "decode-graph"
                    ):
                        raise ValueError(f"Rank-{rank} DSpark fell back to eager decode")
                    try:
                        draft_evidence.classify(call, "decode-graph", 8)
                    except ValueError as exc:
                        raise ValueError(f"Invalid rank-{rank} DSpark call geometry") from exc
                elif call["execution"] is not None:
                    raise ValueError(f"Unexpected rank-{rank} context-only execution")
            if (
                worker.get("start_sha256") != start_sha
                or worker.get("seq") != seq
                or worker.get("phase") != call["phase"]
                or worker.get("execution") != call["execution"]
                or worker.get("requested_steps") != call["requested_steps"]
                or type(worker.get("replays")) is not int
                or worker["replays"] < 0
                or type(worker.get("graph_reqs")) is not int
                or worker["graph_reqs"] < 0
                or type(worker.get("generations")) is not int
                or worker["generations"] < 0
                or not isinstance(worker.get("storage"), list)
                or any(
                    not isinstance(span, list)
                    or len(span) != 2
                    or any(type(value) is not int or value < 0 for value in span)
                    for span in worker["storage"]
                )
            ):
                raise ValueError(f"Invalid rank-{rank} DSpark worker record")
            slots = worker.get("slots")
            if not isinstance(slots, list) or len(slots) != num_reqs:
                raise ValueError(f"Missing rank-{rank} DSpark worker slots")
            for slot in slots:
                if not isinstance(slot, dict):
                    raise ValueError(f"Malformed rank-{rank} DSpark worker slot")
                _require_hex(slot.get("owner_sha256"), "worker owner")
                for key, low, high in (
                    ("slot", 0, 15),
                    ("width", 1, 512),
                    ("incoming", 0, 7),
                    ("computed", 0, 4095),
                    ("prompt_tokens", 1, 4096),
                ):
                    value = slot.get(key)
                    if type(value) is not int or not low <= value <= high:
                        raise ValueError(f"Invalid rank-{rank} DSpark worker slot {key}")
            if (
                [slot["width"] for slot in slots] != scheduled
                or sum(slot["incoming"] for slot in slots) != call["draft_tokens"]
                or len({slot["owner_sha256"] for slot in slots}) != num_reqs
            ):
                raise ValueError(f"Rank-{rank} DSpark worker geometry differs from call")
            if call["execution"] == "decode-graph" and call["requested_steps"] > 0:
                if worker["replays"] != 1 or worker["graph_reqs"] != num_reqs or worker["generations"] != 0:
                    raise ValueError(f"Rank-{rank} DSpark graph replay evidence mismatch")
                graph_calls += 1
            call_signatures.append(
                (
                    call.get("phase"),
                    call["execution"],
                    call["requested_steps"],
                    num_reqs,
                    tuple(scheduled),
                    tuple(prefilling),
                    call["has_prefill"],
                    call["draft_tokens"],
                    call["width"],
                    call["padded"],
                    call["decode_graph_eligible"],
                )
            )
            worker_signatures.append(
                (
                    worker["phase"],
                    worker["execution"],
                    worker["requested_steps"],
                    worker["replays"],
                    worker["graph_reqs"],
                    worker["generations"],
                    tuple(tuple(span) for span in worker["storage"]),
                    tuple(
                        (
                            slot["owner_sha256"],
                            slot["slot"],
                            slot["width"],
                            slot["incoming"],
                            slot["computed"],
                            slot["prompt_tokens"],
                        )
                        for slot in slots
                    ),
                )
            )
        if first_signatures is None:
            first_signatures = (call_signatures, worker_signatures)
        elif first_signatures != (call_signatures, worker_signatures):
            raise ValueError("Inconsistent per-rank DSpark worker streams")
        nonstartup_phases = [call["phase"] for call in calls if call["phase"] != "startup"]
        if nonstartup_phases != issue_phases:
            raise ValueError(f"Rank-{rank} DSpark phases differ from scheduler")
        if graph_calls < 1:
            raise ValueError(f"Rank-{rank} lacks live DSpark decode-graph evidence")
        rank_summaries.append(
            {
                "rank": rank,
                "calls": len(calls),
                "workers": len(workers),
                "graph_calls": graph_calls,
                "calls_sha256": sha(calls_path),
                "workers_sha256": sha(workers_path),
                "execution": execution,
            }
        )

    issues_by_seq = {event["seq"]: event for event in issued}
    verification_calls = 0
    proposed = verified = accepted = rejected = 0
    rollback_positions = 0
    rollback_events = 0
    for ret in returned:
        issue = issues_by_seq.get(ret["seq"])
        if issue is None:
            raise ValueError("Returned DSpark event lacks an issue")
        issue_slots = {slot["owner_sha256"]: slot for slot in issue["slots"]}
        ret_slots = {slot["owner_sha256"]: slot for slot in ret["slots"]}
        if len(issue_slots) != len(issue["slots"]) or len(ret_slots) != len(ret["slots"]):
            raise ValueError("Duplicate owner in DSpark scheduler event")
        if set(issue_slots) != set(ret_slots):
            raise ValueError("DSpark return owners differ from issue")
        call_verified = 0
        for owner, row in ret_slots.items():
            issued_slot = issue_slots[owner]
            slot_proposed = row.get("proposed")
            slot_verified = row.get("verified")
            if slot_proposed is not None and slot_verified is not None:
                if slot_verified > slot_proposed:
                    raise ValueError("Verified DSpark drafts exceed proposals")
            if "computed" in row and row["computed"] is not None:
                delta = issued_slot["computed"] + issued_slot["width"] - row["computed"]
                if delta < 0:
                    raise ValueError("DSpark computed position advanced past scheduled width")
                if delta > 0:
                    rollback_positions += delta
                    rollback_events += 1
            if (
                slot_proposed is not None
                and slot_verified is not None
                and slot_proposed == slot_verified
                and slot_proposed > 0
            ):
                sampled = row["sampled"]
                slot_accepted = max(0, min(slot_proposed, sampled - 1))
                slot_rejected = slot_proposed - slot_accepted
                proposed += slot_proposed
                verified += slot_verified
                accepted += slot_accepted
                rejected += slot_rejected
                call_verified += 1
        if call_verified:
            verification_calls += 1
    if verification_calls < 1 or verified < 1:
        raise ValueError("Missing DSpark verification evidence")
    if rejected < 1:
        raise ValueError("No DSpark draft rejection evidence observed")
    if rollback_positions < 1 or rollback_events < 1:
        raise ValueError("No DSpark rollback evidence observed")
    return {
        "schema_version": SCHEMA_VERSION,
        "tp": tp,
        "start_id": start_id,
        "ranks": rank_summaries,
        "scheduler": {
            "schedule_sha256": sha(schedule_path),
            "issues": len(issued),
            "returns": len(returned),
            "verification_calls": verification_calls,
            "proposed": proposed,
            "verified": verified,
            "accepted": accepted,
            "rejected": rejected,
            "rollback_positions": rollback_positions,
            "rollback_events": rollback_events,
        },
        "rejection_observed": True,
        "rollback_observed": True,
    }


def parse_log_graph_counts(text):
    counts = {}
    for raw, padded, extra, count in re.findall(
        r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(?:CUDAGraphMode\.)?FULL\s*\|\s*(\d+)\s*\|", text
    ):
        if int(padded) == int(raw) + int(extra) and int(count) > 0:
            counts[raw] = counts.get(raw, 0) + int(count)
    return counts


def needed_draft_graph_widths(evidence_dir, tp):
    evidence_dir = Path(evidence_dir)
    per_rank = []
    for rank in range(tp):
        path = evidence_dir / f"rank-{rank}" / "draft-worker.jsonl"
        if not path.is_file():
            raise ValueError(f"Missing rank-{rank} draft-worker log for graph stats")
        needed = {}
        for row in rows(path):
            if row.get("phase") == "startup":
                continue
            slots = row.get("slots") or []
            if slots and all(isinstance(slot, dict) and slot.get("incoming") == 7 for slot in slots):
                width = str(8 * len(slots))
                needed[width] = needed.get(width, 0) + 1
        per_rank.append(needed)
    if not per_rank or any(item != per_rank[0] for item in per_rank[1:]) or not per_rank[0]:
        raise ValueError("Missing or inconsistent per-rank draft graph widths")
    return per_rank[0]


def build_graph_summary(evidence_dir, tp):
    evidence_dir = Path(evidence_dir)
    needed = needed_draft_graph_widths(evidence_dir, tp)
    log_path = evidence_dir / "logs" / "server.log"
    if not log_path.is_file():
        raise ValueError("Missing server log for graph replay evidence")
    counts = parse_log_graph_counts(log_path.read_text(encoding="utf-8", errors="replace"))
    observed = all(counts.get(width, 0) >= count for width, count in needed.items())
    return {
        "schema_version": SCHEMA_VERSION,
        "full_counts": counts,
        "needed": needed,
        "observed": observed,
    }


def validate_graphs(evidence_dir, tp):
    evidence_dir = Path(evidence_dir)
    path = evidence_dir / "graphs.json"
    if not path.is_file():
        raise ValueError("Missing graphs.json")
    recorded = read(path)
    expected = build_graph_summary(evidence_dir, tp)
    if recorded != expected:
        raise ValueError("Graph replay evidence mismatch")
    if expected["observed"] is not True:
        raise ValueError("Missing target FULL replay counts")
    return expected


def build_memory_record(evidence_dir, worker_summary):
    evidence_dir = Path(evidence_dir)
    bdfs = {str(rank): item["bdf"] for rank, item in enumerate(worker_summary["ranks"])}
    hbm_path = evidence_dir / "hbm.jsonl"
    samples = rows(hbm_path) if hbm_path.is_file() else []
    mapped = telemetry.map_ranks(samples, bdfs)
    if not mapped["available"]:
        return {
            "schema_version": SCHEMA_VERSION,
            "available": False,
            "reason": "No sysfs HBM telemetry available",
            "ranks": {},
            "missing": list(range(len(bdfs))),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "available": True,
        "reason": None,
        "ranks": mapped["ranks"],
        "missing": mapped["missing"],
        "unmapped_buses": mapped["unmapped_buses"],
    }


def validate_memory(evidence_dir, gate, worker_summary):
    tp = gate_gpu_count(gate)
    path = Path(evidence_dir) / "memory.json"
    if not path.is_file():
        raise ValueError("Missing memory.json")
    record = read(path)
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Malformed memory evidence")
    if record.get("available") is False:
        if not isinstance(record.get("reason"), str) or not record["reason"].strip():
            raise ValueError("Unavailable memory evidence lacks a reason")
        if record.get("ranks") not in ({}, None):
            raise ValueError("Unavailable memory evidence contains fabricated ranks")
        return {"available": False, "reason": record["reason"]}
    if record.get("available") is not True:
        raise ValueError("Memory availability flag is not boolean")
    if record.get("reason") is not None or record.get("missing") not in ([], None):
        raise ValueError("Available memory evidence is incomplete")
    ranks = record.get("ranks")
    if not isinstance(ranks, dict) or set(ranks) != {str(rank) for rank in range(tp)}:
        raise ValueError("Missing per-rank HBM mapping")
    expected_bdfs = {str(rank): item["bdf"] for rank, item in enumerate(worker_summary["ranks"])}
    summaries = []
    for rank in range(tp):
        entry = ranks[str(rank)]
        if not isinstance(entry, dict):
            raise ValueError("Malformed per-rank HBM mapping")
        if entry.get("rank") != rank or normalize_bdf(entry.get("bdf")) != expected_bdfs[str(rank)]:
            raise ValueError("Per-rank HBM BDF mapping mismatch")
        if (
            type(entry.get("samples")) is not int
            or entry["samples"] <= 0
            or type(entry.get("sampled_peak_bytes")) is not int
            or entry["sampled_peak_bytes"] <= 0
        ):
            raise ValueError("Incomplete per-rank HBM samples")
        summaries.append(
            {
                "rank": rank,
                "bdf": entry["bdf"],
                "samples": entry["samples"],
                "sampled_peak_bytes": entry["sampled_peak_bytes"],
            }
        )
    return {"available": True, "ranks": summaries, "unmapped_buses": record.get("unmapped_buses", [])}


def load_reference(path):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing TP1 reference artifact")
    raw = path.read_bytes()
    source_sha = sha(path)
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        try:
            document = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Malformed TP1 reference artifact") from exc
    if isinstance(document, dict) and isinstance(document.get("cases"), dict):
        entries = list(document["cases"].items())
    elif isinstance(document, list):
        entries = []
        for row in document:
            if not isinstance(row, dict):
                raise ValueError("Malformed TP1 reference record")
            case = row.get("case", row.get("prompt_id", row.get("id")))
            if not isinstance(case, str) or not case:
                raise ValueError("TP1 reference record lacks a case")
            entries.append((case, row))
    else:
        raise ValueError("Malformed TP1 reference document")
    cases = {}
    for case, row in entries:
        if not isinstance(case, str) or not case or not isinstance(row, dict) or case in cases:
            raise ValueError("Invalid or duplicate TP1 reference case")
        prompt = row.get("prompt_token_ids")
        output = row.get("output_token_ids")
        cap = row.get("cap", row.get("max_tokens"))
        finish = row.get("finish_reason", row.get("finish"))
        if (
            not isinstance(prompt, list)
            or not prompt
            or any(type(token) is not int or not 0 <= token < 200058 for token in prompt)
            or not isinstance(output, list)
            or any(type(token) is not int or not 0 <= token < 200058 for token in output)
            or type(cap) is not int
            or cap < 1
            or len(prompt) + cap > 4096
            or finish not in ("length", "stop")
            or (finish == "length" and len(output) != cap)
            or (finish == "stop" and not 1 <= len(output) <= cap)
        ):
            raise ValueError(f"Malformed TP1 reference case {case}")
        cases[case] = {
            "prompt_token_ids": list(prompt),
            "cap": cap,
            "output_token_ids": list(output),
            "finish_reason": finish,
        }
    if not cases:
        raise ValueError("Empty TP1 reference artifact")
    return {"schema_version": SCHEMA_VERSION, "cases": cases}, source_sha


def request_case_digests(records):
    cases = {}
    for row in records:
        case = row.get("case")
        if not isinstance(case, str) or not case or case in cases:
            raise ValueError("Invalid or duplicate completion case in parity input")
        cases[case] = {
            "prompt_sha256": digest(row["prompt_token_ids"]),
            "cap": row["cap"],
            "output_sha256": digest(row["output_token_ids"]),
            "finish_reason": row["finish_reason"],
        }
    return cases


def build_parity_record(evidence_dir, records, reference_path=None):
    cases = request_case_digests(records)
    if reference_path is None:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "not-compared",
            "reference": None,
            "cases": cases,
            "compared_cases": 0,
            "mismatches": [],
            "reason": "No TP1 reference artifact supplied; greedy parity versus TP1 is not established.",
        }
    normalized, source_sha = load_reference(reference_path)
    reference_file = Path(evidence_dir) / "reference.json"
    save(reference_file, normalized)
    mismatches = []
    matched = 0
    reference_cases = normalized["cases"]
    for case in sorted(set(cases) | set(reference_cases)):
        if case not in reference_cases:
            mismatches.append({"case": case, "reason": "missing-reference"})
        elif case not in cases:
            mismatches.append({"case": case, "reason": "extra-reference"})
        else:
            observed = next(row for row in records if row["case"] == case)
            expected = reference_cases[case]
            if (
                observed["prompt_token_ids"] != expected["prompt_token_ids"]
                or observed["cap"] != expected["cap"]
                or observed["output_token_ids"] != expected["output_token_ids"]
                or observed["finish_reason"] != expected["finish_reason"]
            ):
                mismatches.append({"case": case, "reason": "output-mismatch"})
            else:
                matched += 1
    status = "matched" if not mismatches and matched == len(cases) else "mismatch"
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "reference": {
            "file": "reference.json",
            "sha256": sha(reference_file),
            "source_sha256": source_sha,
        },
        "cases": cases,
        "compared_cases": matched,
        "mismatches": mismatches,
        "reason": None if status == "matched" else "TP1 reference outputs differ",
    }


def validate_parity(evidence_dir, records):
    evidence_dir = Path(evidence_dir)
    path = evidence_dir / "parity.json"
    if not path.is_file():
        raise ValueError("Missing parity.json")
    recorded = read(path)
    if not isinstance(recorded, dict) or recorded.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Malformed parity evidence")
    if recorded.get("cases") != request_case_digests(records):
        raise ValueError("Parity case digests mismatch requests")
    status = recorded.get("status")
    if status == "not-compared":
        if (
            recorded.get("reference") is not None
            or recorded.get("compared_cases") != 0
            or recorded.get("mismatches") != []
            or not isinstance(recorded.get("reason"), str)
            or not recorded["reason"].strip()
        ):
            raise ValueError("Invalid not-compared parity record")
        if (evidence_dir / "reference.json").exists():
            raise ValueError("Reference artifact present without parity comparison")
        return {"status": "not-compared", "reason": recorded["reason"], "compared_cases": 0}
    if status != "matched":
        raise ValueError("TP1 reference parity failed or is incomplete")
    reference_info = recorded.get("reference")
    reference_path = evidence_dir / "reference.json"
    if (
        not isinstance(reference_info, dict)
        or reference_info.get("file") != "reference.json"
        or not reference_path.is_file()
        or reference_info.get("sha256") != sha(reference_path)
        or not isinstance(reference_info.get("source_sha256"), str)
        or HEX64.fullmatch(reference_info["source_sha256"]) is None
    ):
        raise ValueError("Invalid parity reference artifact")
    normalized, _ = load_reference(reference_path)
    reference_cases = normalized["cases"]
    if set(reference_cases) != {row["case"] for row in records}:
        raise ValueError("Parity reference case set mismatch")
    for row in records:
        expected = reference_cases[row["case"]]
        if (
            row["prompt_token_ids"] != expected["prompt_token_ids"]
            or row["cap"] != expected["cap"]
            or row["output_token_ids"] != expected["output_token_ids"]
            or row["finish_reason"] != expected["finish_reason"]
        ):
            raise ValueError("TP1 reference outputs differ from TP gate")
    if (
        recorded.get("mismatches") != []
        or recorded.get("compared_cases") != len(records)
        or recorded.get("reason") is not None
    ):
        raise ValueError("Inconsistent matched parity summary")
    return {"status": "matched", "compared_cases": len(records), "reference_sha256": reference_info["sha256"]}


def validate_engine_receipts(evidence_dir, gate, identity_summary):
    from vllm_cdna2.models.inkling2 import dspark

    evidence_dir = Path(evidence_dir)
    tp = gate_gpu_count(gate)
    server = validate_server_evidence(evidence_dir, gate)
    startup_path = evidence_dir / "startup.json"
    if not startup_path.is_file():
        raise ValueError("Missing startup.json")
    startup = read(startup_path)
    if (
        not isinstance(startup, dict)
        or type(startup.get("seconds")) not in (int, float)
        or not math.isfinite(startup["seconds"])
        or startup["seconds"] < 0
    ):
        raise ValueError("Malformed startup evidence")
    worker_files = sorted(path.name for path in evidence_dir.glob("worker-*.json"))
    expected_files = sorted(f"worker-{rank}.json" for rank in range(tp))
    if worker_files != expected_files:
        raise ValueError("Missing or unexpected per-rank worker evidence")
    formats = list(expected_mini_formats())
    visits = expected_mini_visits()
    expected_version = identity_summary["runtime"]["check_version"]
    site_hash = identity_summary.get("site_hash")
    allocation_env = identity_summary.get("allocation", {}).get("env", {})
    worker_records = []
    for rank in range(tp):
        path = evidence_dir / f"worker-{rank}.json"
        if path.is_symlink():
            raise ValueError(f"Symlinked worker-{rank}.json")
        record = read(path)
        if not isinstance(record, dict):
            raise ValueError(f"Malformed worker-{rank}.json")
        if (
            type(record.get("rank")) is not int
            or record["rank"] != rank
            or record.get("method") != "dspark"
            or record.get("model") != "vllm_cdna2.models.inkling2_mini.mini"
            or record.get("experts") != "vllm_cdna2.models.inkling2.backend.moe"
            or record.get("loop_passes") != 3
            or record.get("visits") != visits
            or record.get("formats") != formats
            or record.get("activation") != "nvfp4/mxfp8"
            or record.get("kv") != "bfloat16"
            or record.get("vllm") != expected_version
            or record.get("site_sha256") != site_hash
            or record.get("mini_fusion") is not None
            or record.get("fusion_enabled") is not False
            or "dspark_fusion" in record
            or not isinstance(record.get("device_name"), str)
            or "MI250" not in record["device_name"]
            or record["device_name"] != identity_summary["devices"][rank]["name"]
        ):
            raise ValueError(f"Unexpected Mini backend, precision or agent on worker {rank}")
        if (
            "ROCR_VISIBLE_DEVICES" in allocation_env
            and record.get("rocr") != allocation_env["ROCR_VISIBLE_DEVICES"]
        ):
            raise ValueError(f"Worker {rank} ROCr visibility mismatch")
        worker_records.append(record)
    rank_dir_names = sorted(
        path.name
        for path in evidence_dir.iterdir()
        if path.is_dir() and re.fullmatch(r"rank-[0-9]+", path.name)
    )
    if rank_dir_names != sorted(f"rank-{rank}" for rank in range(tp)):
        raise ValueError("Missing or unexpected per-rank DSpark evidence directories")
    for name in draft_evidence_root_files():
        if (evidence_dir / name).exists():
            raise ValueError("TP evidence contains unexpected root TP1 worker file")
    receipts = []
    for rank in range(tp):
        rank_dir = evidence_dir / f"rank-{rank}"
        draft_path = rank_dir / "draft.json"
        joint_path = rank_dir / "joint.json"
        if not draft_path.is_file() or not joint_path.is_file():
            raise ValueError(f"Missing rank-{rank} draft or cache receipt")
        if read(draft_path) != dspark.expected_dispatch():
            raise ValueError(f"Unexpected rank-{rank} draft dispatch")
        receipts.append(_validate_joint_receipt(read(joint_path), tp, rank))
        for name in ("draft-calls.jsonl", "draft-worker.jsonl", "draft-execution.json"):
            path = rank_dir / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Missing rank-{rank} {name}")
    return {
        "server": server,
        "workers": [
            {"rank": rank, "device_name": record["device_name"], "method": record["method"]}
            for rank, record in enumerate(worker_records)
        ],
        "receipts": receipts,
    }


def draft_evidence_root_files():
    return ("draft.json", "joint.json", "draft-calls.jsonl", "draft-worker.jsonl", "draft-execution.json")


def validate_manifest(attempt, gate):
    attempt = Path(attempt)
    path = attempt / "manifest.json"
    if not path.is_file():
        raise ValueError("Missing manifest.json")
    manifest = read(path)
    if not isinstance(manifest, dict):
        raise ValueError("Malformed manifest.json")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unexpected manifest schema version")
    if manifest.get("gate") != gate:
        raise ValueError("Unexpected manifest gate")
    if manifest.get("algorithm") != "sha256":
        raise ValueError("Unsupported manifest algorithm")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing manifest file digests")
    for name, file_digest in files.items():
        if not isinstance(name, str) or name.startswith("/") or ".." in Path(name).parts:
            raise ValueError("Invalid manifest path")
        if not isinstance(file_digest, str) or HEX64.fullmatch(file_digest) is None:
            raise ValueError(f"Invalid manifest digest for {name}")
    if gate == GATE:
        required = {"identity.json", "topology.json", "events.jsonl"}
    elif gate in TP_GATES:
        required = {"identity.json", "events.jsonl"}
    else:
        raise ValueError(f"Unsupported manifest gate {gate}")
    if not required <= set(files):
        raise ValueError("Manifest is missing required evidence files")
    for name, file_digest in files.items():
        path = attempt / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing manifest evidence file {name}")
        if sha(path) != file_digest:
            raise ValueError(f"Manifest digest mismatch for {name}")
    ignored = {
        "manifest.json",
        "review.json",
        "slurm-accounting.json",
        "sacct.json",
        "accounting.json",
    }
    actual = {path.relative_to(attempt).as_posix() for path in attempt.rglob("*") if path.is_file()}
    extra = sorted(actual - set(files) - ignored)
    if extra:
        raise ValueError(f"Unlisted evidence file {extra[0]}")
    return len(files)


def validate_events(attempt, expected_status):
    path = Path(attempt) / "events.jsonl"
    if not path.is_file():
        raise ValueError("Missing events.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("Empty event log")
    events = []
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError("Malformed event line") from exc
        if not isinstance(event, dict) or not isinstance(event.get("event"), str):
            raise ValueError("Malformed event record")
        events.append(event)
    if events[0].get("event") != "start":
        raise ValueError("Missing start event")
    if any(event.get("event") == "start" for event in events[1:]):
        raise ValueError("Repeated start event")
    if any(event.get("event") in ("complete", "failed") for event in events[:-1]):
        raise ValueError("Early terminal event")
    last = events[-1]
    if last.get("event") not in ("complete", "failed"):
        raise ValueError("Missing terminal event")
    if expected_status == "complete":
        if last.get("event") != "complete" or last.get("status") != "complete":
            raise ValueError("Inventory did not complete")
        if any(event.get("event") == "failed" for event in events):
            raise ValueError("Failed event on complete attempt")
    elif expected_status == "failed":
        if last.get("event") != "failed" or last.get("status") != "failed":
            raise ValueError("Failed inventory lacks failed event")
        if not isinstance(last.get("failure"), str) or not last["failure"].strip():
            raise ValueError("Failed event lacks failure reason")
    return [event["event"] for event in events]


def validate_checkpoint(record):
    if not isinstance(record, dict):
        raise ValueError("Missing checkpoint identity")
    item, files = _model_assets()
    if item["revision"] != PINNED_REVISION:
        raise ValueError("Locked Mini revision differs from the pinned gate")
    if (
        files[TARGET_WEIGHT]["sha256"] != PINNED_TARGET_SHA256
        or files[MTP_WEIGHT]["sha256"] != PINNED_MTP_SHA256
    ):
        raise ValueError("Locked Mini weight pins differ from the pinned gate")
    if record.get("revision") != PINNED_REVISION:
        raise ValueError("Checkpoint revision mismatch")
    for field, name, pin in (
        ("target", TARGET_WEIGHT, PINNED_TARGET_SHA256),
        ("mtp", MTP_WEIGHT, PINNED_MTP_SHA256),
    ):
        entry = record.get(field)
        if not isinstance(entry, dict):
            raise ValueError(f"Missing checkpoint {field} record")
        if entry.get("name") != name:
            raise ValueError(f"Unexpected checkpoint {field} file name")
        if entry.get("sha256") != pin:
            raise ValueError(f"Checkpoint {field} SHA-256 mismatch")
        if type(entry.get("size")) is not int or entry["size"] != files[name]["size"]:
            raise ValueError(f"Checkpoint {field} size mismatch")
    if record.get("checkpoint_check") != []:
        raise ValueError("Checkpoint lock check did not pass")
    draft = record.get("draft")
    if not isinstance(draft, dict):
        raise ValueError("Missing DSpark draft lock")
    if (
        draft.get("sha256") != PINNED_MTP_SHA256
        or draft.get("target_revision") != PINNED_REVISION
        or draft.get("name") != MTP_WEIGHT
        or draft.get("size") != files[MTP_WEIGHT]["size"]
        or draft.get("git_blob") != files[MTP_WEIGHT].get("git_blob")
        or type(draft.get("tensors")) is not int
        or draft["tensors"] <= 0
    ):
        raise ValueError("DSpark draft lock mismatch")
    identity = record.get("identity")
    if not isinstance(identity, str) or HEX64.fullmatch(identity) is None:
        raise ValueError("Missing checkpoint identity digest")
    return {
        "revision": record["revision"],
        "target_sha256": record["target"]["sha256"],
        "mtp_sha256": record["mtp"]["sha256"],
        "identity": identity,
    }


def validate_runtime(record):
    if not isinstance(record, dict):
        raise ValueError("Missing runtime identity")
    try:
        expected_lock = runtime.runtime()
        expected_build = runtime.rocm_build()
        expected_site = runtime.site_hash()
    except Exception as exc:
        raise ValueError("Unable to load pinned runtime identity") from exc
    if record.get("lock") != expected_lock:
        raise ValueError("Runtime lock mismatch")
    installed = record.get("check_version")
    build = record.get("rocm_build")
    if not isinstance(installed, str) or not isinstance(build, str):
        raise ValueError("Missing vLLM runtime version")
    if installed != build or build != expected_build or record.get("match") is not True:
        raise ValueError("vLLM runtime build mismatch")
    site = record.get("site_hash")
    if not isinstance(site, str) or HEX64.fullmatch(site) is None or site != expected_site:
        raise ValueError("Site hash mismatch")
    if record.get("build_identity") != expected_build_identity(site):
        raise ValueError("Runtime build identity mismatch")
    torch_version = record.get("torch_version")
    hip_version = record.get("hip_version")
    if not isinstance(torch_version, str) or not torch_version.strip():
        raise ValueError("Missing torch version")
    if not isinstance(hip_version, str) or not hip_version.strip():
        raise ValueError("Missing HIP version")
    host = record.get("host")
    if not isinstance(host, dict) or host.get("hostname") != EXPECTED_HOSTNAME:
        raise ValueError("Runtime host mismatch")
    if not isinstance(host.get("kernel_release"), str) or not host["kernel_release"].strip():
        raise ValueError("Missing kernel release")
    if not isinstance(host.get("uname"), dict):
        raise ValueError("Missing uname record")
    hardware = record.get("hardware")
    if not isinstance(hardware, dict):
        raise ValueError("Missing hardware record")
    if not isinstance(hardware.get("cpu_model"), str) or not hardware["cpu_model"].strip():
        raise ValueError("Missing CPU model")
    driver = hardware.get("amdgpu_driver_version")
    if not isinstance(driver, str) or not driver.strip():
        raise ValueError("Missing amdgpu driver version")
    rocm_version = hardware.get("rocm_version")
    if rocm_version is not None and not isinstance(rocm_version, str):
        raise ValueError("Malformed ROCm version")
    return {
        "lock_vllm": expected_lock["vllm"],
        "lock_rocm": expected_lock["rocm"],
        "check_version": installed,
        "rocm_build": build,
        "site_hash": site,
        "torch_version": torch_version,
        "hip_version": hip_version,
        "amdgpu_driver_version": driver,
        "rocm_version": rocm_version,
    }


def validate_identity(record, gate=GATE):
    if not isinstance(record, dict):
        raise ValueError("Missing identity.json")
    if record.get("schema_version") != SCHEMA_VERSION or record.get("gate") != gate:
        raise ValueError("Invalid identity schema")
    if record.get("status") != "complete":
        raise ValueError(f"Inventory status is {record.get('status')!r}")
    if record.get("failure") is not None:
        raise ValueError("Complete inventory records a failure")
    allocation = record.get("allocation")
    if not isinstance(allocation, dict) or not isinstance(allocation.get("env"), dict):
        raise ValueError("Missing allocation record")
    host = allocation.get("hostname")
    if allocation_error(allocation["env"], host) is not None:
        raise ValueError("Invalid allocation record")
    if allocation.get("job_id") != allocation["env"].get("SLURM_JOB_ID"):
        raise ValueError("Job identity mismatch")
    if allocation.get("partition") != EXPECTED_PARTITION or host != EXPECTED_HOSTNAME:
        raise ValueError("Allocation host or partition mismatch")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Missing provenance pins")
    for field, (_, pattern) in PROVENANCE_KEYS.items():
        value = provenance.get(field)
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise ValueError(f"Invalid provenance {field}")
    checkpoint = validate_checkpoint(record.get("checkpoint"))
    runtime_summary = validate_runtime(record.get("runtime"))
    devices = validate_devices(record.get("devices"))
    return {
        "job_id": allocation["job_id"],
        "partition": allocation["partition"],
        "hostname": host,
        "head_sha": provenance["head_sha"],
        "source_sha256": provenance["source_sha256"],
        "sif_sha256": provenance["sif_sha256"],
        "wheel_sha256": provenance["wheel_sha256"],
        "checkpoint": checkpoint,
        "runtime": runtime_summary,
        "devices": devices,
    }


def validate_topology(record, devices, gate=GATE):
    if not isinstance(record, dict):
        raise ValueError("Missing topology.json")
    if record.get("schema_version") != SCHEMA_VERSION or record.get("gate") != gate:
        raise ValueError("Invalid topology schema")
    if record.get("status") != "complete":
        raise ValueError(f"Topology status is {record.get('status')!r}")
    if record.get("failure") is not None:
        raise ValueError("Complete topology records a failure")
    if str(record.get("fabric", "")).upper() != "XGMI":
        raise ValueError("Missing xGMI fabric identity")
    sources = record.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("Missing topology evidence sources")
    for name in ("kfd", "drm", *OPTIONAL_SOURCES):
        source = sources.get(name)
        if not isinstance(source, dict):
            raise ValueError(f"Missing evidence source {name}")
        if type(source.get("available")) is not bool or type(source.get("collected")) is not bool:
            raise ValueError(f"Malformed evidence source {name}")
        if not source["available"] and source["collected"]:
            raise ValueError(f"Fabricated evidence source {name}")
    for name in ("kfd", "drm"):
        if not sources[name]["available"] or not sources[name]["collected"]:
            raise ValueError(f"Required evidence source {name} unavailable")
    rocr_source = record.get("rocr_source")
    if rocr_source not in ("kfd_node_order", "kfd_node_order+rocminfo"):
        raise ValueError("Missing ROCr mapping source")
    if sources["rocminfo"]["collected"] and rocr_source != "kfd_node_order+rocminfo":
        raise ValueError("ROCr mapping did not use available rocminfo evidence")
    dies = record.get("dies")
    if not isinstance(dies, list) or len(dies) != EXPECTED_GPU_COUNT:
        raise ValueError("Expected eight topology dies")
    devices_by_index = {device["index"]: device for device in devices}
    seen_indices = set()
    seen_rocr = set()
    seen_bdf = set()
    seen_nodes = set()
    seen_render = set()
    for die in dies:
        if not isinstance(die, dict):
            raise ValueError("Malformed topology die")
        index = die.get("index")
        if type(index) is not int or index not in devices_by_index or index in seen_indices:
            raise ValueError("Duplicate or missing die index")
        seen_indices.add(index)
        rocr = die.get("rocr")
        if type(rocr) is not int or rocr < 0 or rocr >= EXPECTED_GPU_COUNT or rocr in seen_rocr:
            raise ValueError("Duplicate or missing ROCr mapping")
        seen_rocr.add(rocr)
        bdf = die.get("bdf")
        if not isinstance(bdf, str) or BDF_RE.fullmatch(bdf) is None or bdf in seen_bdf:
            raise ValueError("Duplicate or malformed BDF")
        seen_bdf.add(bdf)
        node_id = die.get("kfd_node")
        if type(node_id) is not int or node_id < 0 or node_id in seen_nodes:
            raise ValueError("Duplicate or malformed KFD node mapping")
        seen_nodes.add(node_id)
        render = die.get("drm_render_minor")
        if render is not None:
            if type(render) is not int or render < 0 or render in seen_render:
                raise ValueError("Duplicate or malformed DRM render mapping")
            seen_render.add(render)
        if type(die.get("gpu_id")) is not int:
            raise ValueError("Missing KFD GPU ID")
        device = devices_by_index[index]
        if (
            die.get("arch") != "gfx90a"
            or die.get("supported") is not True
            or die.get("arch") != device["arch"]
            or die.get("name") != device["name"]
            or die.get("bytes") != device["bytes"]
        ):
            raise ValueError("Topology die does not match visible device")
        if type(die.get("bytes")) is not int or die["bytes"] <= 0:
            raise ValueError("Non-positive visible memory")
        if type(die.get("numa")) is not int or die["numa"] < 0:
            raise ValueError("Missing NUMA node")
        if not isinstance(die.get("package"), str) or not die["package"]:
            raise ValueError("Missing package assignment")
        if type(die.get("die")) is not int or die["die"] not in (0, 1):
            raise ValueError("Malformed die-within-package assignment")
        if die.get("vram_total_bytes") is not None and (
            type(die["vram_total_bytes"]) is not int or die["vram_total_bytes"] < 0
        ):
            raise ValueError("Malformed VRAM total")
    if seen_indices != set(GPU_IDS) or seen_rocr != set(GPU_IDS):
        raise ValueError("Incomplete die or ROCr mapping")
    mapping = record.get("rocr_mapping")
    if not isinstance(mapping, list) or len(mapping) != EXPECTED_GPU_COUNT:
        raise ValueError("Missing ROCr mapping records")
    for entry in mapping:
        if not isinstance(entry, dict):
            raise ValueError("Malformed ROCr mapping record")
        matching = [
            die
            for die in dies
            if die["index"] == entry.get("index")
            and die["rocr"] == entry.get("rocr")
            and die["kfd_node"] == entry.get("kfd_node")
            and die["gpu_id"] == entry.get("gpu_id")
            and die["bdf"] == entry.get("bdf")
            and die["drm_render_minor"] == entry.get("drm_render_minor")
        ]
        if len(matching) != 1:
            raise ValueError("Inconsistent ROCr mapping record")

    packages = record.get("packages")
    if not isinstance(packages, list) or len(packages) != EXPECTED_PACKAGES:
        raise ValueError("Expected four packages")
    by_package = {}
    for die in dies:
        by_package.setdefault(die["package"], []).append(die)
    if len(by_package) != EXPECTED_PACKAGES or any(
        len(members) != EXPECTED_DIES_PER_PACKAGE for members in by_package.values()
    ):
        raise ValueError("Expected four packages of two dies")
    package_map = {}
    for index, label in enumerate(
        sorted(by_package, key=lambda key: min(d["index"] for d in by_package[key]))
    ):
        members = sorted(by_package[label], key=lambda die: die["index"])
        if [die["die"] for die in members] != [0, 1]:
            raise ValueError("Malformed die numbering within package")
        if label != f"package{index}":
            raise ValueError("Non-canonical package label")
        package_map[label] = tuple(die["index"] for die in members)
    normalized_packages = {}
    for package in packages:
        if not isinstance(package, dict):
            raise ValueError("Malformed package record")
        label = package.get("package")
        members = package.get("dies")
        bdfs = package.get("bdfs")
        if (
            not isinstance(label, str)
            or not isinstance(members, list)
            or len(members) != EXPECTED_DIES_PER_PACKAGE
            or sorted(members) != list(package_map.get(label, ()))
            or not isinstance(bdfs, list)
            or len(bdfs) != EXPECTED_DIES_PER_PACKAGE
            or any(not isinstance(bdf, str) for bdf in bdfs)
        ):
            raise ValueError("Inconsistent package record")
        expected_bdfs = [
            next(die["bdf"] for die in dies if die["index"] == member) for member in sorted(members)
        ]
        if bdfs != expected_bdfs:
            raise ValueError("Package BDF mapping mismatch")
        normalized_packages[label] = tuple(sorted(members))
    if normalized_packages != package_map:
        raise ValueError("Package records do not match die assignments")
    actual_pairs = frozenset(package_map.values())

    package_source = record.get("package_source")
    package_sources = record.get("package_sources")
    if (
        not isinstance(package_sources, list)
        or not all(isinstance(source, str) and source for source in package_sources)
        or package_source not in package_sources
    ):
        raise ValueError("Missing package pairing source provenance")
    bandwidth_source = package_source in BANDWIDTH_PACKAGE_SOURCES
    if package_source in ("amd-smi:oam_id",):
        recomputed = _group_pairs_for_dies(dies, "oam_id")
    elif package_source in ("sysfs:serial_number", "amd-smi:serial"):
        recomputed = _group_pairs_for_dies(dies, "serial")
    elif isinstance(package_source, str) and bandwidth_source:
        recomputed = None
    else:
        raise ValueError("Missing or unsupported package pairing source")
    xgmi = record.get("xgmi")
    if not isinstance(xgmi, dict):
        raise ValueError("Missing xGMI topology")
    if xgmi.get("observed") is not True or str(xgmi.get("type", "")).upper() != "XGMI":
        raise ValueError("Missing observed xGMI fabric")
    links = xgmi.get("links")
    if not isinstance(links, list) or len(links) != len(ALL_PAIRS):
        raise ValueError("Incomplete xGMI link list")
    seen_pairs = set()
    bandwidth_edges = {}
    for link in links:
        if not isinstance(link, dict):
            raise ValueError("Malformed xGMI link")
        a, b = link.get("a"), link.get("b")
        if type(a) is not int or type(b) is not int or a not in GPU_IDS or b not in GPU_IDS or a >= b:
            raise ValueError("Malformed xGMI endpoint")
        pair = (a, b)
        if pair in seen_pairs:
            raise ValueError("Duplicate xGMI link")
        seen_pairs.add(pair)
        if str(link.get("type", "")).upper() != "XGMI" or link.get("enabled") is not True:
            raise ValueError("Disabled or non-xGMI link")
        if not isinstance(link.get("source"), str) or not link["source"].strip():
            raise ValueError("Unsource xGMI link")
        bandwidth = link.get("max_bandwidth")
        if bandwidth is not None and (type(bandwidth) is not int or bandwidth <= 0):
            raise ValueError("Malformed xGMI bandwidth")
        if bandwidth is not None:
            bandwidth_edges[pair] = bandwidth
    if seen_pairs != set(ALL_PAIRS):
        raise ValueError("Incomplete xGMI fabric graph")
    edges = xgmi.get("edges")
    if not isinstance(edges, list) or len(edges) != len(ALL_PAIRS):
        raise ValueError("Missing xGMI edge list")
    normalized_edges = []
    for edge in edges:
        if (
            not isinstance(edge, list)
            or len(edge) != 2
            or type(edge[0]) is not int
            or type(edge[1]) is not int
            or edge[0] >= edge[1]
        ):
            raise ValueError("Malformed xGMI edge")
        normalized_edges.append((edge[0], edge[1]))
    if set(normalized_edges) != seen_pairs or len(normalized_edges) != len(seen_pairs):
        raise ValueError("xGMI edges do not match links")
    if xgmi.get("complete") is not True:
        raise ValueError("xGMI mesh not recorded complete")
    if bandwidth_source:
        recomputed = bandwidth_package_pairs(bandwidth_edges)
    if recomputed is None or recomputed != actual_pairs:
        raise ValueError("Package pairing is not supported by recomputed evidence")

    criteria = record.get("criteria")
    expected_criteria = compute_criteria(dies, devices, packages, links, package_source)
    if criteria != expected_criteria:
        raise ValueError("Recorded topology criteria do not match recomputation")
    if (
        expected_criteria["device_count"] != EXPECTED_GPU_COUNT
        or expected_criteria["die_count"] != EXPECTED_GPU_COUNT
        or expected_criteria["supported_gfx90a"] != EXPECTED_GPU_COUNT
        or not all(
            expected_criteria[key] is True
            for key in (
                "unique_indices",
                "unique_rocr",
                "unique_bdf",
                "visible_memory_positive",
                "numa_recorded",
                "xgmi_complete",
            )
        )
        or expected_criteria["package_count"] != EXPECTED_PACKAGES
        or expected_criteria["dies_per_package"] != [2, 2, 2, 2]
        or expected_criteria["xgmi_edges"] != len(ALL_PAIRS)
    ):
        raise ValueError("Topology does not meet the eight-die MI250 gate")
    bdfs = [die["bdf"] for die in dies]
    return {
        "rocr_source": rocr_source,
        "package_source": package_source,
        "package_sources": sorted(record.get("package_sources", [])),
        "devices": len(devices),
        "dies": len(dies),
        "packages": {label: list(members) for label, members in sorted(normalized_packages.items())},
        "dies_per_package": expected_criteria["dies_per_package"],
        "xgmi_edges": len(links),
        "bdf": bdfs,
        "rocr": [die["rocr"] for die in dies],
        "numa": [die["numa"] for die in dies],
        "visible_bytes": [die["bytes"] for die in dies],
        "sources": {
            name: sources[name]["collected"] if name in ("kfd", "drm") else sources[name]["available"]
            for name in ("kfd", "drm", *OPTIONAL_SOURCES)
        },
    }


def _group_pairs_for_dies(dies, field):
    values = [die.get(field) for die in sorted(dies, key=lambda die: die["index"])]
    return _group_pairs(values)


ACCOUNTING_FIELDS = {
    "job_id",
    "jobid",
    "job",
    "partition",
    "state",
    "exitcode",
    "exit_code",
    "elapsed",
    "timelimit",
    "start",
    "end",
    "submit",
    "ntasks",
    "nodes",
    "gres",
    "gres_detail",
}


def _accounting_row(item):
    if not isinstance(item, dict):
        return None
    flat = {}
    for key, value in item.items():
        normalized = str(key).strip().lower().replace(" ", "_").replace("-", "_")
        if normalized not in ACCOUNTING_FIELDS:
            continue
        if normalized == "exitcode":
            normalized = "exit_code"
        if isinstance(value, dict):
            if normalized == "state":
                value = value.get("current")
            elif normalized == "nodes":
                value = value.get("list") or value.get("range") or value.get("count")
            elif normalized == "exit_code":
                value = value.get("return_code")
        if not isinstance(value, (dict, list)) and value is not None:
            flat[normalized] = value
    identity = flat.get("job_id", flat.get("jobid", flat.get("job")))
    if identity is None or str(identity).strip() in ("", "0"):
        return None
    return dict(sorted(flat.items()))


def _normalize_accounting(record):
    output = []
    if isinstance(record, dict) and isinstance(record.get("jobs"), list):
        # Native ``sacct --json`` nests per-job fields and metadata under each
        # top-level job record; do not descend into array/time/state sub-objects.
        for job in record["jobs"]:
            row = _accounting_row(job)
            if row is not None:
                output.append(row)
    else:
        stack = [record]
        while stack:
            item = stack.pop()
            if isinstance(item, list):
                stack.extend(reversed(item))
            elif isinstance(item, dict):
                row = _accounting_row(item)
                if row is not None:
                    output.append(row)
                for value in item.values():
                    if isinstance(value, (dict, list)):
                        stack.append(value)
    return sorted(output, key=lambda row: json.dumps(row, sort_keys=True))


def _accounting_exit_ok(value):
    if type(value) is int:
        return value == 0
    if isinstance(value, str):
        return value.strip() in ("0", "0:0")
    return False


def _validate_accounting(evidence_dir, attempt_root, summary):
    evidence_dir = Path(evidence_dir)
    attempt_root = Path(attempt_root)
    if attempt_root == evidence_dir:
        locations = [("evidence", evidence_dir)]
    else:
        locations = [("attempt_root", attempt_root), ("evidence", evidence_dir)]
    for location, directory in locations:
        for name in ("slurm-accounting.json", "sacct.json", "accounting.json"):
            path = directory / name
            if not path.is_file():
                continue
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Malformed {name}") from exc
            records = _normalize_accounting(document)
            if not records:
                raise ValueError("Slurm accounting has no job records")
            job_id = summary.get("job_id")
            for row in records:
                for key in ("job_id", "jobid", "job"):
                    value = row.get(key)
                    if value is not None and job_id is not None:
                        base = str(value).split(".")[0]
                        if base != str(job_id):
                            raise ValueError("Slurm accounting job ID mismatch")
                partition = row.get("partition")
                if partition is not None and str(partition) != EXPECTED_PARTITION:
                    raise ValueError("Slurm accounting partition mismatch")
                state = row.get("state")
                if not isinstance(state, str) or not state.strip():
                    raise ValueError("Slurm accounting state is missing")
                if state.strip().upper() != "COMPLETED":
                    raise ValueError(f"Slurm accounting job state is {state!r}")
                exit_code = row.get("exit_code", row.get("exitcode"))
                if not _accounting_exit_ok(exit_code):
                    raise ValueError(f"Slurm accounting ExitCode is {exit_code!r}")
            return {
                "file": name,
                "location": location,
                "sha256": sha(path),
                "records": records,
            }
    return None


def resolve_evidence(attempt):
    """Accept either an evidence directory or a wrapper attempt root."""
    attempt = Path(attempt)
    if not (attempt / "identity.json").is_file():
        nested = attempt / "evidence"
        if (nested / "identity.json").is_file():
            return nested, attempt
    return attempt, attempt


def _package_map_from_topology_summary(topology):
    if not isinstance(topology, dict):
        raise ValueError("Missing inventory topology summary")
    packages = topology.get("packages")
    bdfs = topology.get("bdf")
    if (
        not isinstance(packages, dict)
        or len(packages) != EXPECTED_PACKAGES
        or not isinstance(bdfs, list)
        or len(bdfs) != EXPECTED_GPU_COUNT
    ):
        raise ValueError("Incomplete inventory package map")
    die_bdfs = [normalize_bdf(value) for value in bdfs]
    if any(value is None for value in die_bdfs) or len(set(die_bdfs)) != EXPECTED_GPU_COUNT:
        raise ValueError("Malformed inventory BDF map")
    package_map = {}
    seen = set()
    for label, members in sorted(packages.items()):
        if (
            not isinstance(label, str)
            or not re.fullmatch(r"package[0-3]", label)
            or not isinstance(members, list)
            or len(members) != EXPECTED_DIES_PER_PACKAGE
            or any(type(member) is not int or not 0 <= member < EXPECTED_GPU_COUNT for member in members)
            or len(set(members)) != len(members)
        ):
            raise ValueError("Malformed inventory package map")
        ordered = sorted(members)
        if seen.intersection(ordered):
            raise ValueError("Duplicate inventory package member")
        seen.update(ordered)
        package_map[label] = [die_bdfs[member] for member in ordered]
    if seen != set(GPU_IDS) or sorted(package_map) != [f"package{i}" for i in range(EXPECTED_PACKAGES)]:
        raise ValueError("Incomplete inventory package map")
    return {"packages": package_map, "die_bdfs": die_bdfs}


def _package_map_from_topology_document(topology):
    if not isinstance(topology, dict):
        raise ValueError("Malformed inventory topology document")
    if topology.get("gate") not in (None, GATE) or topology.get("status") not in (None, "complete"):
        raise ValueError("Inventory topology is not complete")
    if topology.get("schema_version") not in (None, SCHEMA_VERSION):
        raise ValueError("Unsupported inventory topology schema")
    dies = topology.get("dies")
    packages = topology.get("packages")
    if not isinstance(dies, list) or len(dies) != EXPECTED_GPU_COUNT:
        raise ValueError("Incomplete inventory die map")
    die_bdfs = {}
    for die in dies:
        if not isinstance(die, dict):
            raise ValueError("Malformed inventory die")
        index = die.get("index")
        bdf = normalize_bdf(die.get("bdf"))
        if type(index) is not int or not 0 <= index < EXPECTED_GPU_COUNT or bdf is None or index in die_bdfs:
            raise ValueError("Malformed inventory die map")
        die_bdfs[index] = bdf
    if sorted(die_bdfs) != list(GPU_IDS) or len(set(die_bdfs.values())) != EXPECTED_GPU_COUNT:
        raise ValueError("Incomplete inventory die map")
    if not isinstance(packages, list) or len(packages) != EXPECTED_PACKAGES:
        raise ValueError("Incomplete inventory package map")
    package_map = {}
    for package in packages:
        if not isinstance(package, dict):
            raise ValueError("Malformed inventory package")
        label = package.get("package")
        members = package.get("dies")
        bdfs = package.get("bdfs")
        if (
            not isinstance(label, str)
            or not re.fullmatch(r"package[0-3]", label)
            or label in package_map
            or not isinstance(members, list)
            or len(members) != EXPECTED_DIES_PER_PACKAGE
            or not isinstance(bdfs, list)
            or len(bdfs) != EXPECTED_DIES_PER_PACKAGE
        ):
            raise ValueError("Malformed inventory package map")
        ordered = sorted(members)
        if any(type(member) is not int or not 0 <= member < EXPECTED_GPU_COUNT for member in ordered) or len(
            set(ordered)
        ) != len(ordered):
            raise ValueError("Malformed inventory package map")
        expected_bdfs = [die_bdfs[member] for member in ordered]
        if [normalize_bdf(value) for value in bdfs] != expected_bdfs:
            raise ValueError("Inventory package BDF mismatch")
        package_map[label] = expected_bdfs
    if sorted(package_map) != [f"package{i}" for i in range(EXPECTED_PACKAGES)]:
        raise ValueError("Incomplete inventory package map")
    return {"packages": package_map, "die_bdfs": [die_bdfs[index] for index in GPU_IDS]}


def load_inventory_package_map(path):
    """Load and validate the package map from reviewed inventory evidence or topology."""
    if isinstance(path, dict):
        return _package_map_from_topology_document(path)
    if path is None:
        raise ValueError("Missing inventory package map for TP2 placement")
    path = Path(path)
    if path.is_dir():
        evidence_dir, _ = resolve_evidence(path)
        validate_manifest(evidence_dir, GATE)
        identity_path = evidence_dir / "identity.json"
        topology_path = evidence_dir / "topology.json"
        if not identity_path.is_file() or not topology_path.is_file():
            raise ValueError("Incomplete inventory evidence for TP2 placement")
        identity = read(identity_path)
        if (
            not isinstance(identity, dict)
            or identity.get("schema_version") != SCHEMA_VERSION
            or identity.get("gate") != GATE
            or identity.get("status") != "complete"
            or identity.get("failure") is not None
        ):
            raise ValueError("Inventory evidence is not complete for TP2 placement")
        topology = read(topology_path)
        summary = validate_topology(topology, validate_devices(identity.get("devices")), GATE)
        return _package_map_from_topology_summary(summary)
    if not path.is_file():
        raise ValueError("Missing inventory package map file")
    document = read(path)
    if isinstance(document, dict) and isinstance(document.get("summary"), dict):
        if document.get("status") != "pass" or document.get("gate") != GATE:
            raise ValueError("Inventory review is not qualified for TP2 placement")
        return _package_map_from_topology_summary(document["summary"].get("topology"))
    return _package_map_from_topology_document(document)


def compare_tp2_package_map(worker_summary, package_map):
    """Compare worker rank BDFs with the inventory package map without inferring from the mask."""
    if not isinstance(worker_summary, dict):
        raise ValueError("Missing TP2 worker summary")
    bdfs = [normalize_bdf(value) for value in worker_summary.get("bdfs", [])]
    placements = worker_summary.get("placements", [])
    if len(bdfs) != 2 or any(value is None for value in bdfs) or len(set(bdfs)) != 2:
        raise ValueError("Missing or duplicate TP2 worker rank BDFs")
    if not isinstance(placements, list) or len(placements) != 2:
        raise ValueError("Missing TP2 worker placements")
    packages = package_map["packages"]
    die_bdfs = package_map["die_bdfs"]
    if len(die_bdfs) != EXPECTED_GPU_COUNT or len(packages) != EXPECTED_PACKAGES:
        raise ValueError("Incomplete inventory package map")
    for rank, placement in enumerate(placements):
        if type(placement) is not int or not 0 <= placement < EXPECTED_GPU_COUNT:
            raise ValueError(f"Rank-{rank} placement is outside the inventory die map")
        if bdfs[rank] != die_bdfs[placement]:
            raise ValueError(f"Rank-{rank} worker BDF differs from inventory placement {placement}")
    bdf_to_package = {bdf: label for label, values in packages.items() for bdf in values}
    if len(bdf_to_package) != EXPECTED_GPU_COUNT:
        raise ValueError("Malformed inventory package map")
    rank_packages = []
    for rank, bdf in enumerate(bdfs):
        if bdf not in bdf_to_package:
            raise ValueError(f"Rank-{rank} worker BDF is absent from the inventory package map")
        rank_packages.append(bdf_to_package[bdf])
    intra_package = rank_packages[0] == rank_packages[1]
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "tp2",
        "tp": 2,
        "worker_bdfs": bdfs,
        "placements": list(placements),
        "rank_packages": rank_packages,
        "inventory_package_map": {label: list(values) for label, values in sorted(packages.items())},
        "intra_package": intra_package,
        "status": "intra-package" if intra_package else "cross-package",
    }


def validate_tp2_placement(worker_summary, inventory):
    if inventory is None:
        raise ValueError("Missing inventory package map for TP2 placement")
    package_map = load_inventory_package_map(inventory)
    return compare_tp2_package_map(worker_summary, package_map)


GATE_REVIEWERS = {
    "inventory": {
        "identity": validate_identity,
        "topology": validate_topology,
        "passed_action": "inventory-qualified",
        "failed_action": "inventory-rejected",
        "non_results": NON_RESULTS,
    },
}


def review_tp_attempt(attempt, gate, inventory=None):
    evidence_dir, attempt_root = resolve_evidence(attempt)
    tp = gate_gpu_count(gate)
    failures = []
    warnings = []
    summary = {"gate": gate, "tp": tp}
    try:
        manifest_count = validate_manifest(evidence_dir, gate)
        summary["manifest_files"] = manifest_count
    except Exception as exc:
        failures.append(str(exc))
    identity = None
    identity_summary = None
    try:
        identity_path = evidence_dir / "identity.json"
        if not identity_path.is_file():
            raise ValueError("Missing identity.json")
        identity = read(identity_path)
        identity_summary = validate_tp_identity(identity, gate)
        summary.update(identity_summary)
    except Exception as exc:
        failures.append(str(exc))
    expected_status = identity.get("status") if isinstance(identity, dict) else None
    try:
        event_names = validate_events(evidence_dir, expected_status)
        summary["events"] = event_names
    except Exception as exc:
        failures.append(str(exc))
    worker_summary = None
    if identity_summary is not None:
        try:
            worker_summary = validate_worker_phase(
                evidence_dir / "worker",
                gate,
                root_provenance=identity.get("provenance"),
                root_runtime=identity_summary["runtime"],
                root_devices=identity_summary["devices"],
            )
            summary["worker_phase"] = worker_summary
        except Exception as exc:
            failures.append(str(exc))
        try:
            engine = validate_engine_receipts(evidence_dir, gate, identity_summary)
            summary["server"] = engine["server"]
            summary["engine_workers"] = engine["workers"]
            summary["receipts"] = engine["receipts"]
        except Exception as exc:
            failures.append(str(exc))
        try:
            draft = analyze_draft_evidence(evidence_dir, tp)
            draft_path = evidence_dir / "draft-evidence.json"
            if not draft_path.is_file():
                raise ValueError("Missing draft-evidence.json")
            if read(draft_path) != draft:
                raise ValueError("Draft evidence summary mismatch")
            summary["draft"] = draft
        except Exception as exc:
            failures.append(str(exc))
        records = None
        requests_path = evidence_dir / "requests.jsonl"
        try:
            if not requests_path.is_file():
                raise ValueError("Missing requests.jsonl")
            records = rows(requests_path)
            completion = completion_summary(records)
            completion_path = evidence_dir / "completion-gate.json"
            if not completion_path.is_file():
                raise ValueError("Missing completion-gate.json")
            if read(completion_path) != completion:
                raise ValueError("Completion gate summary mismatch")
            summary["requests"] = len(records)
            summary["completion"] = completion
        except Exception as exc:
            failures.append(str(exc))
        try:
            graphs = validate_graphs(evidence_dir, tp)
            summary["graphs"] = graphs
        except Exception as exc:
            failures.append(str(exc))
        if worker_summary is not None:
            try:
                placement = validate_tp2_placement(worker_summary, inventory)
                placement_path = evidence_dir / "placement.json"
                if placement_path.is_file() and read(placement_path) != placement:
                    raise ValueError("TP2 placement evidence mismatch")
                summary["placement"] = placement
                if not placement["intra_package"]:
                    warnings.append("TP2 ranks landed on different inventory packages")
            except Exception as exc:
                failures.append(str(exc))
            try:
                memory = validate_memory(evidence_dir, gate, worker_summary)
                summary["memory"] = memory
                if not memory["available"]:
                    warnings.append(f"per-rank HBM mapping unavailable: {memory['reason']}")
            except Exception as exc:
                failures.append(str(exc))
        if records is not None:
            try:
                parity = validate_parity(evidence_dir, records)
                summary["parity"] = parity
                if parity["status"] == "not-compared":
                    warnings.append(f"TP1 greedy parity not compared: {parity['reason']}")
            except Exception as exc:
                failures.append(str(exc))
        else:
            failures.append("Cannot validate parity without completion requests")
    try:
        accounting = _validate_accounting(evidence_dir, attempt_root, summary)
        summary["slurm_accounting"] = accounting
        covered = (
            accounting is not None
            and accounting.get("location") == "evidence"
            and sha_manifest_contains(evidence_dir, accounting["file"])
        )
        if accounting is not None and not covered:
            warnings.append("Slurm accounting evidence is not covered by manifest")
    except Exception as exc:
        failures.append(str(exc))
    passed = not failures
    non_results = list(TP_NON_RESULTS)
    if summary.get("parity", {}).get("status") == "not-compared":
        non_results.append(
            "TP1 greedy reference parity was not run or supplied; no TP1 parity claim is made."
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": gate,
        "status": "pass" if passed else "fail",
        "action": f"{gate}-qualified" if passed else f"{gate}-rejected",
        "summary": summary,
        "warnings": sorted(set(warnings)),
        "non_results": non_results,
        "failures": failures,
    }


def review_attempt(attempt, gate=GATE, inventory=None):
    if gate in TP_GATES:
        return review_tp_attempt(attempt, gate, inventory)
    evidence_dir, attempt_root = resolve_evidence(attempt)
    reviewer = GATE_REVIEWERS.get(gate)
    if reviewer is None:
        raise ValueError(f"Unsupported gate {gate}")
    failures = []
    warnings = []
    summary = {"gate": gate}
    try:
        manifest_count = validate_manifest(evidence_dir, gate)
        summary["manifest_files"] = manifest_count
    except Exception as exc:
        failures.append(str(exc))
    identity = None
    identity_summary = None
    try:
        identity_path = evidence_dir / "identity.json"
        if not identity_path.is_file():
            raise ValueError("Missing identity.json")
        identity = read(identity_path)
        identity_summary = reviewer["identity"](identity, gate)
        summary.update(identity_summary)
    except Exception as exc:
        failures.append(str(exc))
    expected_status = identity.get("status") if isinstance(identity, dict) else None
    try:
        event_names = validate_events(evidence_dir, expected_status)
        summary["events"] = event_names
    except Exception as exc:
        failures.append(str(exc))
    if identity_summary is not None:
        try:
            topology_path = evidence_dir / "topology.json"
            if not topology_path.is_file():
                raise ValueError("Missing topology.json")
            topology = read(topology_path)
            topology_summary = reviewer["topology"](topology, identity_summary["devices"], gate)
            summary["topology"] = topology_summary
            sources = topology.get("sources", {})
            for name in OPTIONAL_SOURCES:
                if isinstance(sources.get(name), dict) and not sources[name].get("available"):
                    warnings.append(f"optional evidence unavailable: {name}")
            hardware = identity["runtime"]["hardware"]
            if hardware.get("rocm_version") is None:
                warnings.append("rocm version file unavailable")
        except Exception as exc:
            failures.append(str(exc))
    try:
        accounting = _validate_accounting(evidence_dir, attempt_root, summary)
        summary["slurm_accounting"] = accounting
        covered = (
            accounting is not None
            and accounting.get("location") == "evidence"
            and sha_manifest_contains(evidence_dir, accounting["file"])
        )
        if accounting is not None and not covered:
            warnings.append("Slurm accounting evidence is not covered by manifest")
    except Exception as exc:
        failures.append(str(exc))
    passed = not failures
    result = {
        "schema_version": SCHEMA_VERSION,
        "gate": gate,
        "status": "pass" if passed else "fail",
        "action": reviewer["passed_action"] if passed else reviewer["failed_action"],
        "summary": summary,
        "warnings": sorted(set(warnings)),
        "non_results": list(reviewer["non_results"]),
        "failures": failures,
    }
    return result


def sha_manifest_contains(attempt, name):
    try:
        manifest = read(Path(attempt) / "manifest.json")
    except Exception:
        return False
    files = manifest.get("files") if isinstance(manifest, dict) else None
    return isinstance(files, dict) and name in files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inventory_parser = subparsers.add_parser(
        "inventory", help="Collect fail-closed MI250 inventory evidence on an allocated job"
    )
    inventory_parser.add_argument("--model", type=Path, required=True)
    inventory_parser.add_argument("--output", type=Path, required=True)
    worker_parser = subparsers.add_parser(
        "worker", help="Run one torchrun device/collective/attention TP worker rank"
    )
    worker_parser.add_argument("--tp", type=int, choices=TP_SIZES, required=True)
    worker_parser.add_argument("--output", type=Path, required=True)
    tp_parser = subparsers.add_parser(
        "tp", help="Run the direct 4K greedy TP engine gate on one MI250 allocation"
    )
    tp_parser.add_argument("--tp", type=int, choices=TP_SIZES, required=True)
    tp_parser.add_argument("--model", type=Path, required=True)
    tp_parser.add_argument("--output", type=Path, required=True)
    tp_parser.add_argument("--reference", type=Path, help="Optional TP1 greedy reference artifact")
    tp_parser.add_argument(
        "--inventory", type=Path, required=True, help="Reviewed MI250 inventory attempt or evidence directory"
    )
    review_parser = subparsers.add_parser(
        "review", help="Review an inventory or TP attempt offline without torch or vLLM"
    )
    review_parser.add_argument("--gate", choices=("inventory", "tp2"), default="inventory")
    review_parser.add_argument("--attempt", type=Path, required=True)
    review_parser.add_argument(
        "--inventory", type=Path, help="Reviewed MI250 inventory attempt or evidence directory for TP2"
    )
    review_parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "inventory":
        return inventory(args.model, args.output)
    if args.command == "worker":
        return worker(args.tp, args.output)
    if args.command == "tp":
        return tp_gate(args.tp, args.model, args.output, args.reference, args.inventory)
    result = review_attempt(args.attempt, args.gate, args.inventory)
    target = args.output if args.output is not None else args.attempt / "review.json"
    save(target, result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
