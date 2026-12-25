"""Fail-closed MI250 Phase 1 inventory gate and offline attempt reviewer.

No torch, vLLM or transformers module is imported until the allocated GPU
inventory path actually needs it. ``--help`` and ``review`` stay pure CPU.
"""

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from vllm_cdna2 import catalog, runtime
from vllm_cdna2.io import append, read, save, sha

SCHEMA_VERSION = 1
GATE = "inventory"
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
    "Inventory evidence covers one allocated eight-die MI250 node only; TP4/TP8 placement, context profiles and sampler behavior remain unqualified.",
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


def allocation_error(environment, hostname=None):
    """Return why an allocation is not the expected eight-GPU MI250 job."""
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
    if environment.get("SLURM_GPUS_ON_NODE") != str(EXPECTED_GPU_COUNT):
        return "Expected eight allocated GPUs"
    if environment.get("SLURM_JOB_GPUS") != GPU_MASK:
        return "Expected unchanged eight-GPU Slurm job mask"
    for key in OPTIONAL_MASK_KEYS:
        if key in environment and environment[key] != GPU_MASK:
            return f"Ambiguous or narrowed {key} mask"
    return None


def validate_allocation(environment, hostname=None):
    host = socket.gethostname().split(".")[0] if hostname is None else hostname
    error = allocation_error(environment, host)
    if error:
        raise ValueError(error)
    env = {key: environment[key] for key in ALLOCATION_KEYS if key in environment}
    return {
        "job_id": env["SLURM_JOB_ID"],
        "partition": env["SLURM_JOB_PARTITION"],
        "hostname": host,
        "env": env,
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


def snapshot_kfd(raw_dir):
    source = Path("/sys/class/kfd/kfd/topology")
    meta = {
        "available": source.is_dir(),
        "collected": False,
        "nodes": 0,
        "files": 0,
    }
    if not source.is_dir():
        return meta
    dest = raw_dir / "kfd" / "topology"
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in ("generation_id", "system_properties"):
        path = source / name
        if path.is_file():
            data = path.read_bytes()[:MAX_RAW_FILE_BYTES]
            _write_bytes(dest / name, data)
            count += 1
    nodes_dir = source / "nodes"
    nodes = 0
    if nodes_dir.is_dir():
        for node_dir in sorted(nodes_dir.iterdir(), key=_numeric_dir_key):
            if not node_dir.is_dir() or not re.fullmatch(r"[0-9]+", node_dir.name):
                continue
            nodes += 1
            for name in ("gpu_id", "name", "properties"):
                path = node_dir / name
                if path.is_file():
                    _write_bytes(
                        dest / "nodes" / node_dir.name / name, path.read_bytes()[:MAX_RAW_FILE_BYTES]
                    )
                    count += 1
            links_dir = node_dir / "io_links"
            if links_dir.is_dir():
                for link_dir in sorted(links_dir.iterdir(), key=_numeric_dir_key):
                    if not link_dir.is_dir():
                        continue
                    props = link_dir / "properties"
                    if props.is_file():
                        target = dest / "nodes" / node_dir.name / "io_links" / link_dir.name / "properties"
                        _write_bytes(target, props.read_bytes()[:MAX_RAW_FILE_BYTES])
                        count += 1
    meta.update(collected=count > 0 and nodes > 0, nodes=nodes, files=count)
    return meta


def _numeric_dir_key(path):
    return (0, int(path.name)) if path.name.isdigit() else (1, path.name)


def snapshot_drm(raw_dir):
    source = Path("/sys/class/drm")
    meta = {"available": source.is_dir(), "collected": False, "cards": 0, "renders": 0}
    if not source.is_dir():
        return meta
    entries = list(source.iterdir())
    cards = []
    for entry in sorted(entries, key=_numeric_dir_key):
        if not re.fullmatch(r"card[0-9]+", entry.name):
            continue
        device_link = entry / "device"
        if not device_link.exists():
            continue
        resolved = str(device_link.resolve())
        bdf = _bdf_from_path(resolved)
        attrs = {}
        missing = []
        for name in DRM_ATTRS:
            path = device_link / name
            if path.is_file():
                value = read_optional_text(path, limit=1 << 20)
                attrs[name] = None if value is None else value.strip()
            else:
                missing.append(name)
        hive = {}
        hive_dir = device_link / "xgmi_hive_info"
        if hive_dir.is_dir():
            for path in sorted(hive_dir.rglob("*")):
                if path.is_file() and len(hive) < 64:
                    value = read_optional_text(path, limit=4096)
                    if value is not None:
                        hive[path.relative_to(hive_dir).as_posix()] = value.strip()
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
        if not device_link.exists():
            continue
        resolved = str(device_link.resolve())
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


def parse_drm(raw_dir):
    cards_path = Path(raw_dir) / "drm" / "cards.json"
    if not cards_path.is_file():
        raise ValueError("Missing DRM card snapshot")
    doc = read(cards_path)
    cards = doc.get("cards") if isinstance(doc, dict) else doc
    if not isinstance(cards, list):
        raise ValueError("Malformed DRM card snapshot")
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
        if not isinstance(card, dict):
            raise ValueError("Malformed DRM card record")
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
    for name, digest in files.items():
        if not isinstance(name, str) or name.startswith("/") or ".." in Path(name).parts:
            raise ValueError("Invalid manifest path")
        if not isinstance(digest, str) or HEX64.fullmatch(digest) is None:
            raise ValueError(f"Invalid manifest digest for {name}")
    required = {"identity.json", "topology.json", "events.jsonl"}
    if not required <= set(files):
        raise ValueError("Manifest is missing required evidence files")
    for name, digest in files.items():
        path = attempt / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing manifest evidence file {name}")
        if sha(path) != digest:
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


def _normalize_accounting(record):
    allowed = {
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
    output = []
    stack = [record]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(reversed(item))
        elif isinstance(item, dict):
            flat = {}
            for key, value in item.items():
                normalized = str(key).strip().lower().replace(" ", "_").replace("-", "_")
                if normalized in allowed and not isinstance(value, (dict, list)):
                    flat[normalized] = value
            if flat:
                output.append(dict(sorted(flat.items())))
            for key, value in item.items():
                if isinstance(value, (dict, list)):
                    stack.append(value)
    return sorted(output, key=lambda row: json.dumps(row, sort_keys=True))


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


GATE_REVIEWERS = {
    "inventory": {
        "identity": validate_identity,
        "topology": validate_topology,
        "passed_action": "inventory-qualified",
        "failed_action": "inventory-rejected",
        "non_results": NON_RESULTS,
    },
}


def review_attempt(attempt, gate=GATE):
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
    review_parser = subparsers.add_parser(
        "review", help="Review an inventory attempt offline without torch or vLLM"
    )
    review_parser.add_argument("--attempt", type=Path, required=True)
    review_parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "inventory":
        return inventory(args.model, args.output)
    result = review_attempt(args.attempt)
    target = args.output if args.output is not None else args.attempt / "review.json"
    save(target, result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
