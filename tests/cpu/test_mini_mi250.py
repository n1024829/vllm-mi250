"""Offline MI250 inventory helpers, raw derivation and fail-closed review."""

import copy
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts import mini_mi250 as inv
from vllm_cdna2 import runtime
from vllm_cdna2.io import digest, save, save_rows
from vllm_cdna2.models.inkling2 import dspark

ROOT = Path(__file__).resolve().parents[2]
DEVICE_BYTES = 68_702_699_520
# Passed MI250 inventory job 12819 package map on electra018.
PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7))
BDFS = (
    "0000:29:00.0",
    "0000:2c:00.0",
    "0000:2f:00.0",
    "0000:32:00.0",
    "0000:ad:00.0",
    "0000:b0:00.0",
    "0000:b3:00.0",
    "0000:b6:00.0",
)


def allocation_env():
    return {
        "SLURM_JOB_ID": "12345",
        "SLURM_JOB_PARTITION": "MI250",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_NNODES": "1",
        "SLURMD_NODENAME": "electra018",
        "SLURM_GPUS_ON_NODE": "8",
        "SLURM_JOB_GPUS": inv.GPU_MASK,
        "ROCR_VISIBLE_DEVICES": inv.GPU_MASK,
    }


def bdf(index):
    return BDFS[index]


def valid_devices():
    return [
        {
            "index": index,
            "arch": "gfx90a",
            "name": "AMD Instinct MI250 OAM",
            "bytes": DEVICE_BYTES,
            "supported": True,
        }
        for index in range(inv.EXPECTED_GPU_COUNT)
    ]


def package_labels():
    labels = {}
    members = {}
    for package_index, pair in enumerate(PAIRS):
        label = f"package{package_index}"
        for die_index, member in enumerate(pair):
            labels[member] = (label, die_index)
            members[label] = list(pair)
    return labels, members


def checkpoint_record():
    _, files = inv._model_assets()
    target = files[inv.TARGET_WEIGHT]
    mtp = files[inv.MTP_WEIGHT]
    return {
        "path": "/model",
        "revision": inv.PINNED_REVISION,
        "target": {"name": target["name"], "sha256": target["sha256"], "size": target["size"]},
        "mtp": {"name": mtp["name"], "sha256": mtp["sha256"], "size": mtp["size"]},
        "checkpoint_check": [],
        "draft": {
            "name": mtp["name"],
            "size": mtp["size"],
            "sha256": mtp["sha256"],
            "git_blob": mtp["git_blob"],
            "target_revision": inv.PINNED_REVISION,
            "tensors": 32,
        },
        "identity": "c" * 64,
    }


def runtime_record():
    lock = runtime.runtime()
    site = runtime.site_hash()
    return {
        "lock": lock,
        "check_version": runtime.rocm_build(),
        "rocm_build": runtime.rocm_build(),
        "match": True,
        "site_hash": site,
        "build_identity": inv.expected_build_identity(site),
        "torch_version": "2.10.0+rocm10.1",
        "hip_version": "7.0.0",
        "host": {
            "hostname": "electra018",
            "kernel_release": "6.1.0",
            "uname": {
                "sysname": "Linux",
                "nodename": "electra018",
                "release": "6.1.0",
                "version": "#1",
                "machine": "x86_64",
            },
        },
        "hardware": {
            "cpu_model": "AMD EPYC 7763",
            "cpu_count": 128,
            "amdgpu_driver_version": "6.10.5",
            "rocm_version": "10.1.0",
        },
    }


def identity_document():
    return {
        "schema_version": 1,
        "gate": "inventory",
        "status": "complete",
        "failure": None,
        "allocation": {
            "job_id": "12345",
            "partition": "MI250",
            "hostname": "electra018",
            "env": allocation_env(),
        },
        "provenance": {
            "head_sha": "a" * 40,
            "source_sha256": "b" * 64,
            "sif_sha256": "d" * 64,
            "wheel_sha256": "e" * 64,
        },
        "runtime": runtime_record(),
        "checkpoint": checkpoint_record(),
        "devices": valid_devices(),
    }


def topology_document(package_source="amd-smi:oam_id"):
    devices = valid_devices()
    labels, members = package_labels()
    high_pairs = {tuple(sorted(pair)) for pair in PAIRS}
    dies = []
    links = []
    for index in range(inv.EXPECTED_GPU_COUNT):
        label, die_index = labels[index]
        oam_id = label.removeprefix("package") if package_source == "amd-smi:oam_id" else None
        serial = f"SN-{index}" if package_source != "kfd:xgmi_bandwidth" else None
        dies.append(
            {
                "index": index,
                "rocr": index,
                "kfd_node": 10 + index,
                "gpu_id": 1000 + index,
                "bdf": bdf(index),
                "drm_render_minor": 128 + index,
                "card": f"card{index}",
                "package": label,
                "die": die_index,
                "numa": index % 2,
                "bytes": DEVICE_BYTES,
                "vram_total_bytes": DEVICE_BYTES,
                "arch": "gfx90a",
                "name": devices[index]["name"],
                "supported": True,
                "oam_id": oam_id,
                "serial": serial,
                "serial_source": "sysfs:serial_number" if serial else None,
                "unique_id": f"UID-{index}",
                "hive_id": 1,
                "xgmi_hive_id": "1",
                "kfd_gfx_target_version": 90010,
            }
        )
    for a, b in inv.ALL_PAIRS:
        high = (a, b) in high_pairs
        links.append(
            {
                "a": a,
                "b": b,
                "type": "XGMI",
                "enabled": True,
                "source": "kfd_io_links",
                "weight": 15,
                "min_bandwidth": 400000 if high else 100000,
                "max_bandwidth": 400000 if high else 100000,
                "bandwidth_source": "kfd_io_links",
            }
        )
    packages = [
        {
            "package": f"package{index}",
            "dies": members[f"package{index}"],
            "bdfs": [bdf(member) for member in members[f"package{index}"]],
        }
        for index in range(inv.EXPECTED_PACKAGES)
    ]
    criteria = inv.compute_criteria(dies, devices, packages, links, package_source)
    return {
        "schema_version": 1,
        "gate": "inventory",
        "status": "complete",
        "failure": None,
        "fabric": "XGMI",
        "rocr_source": "kfd_node_order",
        "rocr_mapping": [
            {
                "index": die["index"],
                "rocr": die["rocr"],
                "kfd_node": die["kfd_node"],
                "gpu_id": die["gpu_id"],
                "bdf": die["bdf"],
                "drm_render_minor": die["drm_render_minor"],
            }
            for die in dies
        ],
        "sources": {
            "kfd": {"available": True, "collected": True, "nodes": 8, "files": 40},
            "drm": {"available": True, "collected": True, "cards": 8, "renders": 8},
            "rocminfo": {"available": False, "collected": False},
            "amd-smi": {"available": True, "collected": True},
            "rocm-smi": {"available": False, "collected": False},
            "lspci": {"available": False, "collected": False},
        },
        "package_source": package_source,
        "package_sources": [package_source],
        "dies": dies,
        "packages": packages,
        "xgmi": {
            "observed": True,
            "type": "XGMI",
            "complete": True,
            "edges": [[a, b] for a, b in inv.ALL_PAIRS],
            "links": links,
        },
        "criteria": criteria,
    }


def complete_events():
    return [
        {"event": "start", "gate": "inventory"},
        {"event": "progress", "gate": "inventory", "stage": "allocation"},
        {"event": "complete", "status": "complete"},
    ]


def rewrite_manifest(attempt, gate="inventory"):
    inv._write_manifest(attempt, gate)


def make_attempt(tmp_path, *, package_source="amd-smi:oam_id", name="attempt"):
    attempt = tmp_path / name
    attempt.mkdir()
    save(attempt / "identity.json", identity_document())
    save(attempt / "topology.json", topology_document(package_source))
    (attempt / "events.jsonl").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in complete_events()),
        encoding="utf-8",
    )
    rewrite_manifest(attempt)
    return attempt


def mutate_json(path, mutator):
    data = json.loads(path.read_text(encoding="utf-8"))
    mutator(data)
    save(path, data)


def test_allocation_accepts_exact_mi250_job():
    assert inv.allocation_error(allocation_env(), "electra018") is None
    record = inv.validate_allocation(allocation_env(), "electra018")
    assert record["job_id"] == "12345" and record["partition"] == "MI250"
    assert record["env"]["SLURM_JOB_GPUS"] == inv.GPU_MASK
    optional = allocation_env()
    optional.pop("ROCR_VISIBLE_DEVICES")
    assert inv.allocation_error(optional, "electra018") is None


@pytest.mark.parametrize(
    "change",
    [
        {"SLURM_JOB_ID": ""},
        {"SLURM_JOB_ID": "0"},
        {"SLURM_JOB_ID": "job"},
        {"SLURM_JOB_PARTITION": "MI210"},
        {"SLURM_JOB_NUM_NODES": "2"},
        {"SLURM_NNODES": "2"},
        {"SLURMD_NODENAME": "electra019"},
        {"SLURM_GPUS_ON_NODE": "4"},
        {"SLURM_JOB_GPUS": "0,1,2,3,4,5,6"},
        {"SLURM_STEP_GPUS": "0,1,2,3"},
        {"ROCR_VISIBLE_DEVICES": "0,1,2,3,4,5,6"},
        {"HIP_VISIBLE_DEVICES": "0"},
        {"CUDA_VISIBLE_DEVICES": ""},
        {"GPU_DEVICE_ORDINAL": "0,1,2,3,4,5,6,7,8"},
    ],
)
def test_allocation_rejects_bad_context(change):
    environment = allocation_env() | change
    with pytest.raises(ValueError):
        inv.validate_allocation(environment, "electra018")


def test_allocation_rejects_wrong_hostname():
    environment = allocation_env()
    with pytest.raises(ValueError):
        inv.validate_allocation(environment, "electra019")
    no_node = allocation_env()
    no_node.pop("SLURMD_NODENAME")
    assert inv.allocation_error(no_node, "electra018") is None


def test_inventory_records_effective_rocr_mask_when_absent():
    environment = allocation_env()
    environment.pop("ROCR_VISIBLE_DEVICES")
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        environment.pop(key, None)
    record = inv.validate_allocation(environment, "electra018")
    assert record["env"]["ROCR_VISIBLE_DEVICES"] == inv.GPU_MASK
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        assert key not in record["env"]
    assert "ROCR_VISIBLE_DEVICES" not in environment
    inv.export_effective_rocr(environment, record)
    assert environment["ROCR_VISIBLE_DEVICES"] == inv.GPU_MASK
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        assert key not in environment


def test_mask_rejections_report_actual_and_expected():
    environment = allocation_env()
    environment["ROCR_VISIBLE_DEVICES"] = "0,1,2"
    error = inv.allocation_error(environment, "electra018")
    assert error and "'0,1,2'" in error and inv.GPU_MASK in error
    environment = tp_allocation_env(2, "4,5")
    environment["HIP_VISIBLE_DEVICES"] = "0,1"
    error = inv.allocation_error(environment, "electra018", gate="tp2")
    assert error and "'0,1'" in error and "'4,5'" in error
    environment = tp_allocation_env(2, "0,1,2")
    error = inv.allocation_error(environment, "electra018", gate="tp2")
    assert error and "'0,1,2'" in error and "two unique" in error


def test_provenance_validation():
    environment = {
        "HEAD_SHA": "a" * 40,
        "SOURCE_SHA256": "b" * 64,
        "SIF_SHA256": "c" * 64,
        "WHEEL_SHA256": "d" * 64,
    }
    assert inv.validate_provenance(environment)["head_sha"] == "a" * 40
    for key in environment:
        bad = dict(environment)
        bad[key] = "bad"
        with pytest.raises(ValueError):
            inv.validate_provenance(bad)


def test_review_accepts_valid_inventory(tmp_path):
    attempt = make_attempt(tmp_path)
    result = inv.review_attempt(attempt)
    assert result["status"] == "pass"
    assert result["action"] == "inventory-qualified"
    assert result["failures"] == []
    assert result["summary"]["topology"]["packages"] == {
        "package0": [0, 1],
        "package1": [2, 3],
        "package2": [4, 5],
        "package3": [6, 7],
    }
    assert result["summary"]["topology"]["xgmi_edges"] == 28
    assert result["summary"]["slurm_accounting"] is None
    assert "optional evidence unavailable: rocminfo" in result["warnings"]
    assert any("No model weights" in line for line in result["non_results"])
    assert inv.review_attempt(attempt) == result


def test_review_accepts_bandwidth_package_source(tmp_path):
    attempt = make_attempt(tmp_path, package_source="kfd:xgmi_bandwidth")
    result = inv.review_attempt(attempt)
    assert result["status"] == "pass"
    assert result["summary"]["topology"]["package_source"] == "kfd:xgmi_bandwidth"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["checkpoint"]["target"].__setitem__("sha256", "0" * 64),
        lambda d: d["checkpoint"]["mtp"].__setitem__("sha256", "0" * 64),
        lambda d: d["checkpoint"].__setitem__("revision", "1" * 40),
        lambda d: d["checkpoint"].__setitem__("checkpoint_check", ["missing"]),
        lambda d: d["checkpoint"]["draft"].__setitem__("sha256", "0" * 64),
        lambda d: d["checkpoint"].__setitem__("identity", "bad"),
        lambda d: d["runtime"].__setitem__("check_version", "0.35.0+rocm999"),
        lambda d: d["runtime"].__setitem__("site_hash", "0" * 64),
        lambda d: d["runtime"]["build_identity"].__setitem__("mini_fusion", "A"),
        lambda d: d["runtime"].__setitem__("hip_version", ""),
        lambda d: d["runtime"]["hardware"].__setitem__("cpu_model", ""),
        lambda d: d["provenance"].pop("wheel_sha256"),
        lambda d: d["provenance"].__setitem__("head_sha", "bad"),
        lambda d: d["allocation"].__setitem__("hostname", "electra019"),
        lambda d: d["allocation"]["env"].__setitem__("SLURM_JOB_GPUS", "0,1"),
        lambda d: d["devices"][0].__setitem__("arch", "gfx942"),
        lambda d: d["devices"][0].__setitem__("supported", False),
        lambda d: d["devices"][0].__setitem__("bytes", 0),
        lambda d: d["devices"].pop(),
    ],
)
def test_identity_pin_and_identity_mutations_rejected(tmp_path, mutator):
    attempt = make_attempt(tmp_path)
    mutate_json(attempt / "identity.json", mutator)
    rewrite_manifest(attempt)
    result = inv.review_attempt(attempt)
    assert result["status"] == "fail" and result["failures"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda topo: topo["dies"][1].__setitem__("bdf", topo["dies"][0]["bdf"]),
        lambda topo: topo["dies"][1].__setitem__("rocr", topo["dies"][0]["rocr"]),
        lambda topo: topo["dies"].pop(),
        lambda topo: topo.__setitem__("package_source", "product-name"),
        lambda topo: [
            die.__setitem__("oam_id", str((index + 1) % 4)) for index, die in enumerate(topo["dies"])
        ],
        lambda topo: [die.__setitem__("oam_id", None) for die in topo["dies"]],
        lambda topo: topo["xgmi"]["links"].pop(),
        lambda topo: topo["xgmi"].__setitem__("edges", topo["xgmi"]["edges"][:-1]),
        lambda topo: topo["xgmi"].__setitem__("observed", False),
        lambda topo: topo["xgmi"]["links"][0].__setitem__("enabled", False),
        lambda topo: topo["xgmi"]["links"][0].__setitem__("type", "PCIE"),
        lambda topo: topo["sources"]["kfd"].__setitem__("collected", False),
        lambda topo: topo["sources"]["drm"].__setitem__("available", False),
        lambda topo: topo["sources"]["rocminfo"].__setitem__("collected", True),
        lambda topo: topo["criteria"].__setitem__("xgmi_complete", False),
        lambda topo: topo["packages"].pop(),
        lambda topo: topo["rocr_mapping"].pop(),
        lambda topo: topo["dies"][0].__setitem__("numa", -1),
        lambda topo: topo["dies"][0].__setitem__("package", "package9"),
        lambda topo: topo["xgmi"]["links"][0].__setitem__("max_bandwidth", 0),
    ],
)
def test_topology_gate_mutations_rejected(tmp_path, mutator):
    attempt = make_attempt(tmp_path)
    mutate_json(attempt / "topology.json", mutator)
    rewrite_manifest(attempt)
    result = inv.review_attempt(attempt)
    assert result["status"] == "fail" and result["failures"]


def test_wrong_bandwidth_package_pairing_rejected(tmp_path):
    attempt = make_attempt(tmp_path, package_source="kfd:xgmi_bandwidth")
    mutate_json(
        attempt / "topology.json",
        lambda topo: [
            link.__setitem__("max_bandwidth", 100000 if (link["a"], link["b"]) in PAIRS else 400000)
            for link in topo["xgmi"]["links"]
        ],
    )
    rewrite_manifest(attempt)
    result = inv.review_attempt(attempt)
    assert result["status"] == "fail"
    assert any("Package pairing" in failure for failure in result["failures"])


def test_manifest_tamper_missing_and_extra_files(tmp_path):
    attempt = make_attempt(tmp_path)
    identity = json.loads((attempt / "identity.json").read_text(encoding="utf-8"))
    identity["allocation"]["job_id"] = "99999"
    save(attempt / "identity.json", identity)
    assert inv.review_attempt(attempt)["status"] == "fail"

    missing = make_attempt(tmp_path, name="missing")
    (missing / "topology.json").unlink()
    assert any("Missing manifest evidence" in item for item in inv.review_attempt(missing)["failures"])

    extra = make_attempt(tmp_path, name="extra")
    (extra / "extra.txt").write_text("unlisted\n", encoding="utf-8")
    assert any("Unlisted evidence" in item for item in inv.review_attempt(extra)["failures"])

    no_manifest = make_attempt(tmp_path, name="no-manifest")
    (no_manifest / "manifest.json").unlink()
    assert any("manifest.json" in item for item in inv.review_attempt(no_manifest)["failures"])


@pytest.mark.parametrize(
    "events",
    [
        complete_events()[1:],
        complete_events()[:-1],
        complete_events() + [{"event": "failed", "status": "failed", "failure": "late"}],
        complete_events()[:2] + [{"event": "complete", "status": "failed"}],
        [{"event": "start", "gate": "inventory"}, "bad"],
    ],
)
def test_events_lifecycle_mutations_rejected(tmp_path, events):
    attempt = make_attempt(tmp_path)
    if events and events[-1] == "bad":
        text = json.dumps(events[0]) + "\n{bad json}\n"
    else:
        text = "".join(json.dumps(event) + "\n" for event in events)
    (attempt / "events.jsonl").write_text(text, encoding="utf-8")
    rewrite_manifest(attempt)
    assert inv.review_attempt(attempt)["status"] == "fail"


def test_failed_attempt_cannot_pass_review(tmp_path):
    attempt = tmp_path / "failed"
    attempt.mkdir()
    identity = {
        "schema_version": 1,
        "gate": "inventory",
        "status": "failed",
        "failure": "ValueError: Expected one allocated node",
    }
    topology = {"schema_version": 1, "gate": "inventory", "status": "failed", "failure": identity["failure"]}
    save(attempt / "identity.json", identity)
    save(attempt / "topology.json", topology)
    events = [
        {"event": "start", "gate": "inventory"},
        {"event": "failed", "status": "failed", "failure": identity["failure"]},
    ]
    (attempt / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    rewrite_manifest(attempt)
    result = inv.review_attempt(attempt)
    assert result["status"] == "fail"
    assert result["action"] == "inventory-rejected"
    assert any("Inventory status is 'failed'" in item for item in result["failures"])


def test_slurm_accounting_recorded_and_checked(tmp_path):
    attempt = make_attempt(tmp_path)
    accounting = [
        {
            "JobID": "12345",
            "Partition": "MI250",
            "State": "COMPLETED",
            "ExitCode": "0:0",
            "User": "private",
        }
    ]
    (attempt / "slurm-accounting.json").write_text(json.dumps(accounting), encoding="utf-8")
    result = inv.review_attempt(attempt)
    assert result["status"] == "pass"
    assert result["summary"]["slurm_accounting"]["file"] == "slurm-accounting.json"
    assert result["summary"]["slurm_accounting"]["location"] == "evidence"
    assert result["summary"]["slurm_accounting"]["records"] == [
        {"exit_code": "0:0", "jobid": "12345", "partition": "MI250", "state": "COMPLETED"}
    ]
    assert "Slurm accounting evidence is not covered by manifest" in result["warnings"]
    rewrite_manifest(attempt)
    covered = inv.review_attempt(attempt)
    assert covered["status"] == "pass"
    assert covered["summary"]["slurm_accounting"]["location"] == "evidence"
    assert not any("not covered by manifest" in warning for warning in covered["warnings"])

    (attempt / "slurm-accounting.json").write_text(
        json.dumps([{"JobID": "12345", "Partition": "MI210", "State": "COMPLETED", "ExitCode": "0:0"}]),
        encoding="utf-8",
    )
    rewrite_manifest(attempt)
    assert inv.review_attempt(attempt)["status"] == "fail"


def test_slurm_accounting_rejects_failed_cancelled_and_bad_exit(tmp_path):
    for index, row in enumerate(
        (
            {"JobID": "12345", "Partition": "MI250", "State": "FAILED", "ExitCode": "0:0"},
            {"JobID": "12345", "Partition": "MI250", "State": "CANCELLED", "ExitCode": "0:0"},
            {"JobID": "12345", "Partition": "MI250", "State": "COMPLETED", "ExitCode": "0:1"},
            {"JobID": "12345", "Partition": "MI250", "State": "COMPLETED", "ExitCode": "1:0"},
            {"JobID": "12345", "Partition": "MI250", "State": "COMPLETED"},
        )
    ):
        attempt = make_attempt(tmp_path, name=f"accounting-{index}")
        (attempt / "slurm-accounting.json").write_text(json.dumps([row]), encoding="utf-8")
        rewrite_manifest(attempt)
        result = inv.review_attempt(attempt)
        assert result["status"] == "fail"
        assert any("Slurm accounting" in failure for failure in result["failures"])


def test_review_accepts_wrapper_attempt_root_and_accounting(tmp_path):
    root = tmp_path / "attempt-12345"
    root.mkdir()
    (root / "scratch").mkdir()
    (root / "run.log").write_text("run log\n", encoding="utf-8")
    (root / "scratch" / "site.txt").write_text("scratch\n", encoding="utf-8")
    evidence = make_attempt(root, name="evidence")

    assert inv.resolve_evidence(root) == (evidence, root)
    assert inv.resolve_evidence(evidence) == (evidence, evidence)
    assert inv.review_attempt(root)["status"] == "pass"
    assert inv.review_attempt(evidence)["status"] == "pass"

    accounting = [
        {
            "JobID": "12345.batch",
            "Partition": "MI250",
            "State": "COMPLETED",
            "ExitCode": "0:0",
            "User": "private",
        }
    ]
    (root / "sacct.json").write_text(json.dumps(accounting), encoding="utf-8")
    result = inv.review_attempt(root)
    assert result["status"] == "pass"
    assert result["summary"]["slurm_accounting"]["file"] == "sacct.json"
    assert result["summary"]["slurm_accounting"]["location"] == "attempt_root"
    assert result["summary"]["slurm_accounting"]["records"] == [
        {"exit_code": "0:0", "jobid": "12345.batch", "partition": "MI250", "state": "COMPLETED"}
    ]
    assert "Slurm accounting evidence is not covered by manifest" in result["warnings"]

    env = _subprocess_env()
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.mini_mi250", "review", "--attempt", str(root)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads((root / "review.json").read_text(encoding="utf-8"))["status"] == "pass"
    assert not (evidence / "review.json").exists()


def test_valid_checkpoint_pins_and_mutations():
    record = checkpoint_record()
    summary = inv.validate_checkpoint(record)
    assert summary["target_sha256"] == inv.PINNED_TARGET_SHA256
    for mutator in (
        lambda d: d["target"].__setitem__("sha256", "0" * 64),
        lambda d: d["mtp"].__setitem__("sha256", "0" * 64),
        lambda d: d.__setitem__("revision", "1" * 40),
        lambda d: d.__setitem__("checkpoint_check", ["missing"]),
        lambda d: d["draft"].__setitem__("sha256", "0" * 64),
        lambda d: d["draft"].__setitem__("tensors", 0),
        lambda d: d["target"].__setitem__("size", 1),
    ):
        bad = copy.deepcopy(record)
        mutator(bad)
        with pytest.raises(ValueError):
            inv.validate_checkpoint(bad)


def fake_raw_evidence(raw, *, oam_ids=None, equal_bandwidth=False, drop_link=False):
    nodes = raw / "kfd" / "topology" / "nodes"
    cards = []
    renders = {}
    for index in range(inv.EXPECTED_GPU_COUNT):
        node_id = 10 + index
        node = nodes / str(node_id)
        node.mkdir(parents=True)
        (node / "gpu_id").write_text(f"{1000 + index}\n", encoding="utf-8")
        properties = [
            f"location_id {(int(bdf(index).split(':')[1], 16) << 8)}\n",
            "domain 0\n",
            f"drm_render_minor {128 + index}\n",
            "hive_id 1\n",
            "gfx_target_version 90010\n",
        ]
        (node / "properties").write_text("".join(properties), encoding="utf-8")
        for other in range(inv.EXPECTED_GPU_COUNT):
            if other == index:
                continue
            if drop_link and {index, other} == {0, 7}:
                continue
            target = 10 + other
            link = node / "io_links" / str(other)
            link.mkdir(parents=True)
            high = tuple(sorted((index, other))) in {tuple(sorted(pair)) for pair in PAIRS}
            bandwidth = 200000 if equal_bandwidth else (400000 if high else 100000)
            (link / "properties").write_text(
                "\n".join(
                    [
                        "type 11",
                        f"node_from {node_id}",
                        f"node_to {target}",
                        "flags 1",
                        "weight 15",
                        f"min_bandwidth {bandwidth}",
                        f"max_bandwidth {bandwidth}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
        cards.append(
            {
                "card": f"card{index}",
                "device_link": f"/sys/devices/pci0000:00/0000:{0x11 + index:02x}:00.0",
                "bdf": bdf(index),
                "attrs": {
                    "numa_node": str(index % 2),
                    "mem_info_vram_total": str(DEVICE_BYTES),
                    "serial_number": f"SN-{index}",
                    "unique_id": f"UID-{index}",
                },
                "attrs_missing": [],
                "xgmi_hive_info": {},
            }
        )
        renders[f"renderD{128 + index}"] = {
            "device_link": f"/sys/devices/pci0000:00/0000:{0x11 + index:02x}:00.0",
            "bdf": bdf(index),
        }
    save(raw / "drm" / "cards.json", {"cards": cards})
    save(raw / "drm" / "renders.json", renders)
    commands = []
    if oam_ids is not None:
        document = [
            {"gpu": index, "bdf": bdf(index), "oam_id": str(oam_ids[index])}
            for index in range(inv.EXPECTED_GPU_COUNT)
        ]
        save(raw / "tools" / "amd-smi-list.out", document)
        commands = [
            {
                "name": "amd-smi-list",
                "available": True,
                "collected": True,
                "stdout_file": "tools/amd-smi-list.out",
            }
        ]
    save(raw / "tools" / "commands.json", commands)


def test_build_topology_from_raw_kfd_and_drm_evidence(tmp_path):
    raw = tmp_path / "raw"
    fake_raw_evidence(raw)
    topology = inv.build_topology(raw, valid_devices())
    assert topology["package_source"] == "kfd:xgmi_bandwidth"
    assert topology["packages"] == [
        {"package": f"package{i}", "dies": list(PAIRS[i]), "bdfs": [bdf(m) for m in PAIRS[i]]}
        for i in range(4)
    ]
    assert topology["xgmi"]["complete"] is True
    assert len(topology["xgmi"]["links"]) == 28
    assert topology["dies"][0]["bdf"] == bdf(0)


def test_build_topology_accepts_oam_id_source(tmp_path):
    raw = tmp_path / "raw"
    nonconsecutive = [0, 1, 2, 3, 0, 1, 2, 3]
    fake_raw_evidence(raw, oam_ids=nonconsecutive, equal_bandwidth=True)
    topology = inv.build_topology(raw, valid_devices())
    assert topology["package_source"] == "amd-smi:oam_id"
    assert topology["packages"][0]["dies"] == [0, 4]


def test_build_topology_fails_closed_without_package_or_xgmi_evidence(tmp_path):
    raw = tmp_path / "raw"
    fake_raw_evidence(raw, equal_bandwidth=True)
    with pytest.raises(ValueError, match="four packages"):
        inv.build_topology(raw, valid_devices())

    dropped = tmp_path / "dropped"
    fake_raw_evidence(dropped, drop_link=True)
    with pytest.raises(ValueError, match="Incomplete"):
        inv.build_topology(dropped, valid_devices())


def _subprocess_env():
    env = os.environ.copy()
    paths = [str(ROOT / "src"), str(ROOT)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def test_help_and_import_are_import_light():
    env = _subprocess_env()
    help_result = subprocess.run(
        [sys.executable, "-m", "scripts.mini_mi250", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    assert "inventory" in help_result.stdout and "review" in help_result.stdout
    import_result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import scripts.mini_mi250; "
            "assert not any(m in sys.modules for m in ('torch', 'vllm', 'transformers'))",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert import_result.returncode == 0, import_result.stderr


def test_cli_review_writes_deterministic_review(tmp_path):
    attempt = make_attempt(tmp_path)
    env = _subprocess_env()
    command = [sys.executable, "-m", "scripts.mini_mi250", "review", "--attempt", str(attempt)]
    first = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr
    review_path = attempt / "review.json"
    first_bytes = review_path.read_bytes()
    assert json.loads(first_bytes)["status"] == "pass"
    second = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert second.returncode == 0
    assert review_path.read_bytes() == first_bytes

    failed = tmp_path / "failed"
    failed.mkdir()
    save(
        failed / "identity.json",
        {"schema_version": 1, "gate": "inventory", "status": "failed", "failure": "ValueError: bad"},
    )
    save(
        failed / "topology.json",
        {"schema_version": 1, "gate": "inventory", "status": "failed", "failure": "ValueError: bad"},
    )
    (failed / "events.jsonl").write_text(
        json.dumps({"event": "start"})
        + "\n"
        + json.dumps({"event": "failed", "status": "failed", "failure": "ValueError: bad"})
        + "\n",
        encoding="utf-8",
    )
    rewrite_manifest(failed)
    bad = subprocess.run(
        [sys.executable, "-m", "scripts.mini_mi250", "review", "--attempt", str(failed)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 1
    report = json.loads((failed / "review.json").read_text(encoding="utf-8"))
    assert report["status"] == "fail" and report["action"] == "inventory-rejected"


def proposal_provenance():
    return {
        "HEAD_SHA": "a" * 40,
        "SOURCE_SHA256": "b" * 64,
        "SIF_SHA256": "d" * 64,
        "WHEEL_SHA256": "e" * 64,
    }


def tp_allocation_env(tp=2, mask=None):
    if mask is None:
        mask = ",".join(str(rank) for rank in range(tp))
    return {
        "SLURM_JOB_ID": "12345",
        "SLURM_JOB_PARTITION": "MI250",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_NNODES": "1",
        "SLURMD_NODENAME": "electra018",
        "SLURM_GPUS_ON_NODE": str(tp),
        "SLURM_JOB_GPUS": mask,
        "ROCR_VISIBLE_DEVICES": mask,
    }


def worker_env(tp=2, mask=None, rank=0, master_port="29500"):
    return {
        **tp_allocation_env(tp, mask),
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "WORLD_SIZE": str(tp),
        "LOCAL_WORLD_SIZE": str(tp),
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": master_port,
    }


def tp_devices(tp=2):
    return [
        {
            "index": index,
            "arch": "gfx90a",
            "name": "AMD Instinct MI250 OAM",
            "bytes": DEVICE_BYTES,
            "supported": True,
        }
        for index in range(tp)
    ]


def build_worker_rank(worker_dir, gate, tp, rank, allocation_env, devices, provenance, runtime_rec):
    rank_dir = worker_dir / f"rank-{rank}"
    rank_dir.mkdir(parents=True)
    allocation = inv.validate_allocation(allocation_env, "electra018", gate=gate)
    device = {
        "schema_version": 1,
        "tp": tp,
        "rank": rank,
        "index": rank,
        "rocr_index": rank,
        "placement": allocation["gpu_ids"][rank],
        "name": devices[rank]["name"],
        "arch": devices[rank]["arch"],
        "bytes": devices[rank]["bytes"],
        "supported": True,
        "bdf": bdf(allocation["gpu_ids"][rank]),
        "unique_id": f"GPU-UID-{rank}",
        "env": {
            key: allocation["env"][key]
            for key in (
                "SLURM_JOB_ID",
                "SLURM_JOB_PARTITION",
                "SLURM_JOB_GPUS",
                "SLURM_GPUS_ON_NODE",
                "ROCR_VISIBLE_DEVICES",
            )
            if key in allocation["env"]
        }
        | {"ROCR_VISIBLE_DEVICES": allocation["env"].get("ROCR_VISIBLE_DEVICES")},
    }
    identity = {
        "schema_version": 1,
        "gate": gate,
        "kind": "worker",
        "status": "complete",
        "failure": None,
        "tp": tp,
        "rank": rank,
        "local_rank": rank,
        "world_size": tp,
        "local_world_size": tp,
        "allocation": allocation,
        "distributed": {
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(tp),
            "LOCAL_WORLD_SIZE": str(tp),
        },
        "provenance": provenance,
        "runtime": runtime_rec,
        "device": device,
    }
    save(rank_dir / "identity.json", identity)
    save(rank_dir / "device.json", device)
    collective_cases = []
    for dtype, stage in inv.collective_case_specs(tp):
        expected = [float(value) for value in inv.collective_expected(tp, stage)]
        collective_cases.append(
            {
                "dtype": dtype,
                "stage": stage,
                "shape": [inv.COLLECTIVE_LANES],
                "logical_lanes": inv.COLLECTIVE_LOGICAL_LANES,
                "padded_lanes": inv.COLLECTIVE_PADDED_LANES,
                "input": inv.collective_values(tp, rank, stage),
                "expected": expected,
                "observed": expected,
                "exact": True,
            }
        )
    save(
        rank_dir / "collectives.json",
        {"schema_version": 1, "tp": tp, "rank": rank, "cases": collective_cases},
    )
    attention_cases = []
    for page, splits, window in inv.PAGED_ATTENTION_CASES:
        expected = inv.attention_expected_values(page, splits, window)
        attention_cases.append(
            {
                "page": page,
                "splits": splits,
                "window": window,
                "expected": expected,
                "observed": expected,
                "null_page_zero": True,
                "passed": True,
            }
        )
    save(
        rank_dir / "attention.json",
        {"schema_version": 1, "tp": tp, "rank": rank, "cases": attention_cases},
    )
    events = [
        {"event": "start", "gate": gate, "kind": "worker", "rank": rank},
        {"event": "complete", "status": "complete"},
    ]
    (rank_dir / "events.jsonl").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )
    inv._write_manifest(rank_dir, gate)


def tp_completion_rows():
    props = inv.COHORT_SPECS
    records = []
    for index, (cohort, concurrency, repeat_base) in enumerate(props):
        phase = f"measured-{index}"
        for slot in range(concurrency):
            case = f"{cohort}-{slot}"
            prompt_name = f"{repeat_base}-{slot}" if repeat_base else case
            prompt = inv.synthetic_prompt(prompt_name, length=64)
            cap = inv.CAP_LENGTH
            output = [7] * cap
            records.append(
                {
                    "case": case,
                    "cohort": cohort,
                    "phase": phase,
                    "concurrency": concurrency,
                    "slot": slot,
                    "repeat_of": f"{repeat_base}-{slot}" if repeat_base else None,
                    "prompt_token_ids": prompt,
                    "input_tokens": len(prompt),
                    "cap": cap,
                    "output_token_ids": output,
                    "completion_tokens": cap,
                    "finish_reason": "length",
                    "done": True,
                    "status": "pass",
                    "error": None,
                    "first_event_tokens": 1,
                    "token_events": 4,
                    "start": 1.0,
                    "first": 2.0,
                    "last": 3.0,
                    "end": 4.0,
                    "ttft_s": 1.0,
                    "tpot_s": 0.01,
                }
            )
    return records


def build_schedule_and_workers(evidence, tp, start_id="start-id"):
    markers = {"version": 3, "start_id": start_id, "smoke": False}
    save(evidence / "draft-observe.json", markers)
    save(
        evidence / "draft-phase.json",
        {"start_id": start_id, "phase": "measured-3", "observe_requested_steps": True},
    )
    schedule = []
    stream = []
    for index, (_cohort, concurrency, _repeat) in enumerate(inv.COHORT_SPECS):
        phase = f"measured-{index}"
        owners = [digest(f"{phase}-owner-{slot}") for slot in range(concurrency)]
        schedule.append(
            {
                "start_sha256": digest(start_id),
                "seq": index,
                "phase": phase,
                "returned": False,
                "preempted": False,
                "configured_steps": 7,
                "skip_drafts": False,
                "slots": [
                    {
                        "owner_sha256": owner,
                        "admitted": True,
                        "prompt_tokens": 64,
                        "max_tokens": inv.CAP_LENGTH,
                        "output_tokens": 0,
                        "computed": 0,
                        "width": 8,
                        "incoming": 7,
                        "placeholders": 0,
                        "pending_steps": 1,
                        "minimum": 0,
                        "unused": False,
                        "intermediate": False,
                        "cap_guaranteed": False,
                    }
                    for owner in owners
                ],
            }
        )
        schedule.append(
            {
                "start_sha256": digest(start_id),
                "seq": index,
                "phase": phase,
                "returned": True,
                "slots": [
                    {
                        "owner_sha256": owner,
                        "retired": False,
                        "sampled": 3,
                        "proposed": 7,
                        "verified": 7,
                        "computed": 3,
                        "output_tokens": 3,
                        "finish": None,
                    }
                    for owner in owners
                ],
            }
        )
        stream.append(
            {
                "start_id": start_id,
                "phase": phase,
                "seq": index,
                "speculator": "MiniDSparkSpeculator",
                "query_width": 8,
                "requested_steps": 7,
                "num_reqs": concurrency,
                "scheduled": [8] * concurrency,
                "is_prefilling": [False] * concurrency,
                "has_prefill": False,
                "draft_tokens": 7 * concurrency,
                "width": 8 * concurrency,
                "padded": 8 * concurrency,
                "decode_graph_eligible": True,
                "execution": "decode-graph",
                "observe_requested_steps": True,
            }
        )
    save_rows(evidence / "draft-schedule.jsonl", schedule)
    for rank in range(tp):
        rank_dir = evidence / f"rank-{rank}"
        calls = []
        workers = []
        for row in stream:
            owners = [digest(f"{row['phase']}-owner-{slot}") for slot in range(row["num_reqs"])]
            calls.append(dict(row, seq=calls.__len__()))
            workers.append(
                {
                    "start_sha256": digest(start_id),
                    "seq": len(workers),
                    "phase": row["phase"],
                    "execution": "decode-graph",
                    "requested_steps": 7,
                    "replays": 1,
                    "graph_reqs": row["num_reqs"],
                    "generations": 0,
                    "storage": [],
                    "slots": [
                        {
                            "owner_sha256": owner,
                            "slot": slot,
                            "width": 8,
                            "incoming": 7,
                            "computed": 0,
                            "prompt_tokens": 64,
                        }
                        for slot, owner in enumerate(owners)
                    ],
                }
            )
        save_rows(rank_dir / "draft-calls.jsonl", calls)
        save_rows(rank_dir / "draft-worker.jsonl", workers)
        save(
            rank_dir / "draft-execution.json",
            {"speculator": "MiniDSparkSpeculator", "modes": ["decode-graph"], "width": 8},
        )


def build_tp_evidence(evidence, tp=2, mask=None, reference=False, inventory=None):
    gate = f"tp{tp}"
    evidence.mkdir(parents=True)
    allocation_env = tp_allocation_env(tp, mask)
    prov_env = proposal_provenance()
    provenance = inv.validate_provenance(prov_env)
    runtime_rec = runtime_record()
    allocation = inv.validate_allocation(allocation_env, "electra018", gate=gate)
    devices = tp_devices(tp)
    identity = {
        "schema_version": 1,
        "gate": gate,
        "kind": "engine",
        "status": "complete",
        "failure": None,
        "tp": tp,
        "allocation": allocation,
        "provenance": provenance,
        "runtime": runtime_rec,
        "checkpoint": checkpoint_record(),
        "devices": devices,
    }
    save(evidence / "identity.json", identity)
    events = [
        {"event": "start", "gate": gate},
        {"event": "progress", "gate": gate, "stage": "allocation"},
        {"event": "complete", "status": "complete"},
    ]
    (evidence / "events.jsonl").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )
    worker_dir = evidence / "worker"
    worker_dir.mkdir()
    for rank in range(tp):
        rank_env = allocation_env
        build_worker_rank(worker_dir, gate, tp, rank, rank_env, devices, provenance, runtime_rec)
    command = inv.expected_server_command(tp, 23456)
    save(evidence / "server-command.json", command)
    server_env = dict(inv.PINNED_SERVER_ENV_VALUES)
    server_env["VLLM_CDNA2_EVIDENCE_DIR"] = str(evidence.resolve())
    save(evidence / "server-config.json", inv.server_config_record(command, tp, server_env))
    save(evidence / "startup.json", {"seconds": 12.5})
    for rank in range(tp):
        save(
            evidence / f"worker-{rank}.json",
            {
                "rank": rank,
                "method": "dspark",
                "model": "vllm_cdna2.models.inkling2_mini.mini",
                "experts": "vllm_cdna2.models.inkling2.backend.moe",
                "loop_passes": 3,
                "visits": inv.expected_mini_visits(),
                "formats": list(inv.expected_mini_formats()),
                "activation": "nvfp4/mxfp8",
                "kv": "bfloat16",
                "vllm": runtime_rec["check_version"],
                "site_sha256": runtime_rec["site_hash"],
                "mini_fusion": None,
                "fusion_enabled": False,
                "device_name": devices[rank]["name"],
                "rocr": allocation_env["ROCR_VISIBLE_DEVICES"],
            },
        )
        rank_dir = evidence / f"rank-{rank}"
        rank_dir.mkdir(exist_ok=True)
        # Existing rank directories from the draft receipt remain for worker streams.
        save(rank_dir / "draft.json", dspark.expected_dispatch())
        save(rank_dir / "joint.json", inv.expected_joint_receipt(tp, rank))
    build_schedule_and_workers(evidence, tp)
    save(evidence / "draft-evidence.json", inv.analyze_draft_evidence(evidence, tp))
    records = tp_completion_rows()
    save_rows(evidence / "requests.jsonl", records)
    save(evidence / "completion-gate.json", inv.completion_summary(records))
    logs = evidence / "logs"
    logs.mkdir()
    (logs / "server.log").write_text(
        "| 8 | 8 | 0 | FULL | 2 |\n| 32 | 32 | 0 | FULL | 2 |\n", encoding="utf-8"
    )
    worker_summary = inv.validate_worker_phase(evidence / "worker", gate)
    samples = []
    for value in (1000, 2000):
        samples.append(
            {
                "time": float(value),
                "hbm_devices": [
                    {"bus": worker_summary["bdfs"][rank], "used_bytes": value + rank} for rank in range(tp)
                ],
            }
        )
    save_rows(evidence / "hbm.jsonl", samples)
    save(evidence / "memory.json", inv.build_memory_record(evidence, worker_summary))
    save(evidence / "graphs.json", inv.build_graph_summary(evidence, tp))
    if reference:
        reference_doc = {
            "schema_version": 1,
            "cases": {
                row["case"]: {
                    "prompt_token_ids": row["prompt_token_ids"],
                    "cap": row["cap"],
                    "output_token_ids": row["output_token_ids"],
                    "finish_reason": row["finish_reason"],
                }
                for row in records
            },
        }
        ref_path = evidence.parent / "tp1-reference.json"
        save(ref_path, reference_doc)
        save(evidence / "parity.json", inv.build_parity_record(evidence, records, ref_path))
    else:
        save(evidence / "parity.json", inv.build_parity_record(evidence, records))
    if inventory is not None:
        save(evidence / "placement.json", inv.validate_tp_placement(worker_summary, inventory, tp))
    inv._write_manifest(evidence, gate)
    return evidence


def make_tp_attempt(tmp_path, *, tp=2, name="tp-attempt", wrapper=False, reference=False, mask=None):
    root = tmp_path / name
    root.mkdir()
    inventory = make_attempt(tmp_path, name=f"{name}-inventory")
    if wrapper:
        (root / "scratch").mkdir()
        (root / "run.log").write_text("tp run\n", encoding="utf-8")
        (root / "scratch" / "site.txt").write_text("scratch\n", encoding="utf-8")
    evidence = build_tp_evidence(
        root / "evidence", tp=tp, mask=mask, reference=reference, inventory=inventory
    )
    return root if wrapper else evidence


def inventory_for(attempt):
    attempt = Path(attempt)
    base = attempt.parent if attempt.name == "evidence" else attempt
    return base.parent / f"{base.name}-inventory"


def test_cli_review_output_override(tmp_path):
    attempt = make_attempt(tmp_path)
    out = tmp_path / "review-copy.json"
    env = _subprocess_env()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.mini_mi250",
            "review",
            "--attempt",
            str(attempt),
            "--output",
            str(out),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "pass"
    assert not (attempt / "review.json").exists()


@pytest.mark.parametrize(
    "tp,mask",
    [(2, "0,1"), (2, "4,5"), (4, "6,7,0,1")],
)
def test_tp_allocation_accepts_subset_or_full_mi250(tp, mask):
    env = tp_allocation_env(tp, mask)
    result = inv.validate_allocation(env, "electra018", gate=f"tp{tp}")
    assert result["gate"] == f"tp{tp}"
    assert result["tp"] == tp
    assert result["gpu_mask"] == mask
    assert result["gpu_ids"] == [int(part) for part in mask.split(",")]
    assert result["placement"] == [
        {"rank": rank, "gpu_id": int(part)} for rank, part in enumerate(mask.split(","))
    ]


@pytest.mark.parametrize(
    "tp,mask",
    [(2, "0,1"), (2, "4,5"), (4, "6,7,0,1")],
)
def test_tp_allocation_derives_missing_rocr_mask(tp, mask):
    env = tp_allocation_env(tp, mask)
    env.pop("ROCR_VISIBLE_DEVICES")
    result = inv.validate_allocation(env, "electra018", gate=f"tp{tp}")
    assert result["env"]["ROCR_VISIBLE_DEVICES"] == mask
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        assert key not in result["env"]


@pytest.mark.parametrize(
    "tp,change",
    [
        (4, {"SLURM_GPUS_ON_NODE": "2"}),
        (4, {"ROCR_VISIBLE_DEVICES": "0,1,3,2"}),
        (4, {"SLURM_JOB_PARTITION": "MI210"}),
        (2, {"SLURM_GPUS_ON_NODE": "4"}),
        (2, {"SLURM_GPUS_ON_NODE": "2", "SLURM_JOB_GPUS": "0"}),
        (2, {"SLURM_GPUS_ON_NODE": "2", "SLURM_JOB_GPUS": "0,1,2"}),
        (2, {"SLURM_GPUS_ON_NODE": "2", "SLURM_JOB_GPUS": "0,0"}),
        (2, {"SLURM_GPUS_ON_NODE": "2", "SLURM_JOB_GPUS": "0,8"}),
        (2, {"ROCR_VISIBLE_DEVICES": "0,1,2"}),
        (2, {"HIP_VISIBLE_DEVICES": "0", "SLURM_JOB_GPUS": "4,5"}),
        (2, {"SLURM_JOB_PARTITION": "MI210"}),
        (2, {"SLURM_JOB_NUM_NODES": "2"}),
    ],
)
def test_tp_allocation_rejects_wrong_mask_or_context(tp, change):
    env = tp_allocation_env(tp)
    env.update(change)
    with pytest.raises(ValueError):
        inv.validate_allocation(env, "electra018", gate=f"tp{tp}")
    with pytest.raises(ValueError):
        inv.validate_allocation(env, "electra019", gate=f"tp{tp}")


def test_tp2_rejects_masks_not_matching_job():
    env = tp_allocation_env(2, "0,1")
    env["CUDA_VISIBLE_DEVICES"] = "0,1,2"
    with pytest.raises(ValueError):
        inv.validate_allocation(env, "electra018", gate="tp2")
    env = tp_allocation_env(2, "4,5")
    env["ROCR_VISIBLE_DEVICES"] = "0,1"
    with pytest.raises(ValueError):
        inv.validate_allocation(env, "electra018", gate="tp2")


def _wait_until(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_stop_process_group_kills_descendants_after_leader_exit(tmp_path):
    pid_file = tmp_path / "child.pid"
    script = (
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "open(sys.argv[1], 'w').write(str(child.pid))\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(pid_file)],
        start_new_session=True,
    )
    _wait_until(lambda: pid_file.exists() and pid_file.read_text().strip())
    child_pid = int(pid_file.read_text())
    process.wait(timeout=10)
    assert process.poll() == 0
    inv.stop_process_group(process, term_timeout=2, kill_timeout=2)
    with pytest.raises(ProcessLookupError):
        os.killpg(process.pid, 0)
    _wait_until(lambda: not Path(f"/proc/{child_pid}").exists())


def test_stop_process_group_escalates_to_kill(tmp_path):
    ready = tmp_path / "ready"
    script = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "open(sys.argv[1], 'w').write('ready')\n"
        "time.sleep(60)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(ready)],
        start_new_session=True,
    )
    _wait_until(ready.exists)
    inv.stop_process_group(process, term_timeout=0.2, kill_timeout=2)
    assert process.returncode == -signal.SIGKILL


@pytest.mark.parametrize("tp", [2, 4])
def test_worker_environment_validation(tp):
    record = inv.validate_worker_environment(worker_env(tp, rank=tp - 1), "electra018", tp=tp)
    assert record["rank"] == tp - 1 and record["world_size"] == tp
    for change in (
        {"RANK": str(tp)},
        {"LOCAL_RANK": "0" if tp - 1 else "1"},
        {"WORLD_SIZE": str(tp * 2)},
        {"LOCAL_WORLD_SIZE": str(tp * 2)},
        {"MASTER_ADDR": "192.0.2.1"},
        {"MASTER_PORT": "0"},
        {"MASTER_PORT": "70000"},
    ):
        with pytest.raises(ValueError):
            inv.validate_worker_environment({**worker_env(tp, rank=tp - 1), **change}, "electra018", tp=tp)


def test_collective_vectors_are_exact_and_exercise_all_states():
    for tp in (2, 4):
        assert inv.collective_values(tp, 0, "restored") == inv.collective_values(tp, 0, "initial")
        assert inv.collective_values(tp, 0, "changed") != inv.collective_values(tp, 0, "initial")
        assert len({tuple(inv.collective_values(tp, rank, "initial")) for rank in range(tp)}) == tp
        for rank in range(tp):
            initial = inv.collective_values(tp, rank, "initial")
            assert len(initial) == inv.COLLECTIVE_LANES
            for dtype in inv.COLLECTIVE_DTYPES:
                assert inv.canonical_collective_dtype(dtype) == dtype
                values = inv.collective_values(tp, rank, "changed")
                assert max(values) <= 255
        for stage in inv.COLLECTIVE_STAGES:
            expected = inv.collective_expected(tp, stage)
            assert len(expected) == inv.COLLECTIVE_LANES
            assert max(expected) <= 255
            assert expected == [round(value) for value in expected]
        assert inv.collective_expected(tp, "changed") != inv.collective_expected(tp, "initial")
        assert inv.collective_expected(tp, "restored") == inv.collective_expected(tp, "initial")
        assert len(inv.collective_case_specs(tp)) == 6


def test_bf16_and_attention_expected_math():
    assert inv.bf16_value(3.0) == 3.0
    assert inv.bf16_value(1.0) == 1.0
    raw = 2048 / 1032
    assert inv.bf16_value(raw) != raw
    for page, splits, window in inv.PAGED_ATTENTION_CASES:
        expected = inv.attention_expected_values(page, splits, window)
        assert expected == [inv.bf16_value(2048 / 1032 if window else 3072 / 1033), 3.0]
    with pytest.raises(ValueError):
        inv.attention_expected_values(8, 1, 0)


def test_device_bdf_resolution_uses_unique_id_then_placement():
    cards = [{"bdf": bdf(index), "unique_id": f"GPU-{index}"} for index in range(8)]
    nodes = [{"bdf": bdf(index)} for index in range(8)]
    assert inv.resolve_device_bdf(nodes, cards, 1, 4, [4, 5, 6, 7], "GPU-6") == bdf(6)
    assert inv.resolve_device_bdf(nodes, cards, 1, 4, [4, 5, 6, 7]) == bdf(5)
    with pytest.raises(ValueError):
        inv.resolve_device_bdf([], [], 0, 4, [0, 1, 2, 3])


def test_synthetic_prompts_are_deterministic_and_distinct():
    first = inv.synthetic_prompt("c1-first-0")
    assert first == inv.synthetic_prompt("c1-first-0")
    assert first != inv.synthetic_prompt("c4-first-0")
    assert len(first) == inv.PROMPT_TOKENS
    assert all(0 <= token < 200058 for token in first)


def test_completion_summary_accepts_valid_and_rejects_mutations():
    records = tp_completion_rows()
    summary = inv.completion_summary(records)
    assert summary["status"] == "pass" and summary["recovery"] is True
    assert [item["concurrency"] for item in summary["cohorts"]] == [1, 4, 1, 4]
    mutations = [
        lambda rows: rows[0].__setitem__("cap", inv.CAP_LENGTH + 1),
        lambda rows: rows[0].__setitem__("finish_reason", "stop"),
        lambda rows: rows[0].__setitem__("output_token_ids", rows[0]["output_token_ids"][:-1]),
        lambda rows: rows[0].__setitem__("status", "failed"),
        lambda rows: rows[2].__setitem__(
            "output_token_ids", [rows[2]["output_token_ids"][0] + 1] + rows[2]["output_token_ids"][1:]
        ),
        lambda rows: rows.pop(),
        lambda rows: rows[1].__setitem__("concurrency", 1),
    ]
    for mutate in mutations:
        bad = copy.deepcopy(records)
        mutate(bad)
        with pytest.raises(ValueError):
            inv.completion_summary(bad)


@pytest.mark.parametrize("tp", [2, 4])
def test_server_command_and_config_reject_drift(tp):
    command = inv.expected_server_command(tp, 23456)
    config = inv.server_command_config(command, tp)
    assert config["port"] == 23456 and config["host"] == "127.0.0.1"
    assert config["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert config["prefill_cudagraph_capture_token_sizes"] == []
    for index, bad in (
        (command.index("--port") + 1, "18080x"),
        (command.index("--host") + 1, "0.0.0.0"),
        (command.index("--kv-cache-dtype") + 1, "int8"),
        (command.index("--tensor-parallel-size") + 1, "1"),
    ):
        broken = list(command)
        broken[index] = bad
        with pytest.raises(ValueError):
            inv.server_command_config(broken, tp)
    with pytest.raises(ValueError):
        inv.server_command_config(command[:-1], tp)


def test_rank_memory_mapping_rejects_missing_or_mismatched_rank():
    samples = [
        {
            "hbm_devices": [
                {"bus": bdf(0), "used_bytes": 10},
                {"bus": bdf(1), "used_bytes": 20},
            ]
        }
    ]
    mapped = inv.telemetry.map_ranks(samples, {"0": bdf(0), "1": bdf(1)})
    assert mapped["available"] is True and mapped["missing"] == []
    assert mapped["ranks"]["0"]["sampled_peak_bytes"] == 10
    missing = inv.telemetry.map_ranks(samples, {"0": bdf(0), "1": bdf(3)})
    assert missing["missing"] == [1]


@pytest.mark.parametrize("tp", [2])
def test_review_accepts_valid_tp_attempt(tmp_path, tp):
    attempt = make_tp_attempt(tmp_path, tp=tp)
    result = inv.review_attempt(attempt, f"tp{tp}", inventory=inventory_for(attempt))
    assert result["status"] == "pass", result["failures"]
    assert result["action"] == f"tp{tp}-qualified"
    assert result["failures"] == []
    assert result["summary"]["tp"] == tp
    assert result["summary"]["completion"]["recovery"] is True
    assert result["summary"]["draft"]["scheduler"]["rejected"] > 0
    assert result["summary"]["draft"]["scheduler"]["rollback_positions"] > 0
    assert result["summary"]["parity"]["status"] == "not-compared"
    assert any("parity" in line for line in result["non_results"])
    assert any("TP1 greedy parity not compared" in warning for warning in result["warnings"])
    assert result["summary"]["memory"]["available"] is True
    assert result["summary"]["worker_phase"]["bdfs"] == [bdf(rank) for rank in range(tp)]
    assert inv.review_attempt(attempt, f"tp{tp}", inventory=inventory_for(attempt)) == result


def test_tp4_review_maps_all_ranks_and_requires_reference(tmp_path):
    missing = make_tp_attempt(tmp_path, tp=4, name="missing")
    result = inv.review_attempt(missing, "tp4", inventory=inventory_for(missing))
    assert result["status"] == "fail"
    assert any("matched TP1 reference" in reason for reason in result["failures"])
    attempt = make_tp_attempt(tmp_path, tp=4, mask="6,7,0,1", reference=True)
    inventory = inventory_for(attempt)
    result = inv.review_attempt(attempt, "tp4", inventory=inventory)
    assert result["status"] == "pass", result["failures"]
    summary = result["summary"]
    assert summary["placement"]["rank_packages"] == ["package3", "package3", "package0", "package0"]
    assert not summary["placement"]["intra_package"]
    assert summary["parity"]["status"] == "matched"
    assert summary["graphs"]["observed"]
    assert summary["completion"]["recovery"]
    assert summary["draft"]["scheduler"]["rollback_positions"] > 0
    assert summary["memory"]["available"]
    assert inv.review_attempt(attempt, "tp4", inventory=inventory) == result


@pytest.mark.parametrize(
    "path,change",
    [
        ("rank-3/joint.json", lambda d: d.update(layout=inv.TP2_LAYOUT)),
        ("rank-3/joint.json", lambda d: d["bound"].update(draft=2)),
        ("placement.json", lambda d: d["rank_packages"].reverse()),
        ("memory.json", lambda d: d.update(available=False, ranks={}, reason="missing")),
        ("graphs.json", lambda d: d.update(observed=False)),
    ],
)
def test_tp4_rejects_altered_evidence(tmp_path, path, change):
    attempt = make_tp_attempt(tmp_path, tp=4, reference=True)
    mutate_json(attempt / path, change)
    rewrite_manifest(attempt, "tp4")
    result = inv.review_attempt(attempt, "tp4", inventory=inventory_for(attempt))
    assert result["status"] == "fail"
    assert not any("manifest" in reason.lower() for reason in result["failures"])


def test_tp4_review_rejects_mixed_worker_streams(tmp_path):
    attempt = make_tp_attempt(tmp_path, tp=4, reference=True)
    (attempt / "verifier-routes.jsonl").write_text("{}\n", encoding="utf-8")
    rewrite_manifest(attempt, "tp4")
    result = inv.review_attempt(attempt, "tp4", inventory=inventory_for(attempt))
    assert result["status"] == "fail"
    assert any("Mixed TP1" in reason for reason in result["failures"])


def test_tp4_requires_independent_layout_and_matching_masks(monkeypatch):
    from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint

    assert inv.expected_tp_layout(4) == inv.TP4_LAYOUT
    monkeypatch.setattr(joint, "layout", lambda *args: inv.TP2_LAYOUT)
    with pytest.raises(ValueError, match="pinned gate geometry"):
        inv.expected_tp_layout(4)
    for mask in ("0,1", "0,1,2,2", "0,1,2,8"):
        with pytest.raises(ValueError):
            inv.validate_allocation(tp_allocation_env(4, mask), "electra018", gate="tp4")
    with pytest.raises(ValueError):
        inv.expected_server_command(8, 23456)


def test_tp2_placement_reports_intra_and_cross_package(tmp_path):
    intra = make_tp_attempt(tmp_path, name="intra", mask="0,1")
    result = inv.review_attempt(intra, "tp2", inventory=inventory_for(intra))
    assert result["status"] == "pass", result["failures"]
    placement = result["summary"]["placement"]
    assert placement["worker_bdfs"] == [bdf(0), bdf(1)]
    assert placement["rank_packages"] == ["package0", "package0"]
    assert placement["inventory_package_map"] == {
        "package0": [bdf(0), bdf(1)],
        "package1": [bdf(2), bdf(3)],
        "package2": [bdf(4), bdf(5)],
        "package3": [bdf(6), bdf(7)],
    }
    assert placement["intra_package"] is True
    assert placement["status"] == "intra-package"

    cross = make_tp_attempt(tmp_path, name="cross", mask="0,4")
    result = inv.review_attempt(cross, "tp2", inventory=inventory_for(cross))
    assert result["status"] == "pass", result["failures"]
    placement = result["summary"]["placement"]
    assert placement["worker_bdfs"] == [bdf(0), bdf(4)]
    assert placement["rank_packages"] == ["package0", "package2"]
    assert placement["intra_package"] is False
    assert placement["status"] == "cross-package"
    assert any("different inventory packages" in warning for warning in result["warnings"])


def test_tp2_placement_requires_inventory_map(tmp_path):
    attempt = make_tp_attempt(tmp_path, name="no-inventory")
    result = inv.review_attempt(attempt, "tp2")
    assert result["status"] == "fail"
    assert any("Missing inventory package map" in failure for failure in result["failures"])


def test_tp2_placement_rejects_inventory_mismatch_and_tamper(tmp_path):
    attempt = make_tp_attempt(tmp_path, name="placement-tamper")
    inventory = inventory_for(attempt)
    worker_summary = inv.validate_worker_phase(attempt / "worker", "tp2")
    package_map = inv.load_inventory_package_map(inventory)
    package_map["die_bdfs"] = [bdf(1), bdf(0), *package_map["die_bdfs"][2:]]
    with pytest.raises(ValueError, match="worker BDF differs"):
        inv.compare_tp_package_map(worker_summary, package_map, 2)

    placement_path = attempt / "placement.json"
    placement = json.loads(placement_path.read_text(encoding="utf-8"))
    placement["intra_package"] = False
    save(placement_path, placement)
    rewrite_manifest(attempt, "tp2")
    result = inv.review_attempt(attempt, "tp2", inventory=inventory)
    assert result["status"] == "fail"
    assert any("placement evidence mismatch" in failure for failure in result["failures"])


def test_review_tp_wrapper_attempt_root_and_accounting(tmp_path):
    root = make_tp_attempt(tmp_path, wrapper=True)
    result = inv.review_attempt(root, "tp2", inventory=inventory_for(root))
    assert result["status"] == "pass", result["failures"]
    assert inv.resolve_evidence(root) == (root / "evidence", root)
    accounting = [{"JobID": "12345.batch", "Partition": "MI250", "State": "COMPLETED", "ExitCode": "0:0"}]
    (root / "sacct.json").write_text(json.dumps(accounting), encoding="utf-8")
    result = inv.review_attempt(root, "tp2", inventory=inventory_for(root))
    assert result["status"] == "pass"
    assert result["summary"]["slurm_accounting"]["location"] == "attempt_root"
    assert "Slurm accounting evidence is not covered by manifest" in result["warnings"]
    env = _subprocess_env()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.mini_mi250",
            "review",
            "--gate",
            "tp2",
            "--inventory",
            str(inventory_for(root)),
            "--attempt",
            str(root),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads((root / "review.json").read_text(encoding="utf-8"))["status"] == "pass"
    assert not (root / "evidence" / "review.json").exists()


def test_review_tp_reference_comparison(tmp_path):
    attempt = make_tp_attempt(tmp_path, reference=True)
    result = inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))
    assert result["status"] == "pass", result["failures"]
    assert result["summary"]["parity"]["status"] == "matched"
    assert not any("TP1 greedy parity not compared" in warning for warning in result["warnings"])


def test_review_tp_parity_negative_mutations(tmp_path):
    attempt = make_tp_attempt(tmp_path, reference=True)
    mutate_json(
        attempt / "reference.json",
        lambda doc: doc["cases"]["c1-first-0"].__setitem__("output_token_ids", [99] * inv.CAP_LENGTH),
    )
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"

    second = make_tp_attempt(tmp_path, name="missing-ref", reference=True)
    (second / "reference.json").unlink()
    rewrite_manifest(second, "tp2")
    assert inv.review_attempt(second, "tp2", inventory=inventory_for(second))["status"] == "fail"

    third = make_tp_attempt(tmp_path, name="no-compare", reference=True)
    mutate_json(third / "parity.json", lambda doc: doc.__setitem__("status", "not-compared"))
    rewrite_manifest(third, "tp2")
    assert inv.review_attempt(third, "tp2", inventory=inventory_for(third))["status"] == "fail"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("target", "int8"),
        lambda d: d.__setitem__("sampler", "probabilistic"),
        lambda d: d.__setitem__("rejection", "synthetic"),
        lambda d: d.__setitem__("logits_shape", [4, 7, 200058]),
        lambda d: d["bound"].__setitem__("conv", 47),
        lambda d: d["layout"]["full"].__setitem__(1, [2, 32, 256]),
        lambda d: d.__setitem__("rank", 1),
        lambda d: d.__setitem__("tp", 8),
        lambda d: d.__setitem__("status", "unverified"),
    ],
)
def test_review_tp_joint_receipt_mutations_rejected(tmp_path, mutator):
    attempt = make_tp_attempt(tmp_path)
    mutate_json(attempt / "rank-0" / "joint.json", mutator)
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"


@pytest.mark.parametrize(
    "rank,mutator",
    [
        (0, lambda d: d.__setitem__("method", "none")),
        (0, lambda d: d.__setitem__("formats", ["nvfp4"] * 24)),
        (0, lambda d: d.__setitem__("kv", "int8")),
        (0, lambda d: d.__setitem__("site_sha256", "0" * 64)),
        (0, lambda d: d.__setitem__("fusion_enabled", True)),
        (0, lambda d: d.__setitem__("dspark_fusion", None)),
        (0, lambda d: d.__setitem__("device_name", "AMD Instinct MI210")),
        (1, lambda d: d.__setitem__("rank", 0)),
    ],
)
def test_review_tp_engine_worker_mutations_rejected(tmp_path, rank, mutator):
    attempt = make_tp_attempt(tmp_path)
    mutate_json(attempt / f"worker-{rank}.json", mutator)
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"


@pytest.mark.parametrize(
    "path,mutator",
    [
        ("rank-0/draft.json", lambda d: d.__setitem__("model", "WrongModel")),
        ("worker/rank-0/identity.json", lambda d: d.__setitem__("rank", 1)),
        ("worker/rank-0/identity.json", lambda d: d.__setitem__("kind", "engine")),
        ("worker/rank-0/identity.json", lambda d: d.__setitem__("status", "failed")),
        ("worker/rank-0/identity.json", lambda d: d.__setitem__("tp", 8)),
        ("worker/rank-0/device.json", lambda d: d.__setitem__("bdf", "bad")),
        ("worker/rank-0/device.json", lambda d: d.__setitem__("placement", 7)),
        ("worker/rank-0/device.json", lambda d: d.__setitem__("arch", "gfx942")),
        ("rank-0/draft-execution.json", lambda d: d.__setitem__("width", 16)),
        ("server-config.json", lambda d: d["env"].__setitem__("HF_HUB_OFFLINE", "0")),
        ("server-config.json", lambda d: d["env"].__setitem__("VLLM_CDNA2_DSPARK_FUSION", "A")),
        ("server-config.json", lambda d: d.__setitem__("cudagraph_mode", "FULL")),
        ("startup.json", lambda d: d.__setitem__("seconds", -1)),
    ],
)
def test_review_tp_file_mutations_rejected(tmp_path, path, mutator):
    attempt = make_tp_attempt(tmp_path)
    mutate_json(attempt / path, mutator)
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["cases"][0].__setitem__("observed", [0.0] * inv.COLLECTIVE_LANES),
        lambda c: c["cases"][0].__setitem__("exact", False),
        lambda c: c["cases"][0].__setitem__("input", [0] * inv.COLLECTIVE_LANES),
        lambda c: c["cases"].pop(),
        lambda c: c.__setitem__("rank", 1),
        lambda c: c["cases"][2].__setitem__("expected", [0.0] * inv.COLLECTIVE_LANES),
    ],
)
def test_review_tp_collective_mutations_rejected(tmp_path, mutate):
    attempt = make_tp_attempt(tmp_path)
    mutate_json(attempt / "worker" / "rank-0" / "collectives.json", mutate)
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["cases"][0]["observed"].__setitem__(1, 1.0),
        lambda c: c["cases"][0].__setitem__("null_page_zero", False),
        lambda c: c["cases"][0].__setitem__("passed", False),
        lambda c: c["cases"][0].__setitem__("window", 7),
        lambda c: c["cases"].pop(),
    ],
)
def test_review_tp_attention_mutations_rejected(tmp_path, mutate):
    attempt = make_tp_attempt(tmp_path)
    mutate_json(attempt / "worker" / "rank-0" / "attention.json", mutate)
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"


def test_review_tp_missing_or_failed_rank_evidence(tmp_path):
    missing_worker = make_tp_attempt(tmp_path, name="missing-worker")
    for path in sorted((missing_worker / "worker" / "rank-1").glob("*")):
        path.unlink()
    (missing_worker / "worker" / "rank-1").rmdir()
    rewrite_manifest(missing_worker, "tp2")
    assert (
        inv.review_attempt(missing_worker, "tp2", inventory=inventory_for(missing_worker))["status"] == "fail"
    )

    missing_engine = make_tp_attempt(tmp_path, name="missing-engine")
    for name in (
        "draft.json",
        "joint.json",
        "draft-calls.jsonl",
        "draft-worker.jsonl",
        "draft-execution.json",
    ):
        (missing_engine / "rank-1" / name).unlink()
    (missing_engine / "rank-1").rmdir()
    rewrite_manifest(missing_engine, "tp2")
    assert (
        inv.review_attempt(missing_engine, "tp2", inventory=inventory_for(missing_engine))["status"] == "fail"
    )

    failed = tmp_path / "failed-tp"
    failed.mkdir()
    save(
        failed / "identity.json",
        {
            "schema_version": 1,
            "gate": "tp2",
            "kind": "engine",
            "status": "failed",
            "failure": "ValueError: Worker mismatch",
            "tp": 2,
        },
    )
    (failed / "events.jsonl").write_text(
        json.dumps({"event": "start", "gate": "tp2"})
        + "\n"
        + json.dumps({"event": "failed", "status": "failed", "failure": "ValueError: Worker mismatch"})
        + "\n",
        encoding="utf-8",
    )
    rewrite_manifest(failed, "tp2")
    result = inv.review_attempt(failed, "tp2")
    assert result["status"] == "fail" and result["action"] == "tp2-rejected"


def test_review_tp_manifest_tamper_and_unlisted_files(tmp_path):
    attempt = make_tp_attempt(tmp_path)
    mutate_json(attempt / "identity.json", lambda d: d["allocation"].__setitem__("job_id", "999"))
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"
    rewrite_manifest(attempt, "tp2")
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"

    extra = make_tp_attempt(tmp_path, name="extra")
    (extra / "unlisted.txt").write_text("x\n", encoding="utf-8")
    assert any(
        "Unlisted" in item
        for item in inv.review_attempt(extra, "tp2", inventory=inventory_for(extra))["failures"]
    )

    missing = make_tp_attempt(tmp_path, name="missing-manifest-file")
    (missing / "graphs.json").unlink()
    assert inv.review_attempt(missing, "tp2", inventory=inventory_for(missing))["status"] == "fail"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.append({"case": "c1-first-0", "cohort": "c1-first"}),
        lambda p: p[0].__setitem__("cap", 16),
        lambda p: p[0].__setitem__("finish_reason", "stop"),
        lambda p: p[0].__setitem__("output_token_ids", [8] * inv.CAP_LENGTH),
        lambda p: p[2].__setitem__("output_token_ids", [9] * inv.CAP_LENGTH),
        lambda p: p[1].__setitem__("status", "failed"),
    ],
)
def test_review_tp_completion_mutations_rejected(tmp_path, mutate):
    attempt = make_tp_attempt(tmp_path)
    path = attempt / "requests.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    mutate(records)
    save_rows(path, records)
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"


@pytest.mark.parametrize(
    "path,mutate",
    [
        ("rank-0/draft-calls.jsonl", lambda rows: rows[-1].__setitem__("execution", "eager")),
        ("rank-0/draft-calls.jsonl", lambda rows: rows.pop()),
        ("rank-0/draft-worker.jsonl", lambda rows: rows[-1].__setitem__("replays", 0)),
        ("rank-0/draft-worker.jsonl", lambda rows: rows[-1]["slots"][0].__setitem__("incoming", 0)),
        ("draft-schedule.jsonl", lambda rows: rows[1]["slots"][0].__setitem__("sampled", 8)),
        ("draft-schedule.jsonl", lambda rows: rows[1]["slots"][0].__setitem__("proposed", 6)),
        ("draft-schedule.jsonl", lambda rows: rows[0].__setitem__("preempted", True)),
        ("draft-schedule.jsonl", lambda rows: rows[1]["slots"][0].__setitem__("computed", 8)),
        ("draft-observe.json", lambda doc: doc.__setitem__("version", 2)),
        ("draft-phase.json", lambda doc: doc.__setitem__("start_id", "stale")),
    ],
)
def test_review_tp_rollback_and_draft_mutations_rejected(tmp_path, path, mutate):
    attempt = make_tp_attempt(tmp_path)
    target = attempt / path
    if target.suffix == ".jsonl":
        records = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line]
        mutate(records)
        save_rows(target, records)
        rewrite_manifest(attempt, "tp2")
    else:
        mutate_json(target, mutate)
        rewrite_manifest(attempt, "tp2")
    result = inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))
    assert result["status"] == "fail"


def test_review_tp_zero_rejection_and_zero_rollback_rejected(tmp_path):
    attempt = make_tp_attempt(tmp_path)
    schedule = [
        json.loads(line)
        for line in (attempt / "draft-schedule.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    for row in schedule:
        if not row["returned"]:
            continue
        for slot in row["slots"]:
            slot["sampled"] = 8
    save_rows(attempt / "draft-schedule.jsonl", schedule)
    rewrite_manifest(attempt, "tp2")
    result = inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))
    assert result["status"] == "fail"
    assert any("rejection" in failure for failure in result["failures"])

    rollback = make_tp_attempt(tmp_path, name="zero-rollback")
    schedule = [
        json.loads(line)
        for line in (rollback / "draft-schedule.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    for row in schedule:
        if not row["returned"]:
            continue
        for slot in row["slots"]:
            slot["computed"] = 8
    save_rows(rollback / "draft-schedule.jsonl", schedule)
    rewrite_manifest(rollback, "tp2")
    result = inv.review_attempt(rollback, "tp2", inventory=inventory_for(rollback))
    assert result["status"] == "fail"
    assert any("rollback" in failure for failure in result["failures"])


def test_review_tp_draft_summary_must_match_recomputed(tmp_path):
    attempt = make_tp_attempt(tmp_path)
    mutate_json(
        attempt / "draft-evidence.json",
        lambda d: d["scheduler"].__setitem__("rejected", 0),
    )
    rewrite_manifest(attempt, "tp2")
    result = inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))
    assert result["status"] == "fail"
    assert any("Draft evidence summary mismatch" in failure for failure in result["failures"])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda g: g.__setitem__("observed", False),
        lambda g: g["full_counts"].__setitem__("8", 1),
        lambda g: g["needed"].__setitem__("8", 99),
        lambda g: g["full_counts"].__setitem__("32", 0),
    ],
)
def test_review_tp_graph_mutations_rejected(tmp_path, mutate):
    attempt = make_tp_attempt(tmp_path)
    mutate_json(attempt / "graphs.json", mutate)
    rewrite_manifest(attempt, "tp2")
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"


def test_review_tp_graph_log_mutation_rejected(tmp_path):
    attempt = make_tp_attempt(tmp_path)
    (attempt / "logs" / "server.log").write_text("| 8 | 8 | 0 | FULL | 1 |\n", encoding="utf-8")
    rewrite_manifest(attempt, "tp2")
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["ranks"].pop("1"),
        lambda m: m["ranks"]["0"].__setitem__("sampled_peak_bytes", 0),
        lambda m: m["ranks"]["0"].__setitem__("bdf", bdf(7)),
        lambda m: m.__setitem__("available", True) or m.__setitem__("missing", [0]),
        lambda m: m.__setitem__("available", "maybe"),
    ],
)
def test_review_tp_memory_mutations_rejected(tmp_path, mutate):
    attempt = make_tp_attempt(tmp_path)
    mutate_json(attempt / "memory.json", mutate)
    rewrite_manifest(attempt, "tp2")
    assert inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))["status"] == "fail"


def test_review_tp_memory_unavailable_is_explicit(tmp_path):
    attempt = make_tp_attempt(tmp_path)
    save(
        attempt / "memory.json",
        {
            "schema_version": 1,
            "available": False,
            "reason": "No sysfs HBM telemetry available",
            "ranks": {},
            "missing": [0, 1, 2, 3],
        },
    )
    rewrite_manifest(attempt, "tp2")
    result = inv.review_attempt(attempt, "tp2", inventory=inventory_for(attempt))
    assert result["status"] == "pass", result["failures"]
    assert result["summary"]["memory"]["available"] is False
    assert any("per-rank HBM mapping unavailable" in warning for warning in result["warnings"])


def test_tp_help_and_import_light():
    env = _subprocess_env()
    help_result = subprocess.run(
        [sys.executable, "-m", "scripts.mini_mi250", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    for command in ("inventory", "worker", "tp", "review"):
        assert command in help_result.stdout
    import_result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import scripts.mini_mi250; "
            "assert not any(m in sys.modules for m in ('torch', 'vllm', 'transformers'))",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert import_result.returncode == 0, import_result.stderr


@pytest.mark.parametrize("tp,rank", [(2, 0), (2, 1)])
def test_worker_identity_builder_matches_validator_contract(tmp_path, tp, rank):
    environment = inv.validate_worker_environment(worker_env(tp, rank=rank), "electra018", tp=tp)
    identity = inv.worker_identity_record(environment, tp)
    assert identity["rank"] == identity["local_rank"] == rank
    assert identity["world_size"] == identity["local_world_size"] == tp
    allocation = environment["allocation"]
    provenance = inv.validate_provenance(proposal_provenance())
    runtime_rec = runtime_record()
    device_env = {key: allocation["env"][key] for key in inv.ALLOCATION_KEYS if key in allocation["env"]}
    identity.update(
        status="complete",
        failure=None,
        provenance=provenance,
        runtime=runtime_rec,
        device={
            "schema_version": 1,
            "tp": tp,
            "rank": rank,
            "index": rank,
            "rocr_index": rank,
            "placement": allocation["gpu_ids"][rank],
            "name": "AMD Instinct MI250 OAM",
            "arch": "gfx90a",
            "bytes": DEVICE_BYTES,
            "supported": True,
            "bdf": bdf(allocation["gpu_ids"][rank]),
            "unique_id": f"GPU-UID-{rank}",
            "env": device_env,
        },
    )
    summary = inv.validate_worker_identity(
        identity,
        f"tp{tp}",
        rank,
        root_provenance=provenance,
        root_runtime=inv.validate_runtime(runtime_rec),
        root_devices=tp_devices(tp),
    )
    assert summary["rank"] == rank and summary["bdf"] == bdf(allocation["gpu_ids"][rank])


def test_worker_failure_path_emits_rank_identity_fields(tmp_path, monkeypatch):
    environment = inv.validate_worker_environment(worker_env(2, rank=1), "electra018", tp=2)
    monkeypatch.setattr(inv, "validate_worker_environment", lambda *args, **kwargs: environment)

    def fail_provenance(_environment):
        raise ValueError("bad provenance")

    monkeypatch.setattr(inv, "validate_provenance", fail_provenance)
    result = inv.worker(2, tmp_path / "workers")
    assert result == 1
    rank_dir = tmp_path / "workers" / "rank-1"
    identity = json.loads((rank_dir / "identity.json").read_text(encoding="utf-8"))
    assert identity["status"] == "failed"
    assert identity["rank"] == identity["local_rank"] == 1
    assert identity["world_size"] == identity["local_world_size"] == 2
    assert identity["allocation"]["gpu_mask"] == "0,1"
    assert inv.validate_manifest(rank_dir, "tp2") > 0
    assert inv.validate_events(rank_dir, "failed")


def test_wrapper_heredoc_pipeline_stays_on_opener_line():
    lines = (ROOT / "scripts" / "mini-mi250.sh").read_text(encoding="utf-8").splitlines()
    openers = [line for line in lines if "<<'INNER'" in line]
    assert len(openers) == 1
    opener = openers[0]
    assert opener.endswith("<<'INNER' 2>&1 | tee -a \"$log\"")
    assert lines[lines.index(opener) + 1] == "gate=$1"


def test_wrapper_apptainer_temp_uses_attempt_scratch():
    text = (ROOT / "scripts" / "mini-mi250.sh").read_text(encoding="utf-8")
    assert 'export TMPDIR="$scratch" APPTAINER_TMPDIR="$scratch"' in text
    assert "\nexport TMPDIR=/tmp APPTAINER_TMPDIR=/tmp\n" not in text


def test_build_topology_ignores_non_amd_drm_display_card(tmp_path):
    raw = tmp_path / "raw"
    fake_raw_evidence(raw)
    cards_path = raw / "drm" / "cards.json"
    cards = json.loads(cards_path.read_text(encoding="utf-8"))["cards"]
    cards.insert(
        0,
        {
            "card": "card0",
            "device_link": "/sys/devices/pci0000:00/0000:6b:00.0",
            "bdf": "0000:6b:00.0",
            "attrs": {
                "class": "0x030000",
                "device": "0x2000",
                "uevent": "DRIVER=ast\nPCI_CLASS=30000\nPCI_ID=1A03:2000\n",
                "vendor": "0x1a03",
            },
            "attrs_missing": [],
            "xgmi_hive_info": {},
        },
    )
    save(cards_path, {"cards": cards})
    parsed, by_bdf, _ = inv.parse_drm(raw)
    assert len(parsed) == 8 and "0000:6b:00.0" not in by_bdf
    topology = inv.build_topology(raw, valid_devices())
    assert topology["packages"][0]["bdfs"] == [bdf(0), bdf(1)]
    assert sorted(die["bdf"] for die in topology["dies"]) == [bdf(index) for index in range(8)]


def test_accounting_accepts_native_sacct_json_with_nested_objects():
    document = {
        "meta": {"Slurm": {"version": {"major": 23}}},
        "jobs": [
            {
                "job_id": 12345,
                "name": "pr84-mi250-inventory",
                "partition": "MI250",
                "state": {"current": "COMPLETED", "reason": "None"},
                "nodes": "electra018",
                "array": {"job_id": 0, "task": ""},
                "time": {"elapsed": 800, "start": 1, "end": 2},
                "exit_code": {"status": "SUCCESS", "return_code": 0},
                "steps": [{"state": {"current": "COMPLETED"}, "nodes": {"count": 1}}],
            }
        ],
    }
    assert inv._normalize_accounting(document) == [
        {
            "exit_code": 0,
            "job_id": 12345,
            "nodes": "electra018",
            "partition": "MI250",
            "state": "COMPLETED",
        }
    ]


def test_snapshot_kfd_skips_hidden_denied_gpu_nodes(tmp_path, monkeypatch):
    source = tmp_path / "kfd-source"
    source.mkdir()
    nodes = source / "nodes"
    (source / "generation_id").write_text("9\n", encoding="utf-8")
    (source / "system_properties").write_text("platform_id 1\n", encoding="utf-8")
    for node_id in ("0", "8", "9", "10"):
        node = nodes / node_id
        node.mkdir(parents=True)
        (node / "gpu_id").write_text("0\n" if node_id == "0" else f"{100 + int(node_id)}\n", encoding="utf-8")
        (node / "name").write_text("\n", encoding="utf-8")
        (node / "properties").write_text(
            f"location_id {(0x29 + int(node_id) - 8) << 8 if int(node_id) >= 8 else int(node_id)}\n",
            encoding="utf-8",
        )
    raw = tmp_path / "raw"
    original = inv._read_bytes_checked

    def checked(path, limit=inv.MAX_RAW_FILE_BYTES):
        if Path(path).parent.name == "10":
            return None, True
        return original(path, limit)

    monkeypatch.setattr(inv, "_read_bytes_checked", checked)
    meta = inv.snapshot_kfd(raw, source)
    assert meta["nodes"] == 3
    assert (raw / "kfd" / "topology" / "nodes" / "8" / "properties").is_file()
    assert not (raw / "kfd" / "topology" / "nodes" / "10").exists()


def test_snapshot_drm_skips_hidden_denied_cards(tmp_path, monkeypatch):
    source = tmp_path / "drm-source"
    for card, bdf in (("card1", "0000:29:00.0"), ("card2", "0000:2c:00.0"), ("card3", "0000:2f:00.0")):
        device = source / card / "device"
        device.mkdir(parents=True)
        (device / "vendor").write_text("0x1002\n", encoding="utf-8")
        (device / "uevent").write_text("DRIVER=amdgpu\nPCI_ID=1002:740C\n", encoding="utf-8")
        (device / "unique_id").write_text(f"UID-{card}\n", encoding="utf-8")
        # Link target contains the BDF for path resolution.
        linked = tmp_path / "pci" / bdf
        linked.mkdir(parents=True)
        (source / card).mkdir(exist_ok=True)
        # Replace the device directory with a symlink to a BDF-bearing path only
        # after populating it; snapshot resolves the symlink string.
        device.rename(tmp_path / f"{card}-device")
        device.symlink_to(linked, target_is_directory=True)
        for name in ("vendor", "uevent", "unique_id"):
            (linked / name).write_text((tmp_path / f"{card}-device" / name).read_text(), encoding="utf-8")
    # A render entry pointing at the visible cards.
    for index, bdf in ((128, "0000:29:00.0"), (129, "0000:2c:00.0"), (130, "0000:2f:00.0")):
        render = source / f"renderD{index}"
        render.mkdir()
        (render / "device").symlink_to(tmp_path / "pci" / bdf, target_is_directory=True)
    raw = tmp_path / "raw"
    original = inv._read_bytes_checked

    def checked(path, limit=inv.MAX_RAW_FILE_BYTES):
        if Path(path).parent.parent.name == "card3":
            return None, True
        return original(path, limit)

    monkeypatch.setattr(inv, "_read_bytes_checked", checked)
    meta = inv.snapshot_drm(raw, source)
    assert meta["cards"] == 2
    cards, by_bdf, renders = inv.parse_drm(raw)
    assert len(cards) == 2 and "0000:2f:00.0" not in by_bdf
    assert "renderD128" in renders
