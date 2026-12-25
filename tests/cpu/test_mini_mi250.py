"""Offline MI250 inventory helpers, raw derivation and fail-closed review."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import mini_mi250 as inv
from vllm_cdna2 import runtime
from vllm_cdna2.io import save

ROOT = Path(__file__).resolve().parents[2]
DEVICE_BYTES = 68_702_699_520
PAIRS = ((0, 4), (1, 5), (2, 6), (3, 7))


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
    return f"0000:{0x11 + index:02x}:00.0"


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


def rewrite_manifest(attempt):
    inv._write_manifest(attempt, "inventory")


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
        "package0": [0, 4],
        "package1": [1, 5],
        "package2": [2, 6],
        "package3": [3, 7],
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
        lambda topo: [die.__setitem__("oam_id", str(index // 2)) for index, die in enumerate(topo["dies"])],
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
    accounting = [{"JobID": "12345", "Partition": "MI250", "State": "COMPLETED", "User": "private"}]
    (attempt / "slurm-accounting.json").write_text(json.dumps(accounting), encoding="utf-8")
    result = inv.review_attempt(attempt)
    assert result["status"] == "pass"
    assert result["summary"]["slurm_accounting"]["file"] == "slurm-accounting.json"
    assert result["summary"]["slurm_accounting"]["location"] == "evidence"
    assert result["summary"]["slurm_accounting"]["records"] == [
        {"jobid": "12345", "partition": "MI250", "state": "COMPLETED"}
    ]
    assert "Slurm accounting evidence is not covered by manifest" in result["warnings"]
    rewrite_manifest(attempt)
    covered = inv.review_attempt(attempt)
    assert covered["status"] == "pass"
    assert covered["summary"]["slurm_accounting"]["location"] == "evidence"
    assert not any("not covered by manifest" in warning for warning in covered["warnings"])

    (attempt / "slurm-accounting.json").write_text(
        json.dumps([{"JobID": "12345", "Partition": "MI210"}]), encoding="utf-8"
    )
    rewrite_manifest(attempt)
    assert inv.review_attempt(attempt)["status"] == "fail"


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

    accounting = [{"JobID": "12345.batch", "Partition": "MI250", "State": "COMPLETED", "User": "private"}]
    (root / "sacct.json").write_text(json.dumps(accounting), encoding="utf-8")
    result = inv.review_attempt(root)
    assert result["status"] == "pass"
    assert result["summary"]["slurm_accounting"]["file"] == "sacct.json"
    assert result["summary"]["slurm_accounting"]["location"] == "attempt_root"
    assert result["summary"]["slurm_accounting"]["records"] == [
        {"jobid": "12345.batch", "partition": "MI250", "state": "COMPLETED"}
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
            f"location_id {(0x11 + index) << 8}\n",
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
