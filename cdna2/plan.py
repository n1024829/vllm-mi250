import datetime as dt
import re
import shutil
import socket
from pathlib import Path

from .io import digest, read, sha
from .layouts import ERGO, ergo
from .models import DATA, MINI, ROOT, model_shape, models
from .runtime import plugin_site, runtime, verified_site


def utc(value):
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.utcoffset() != dt.timedelta(0):
            raise ValueError
        return parsed.timestamp()
    except (AttributeError, ValueError):
        raise ValueError("stop_utc must specify an absolute UTC time") from None


def transport(config):
    value = config.get("nccl_p2p_disable")
    if value is not None and (type(value) is not int or value not in (0, 1)):
        raise ValueError("nccl_p2p_disable must be unset, 0 or 1")
    if "NCCL_P2P_DISABLE" in config:
        raise ValueError("Use only nccl_p2p_disable in campaign configuration")
    return value


def checked_config(config, simulated=False):
    transport(config)
    if config.get("schema_version") != 1 or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", str(config.get("campaign", ""))):
        raise ValueError("Invalid schema version or campaign name")
    gpu_ids = config.get("gpu_ids")
    if (not isinstance(gpu_ids, list) or not 1 <= len(gpu_ids) <= 2
            or any(type(index) is not int or index < 0 for index in gpu_ids)
            or len(set(gpu_ids)) != len(gpu_ids)):
        raise ValueError("Select exactly one or two distinct ROCr GPU indices")
    for name in ("reserve_seconds", "transfer_cap_bytes", "sample_cap_bytes", "max_retries"):
        if type(config.get(name)) is not int or config[name] < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if config["max_retries"] > 1 or config["sample_cap_bytes"] > config["transfer_cap_bytes"]:
        raise ValueError("Allow at most one retry and keep samples within the transfer cap")
    if config.get("sample_mode") != "staged":
        raise ValueError("Use staged samples in the supervised queue")
    if config.get("scope", "full") not in {"first", "full"}:
        raise ValueError("Choose first or full campaign scope")
    if not simulated:
        if config["transfer_cap_bytes"] <= config["sample_cap_bytes"]:
            raise ValueError("Reserve transfer capacity for exports in addition to sample bytes")
        if type(config.get("storage_cap_bytes")) is not int or config["storage_cap_bytes"] <= 0:
            raise ValueError("Specify a positive campaign evidence storage cap")
        if type(config.get("provider_auto_stop")) is not bool:
            raise ValueError("Record the verified provider_auto_stop status as true or false")
        if config.get("host") != socket.gethostname():
            raise ValueError("The configured host must match the rental's hostname")
        if config["reserve_seconds"] < 900:
            raise ValueError("The real campaign requires at least 15 minutes for export")
        if not config.get("export_directory") or not Path(config["export_directory"]).is_absolute():
            raise ValueError("Set an absolute mounted export directory")
        if not Path(config["export_directory"]).is_dir():
            raise ValueError("The configured export directory must already exist")
        if config.get("mini_checkpoint") and not Path(config["mini_checkpoint"]).is_absolute():
            raise ValueError("Mini checkpoint path must be absolute")
        if config.get("inkling_source") and not Path(config["inkling_source"]).is_absolute():
            raise ValueError("Inkling source path must be absolute")
        for field in ("sample_directory", "reference_scores", "plugin_directory"):
            if config.get(field) and not Path(config[field]).is_absolute():
                raise ValueError(f"{field} must be an absolute path")
        if config.get("inkling_image_id") and not re.fullmatch(r"sha256:[a-f0-9]{64}", config["inkling_image_id"]):
            raise ValueError("Inkling image must be pinned to docker image inspect's immutable ID")
        if not shutil.which("docker"):
            raise ValueError("Docker is required for the real campaign")
        site = plugin_site(config)
        config = dict(config, plugin_directory=str(site))
        try:
            config["plugin_hash"] = verified_site(site)
        except (ValueError, OSError, KeyError, TypeError):
            config["plugin_hash"] = None  # The plugin gate will block only dependent jobs.
        if config.get("reference_scores"):
            from .oracle import reviewed
            reviewed(read(config["reference_scores"]))
            fingerprint = sha(config["reference_scores"])
            if config.get("reference_sha256") != fingerprint:
                raise ValueError("Set reference_sha256 to the reviewed independent score file hash")
    utc(config.get("stop_utc"))
    return config


def code_hash(root=ROOT):
    files = list((root / "cdna2").rglob("*.py")) + list((root / "cdna2/data").glob("*.json"))
    files.extend((root / "cdna2/data").glob("*.patch"))
    return digest({path.relative_to(root).as_posix(): sha(path) for path in files})


def make_queue(config, simulated=False, rehearsal=False, host_key=None):
    known = models()
    primary = config["gpu_ids"][:1]
    jobs = []

    lock = runtime()

    def add(kind, model, seconds, *, scope="kernel", fmt=None, fixture="synthetic", runtime="stock", **args):
        trial = {"kind": kind, "model": model, "revision": known[model]["revision"],
                 "timeout": seconds, "gpu_ids": primary, "scope": scope, "format": fmt,
                 "fixture_kind": fixture, "order": len(jobs), "runtime": "simulation" if simulated else runtime}
        if not simulated:
            trial["image"] = config["inkling_image_id"] if runtime == "legacy" else lock["stock_image"]
            trial["version"] = lock["inkling_tag"] if runtime == "legacy" else lock["vllm"]
        trial.update(args)
        jobs.append(trial)

    if simulated:
        cases = ["baseline", "faster", "contamination", "drift", "unstable", "missing", "unavailable"]
        if rehearsal:
            cases += ["oom", "crash", "stall", "transient"]
        for case in cases:
            add("fake", MINI, 1 if case == "stall" else 5, scope="model", fmt="mixed",
                fixture="replay", candidate=case, variant="screen", pair="replay-mini")
        add("fake", MINI, 5, scope="model", fmt="mixed", fixture="replay",
            candidate="tp2", gpu_ids=config["gpu_ids"], tp=2, pair="replay-tp2")
    else:
        add("device", MINI, 90, scope="environment", gpu_ids=config["gpu_ids"])
        add("plugin", MINI, 240, scope="environment", runtime="plugin", fmt="mixed")
        if len(config["gpu_ids"]) == 2:
            add("collective", MINI, 120, scope="environment", gpu_ids=config["gpu_ids"])
        # The metadata's 32x32 MXFP8 recipe stores a scale row for every
        # physical weight row. Use the stored layout for the shared kernels.
        profiles = [(MINI, "nvfp4", 1), (MINI, "mxfp8", 1)]
        for source in read(DATA / "headers.lock.json")["sources"]:
            if source["model"] == ERGO:
                ergo(known[ERGO]["config"], source)
            tensors = {item["tensor"]: item["shape"] for item in source["tensors"]}
            groups = {shape[-2] // tensors[name + "_scale"][-2] for name, shape in tensors.items()
                      if name + "_scale" in tensors and len(shape) == 3}
            if len(groups) != 1 or source["revision"] != known[source["model"]]["revision"]:
                raise ValueError(f"Review projection layout for {source['model']}")
            profiles.append((source["model"], source["format"], groups.pop()))
        for model, fmt, row_group in profiles:
            add("components", model, 90, fmt=fmt, row_group=row_group, tokens=[1, 4], screen=True)

        first = config.get("scope") == "first"

        def mini(runtime, mode, tp=1, cache=False):
            add("mini", MINI, 1500 if first else 2700, scope="model", fmt="mixed", fixture="official", runtime=runtime,
                candidate=mode + ("-cached" if cache else ""), mode=mode, tp=tp, starts=2,
                prefix_cache=cache, screen=first, pair=f"{runtime}-mini-tp{tp}-cache{int(cache)}", blocks=5,
                input_tokens=1024, output_tokens=128, concurrency=1, gpu_ids=config["gpu_ids"][:tp])

        mini("plugin", "eager")
        add("mini", MINI, 900, scope="model", fmt="mixed", fixture="official", runtime="plugin",
            tp=1, candidate="diagnostic-slots", mode="eager", slot_diagnostic=True, starts=1,
            when="mini_isolation_failed", screen=first, prefix_cache=False)
        add("in_process", MINI, 900, scope="model", fmt="mixed", fixture="official", runtime="plugin",
            tp=1, candidate="in-process", mode="eager", when="mini_isolation_failed", screen=first)
        if config.get("sample_directory"):
            for model, fmt, _ in profiles:
                if model != MINI:
                    add("prefix", model, 90, fmt=fmt, fixture="checkpoint_prefix",
                        sample_cap_bytes=config["sample_cap_bytes"])
        if not first:
            mini("plugin", "graph")
            mini("plugin", "eager", cache=True)
            if config.get("profile"):
                add("profile", MINI, 600, fmt="mixed", scope="model", fixture="official", tp=1, runtime="plugin")
            add("projection", MINI, 180, fmt="bf16", screen=False)
            for model, fmt, group in profiles:
                add("components", model, 210, fmt=fmt, row_group=group, tokens=[1, 2, 4, 8, 16, 32, 128, 512],
                    screen=False)
            for model, fmt, group in profiles:
                if model != MINI:
                    inkling = model.startswith("thinkingmachines/")
                    add("experts", model, 300, scope="layer", fmt=fmt, row_group=group, fixture="synthetic_routed",
                        runtime="plugin" if inkling else "stock", screen=False,
                        cases=[[1, "reuse"], [2, "spread"], [4, "reuse"], [16, "skew"]])
            if config.get("enable_tp2"):
                mini("plugin", "eager", tp=2)
        if config.get("max_retries"):
            for orig in list(jobs):
                if orig.get("slot_diagnostic") or orig["kind"] not in {"components", "mini"} or orig.get("tp", 1) != 1:
                    continue
                fallback = dict(orig, order=len(jobs), after_oom=orig["order"], screen=True,
                                candidate="reduced-memory", pair=None)
                if orig["kind"] == "components":
                    fallback["tokens"] = [1]
                else:
                    fallback.update(max_seqs=2, blocks=1, starts=1, input_tokens=128, output_tokens=32)
                jobs.append(fallback)
        if not first and config.get("inkling_image_id"):
            def gate(name, seconds, tp=1):
                add("gate", MINI, seconds, scope="model", fmt="mixed", fixture="official", runtime="legacy",
                    gate=name, tp=tp, gpu_ids=config["gpu_ids"][:tp])

            gate("t2", 1200)
            gate("t3", 2100)
            mini("legacy", "eager")
            for arm in "RGK":
                add("diagnostic", MINI, 660, scope="model", fmt="mixed", fixture="official",
                    runtime="legacy", arm=arm, when="mini_isolation_failed", tp=1)
            mini("legacy", "graph")
            if config.get("enable_tp2"):
                gate("t3", 2700, tp=2)
    identity = {"code": code_hash(), "host": host_key, "config": config}
    for trial in jobs:
        if trial["kind"] == "collective" or trial.get("tp") == 2:
            trial["nccl_p2p_disable"] = transport(config)
        if "config" in known[trial["model"]]:
            trial["shape"] = model_shape(known[trial["model"]])
        trial["id"] = digest({"runtime": identity, "trial": trial})[:20]
    return jobs
