"""Best-effort per-device Linux sysfs sampling without extra packages."""

import os
from pathlib import Path


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _integer(path):
    value = _read(path)
    return int(value) if value and value.isdecimal() else None


def snapshot():
    result = {"hbm_devices": []}
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        device = card / "device"
        used = _integer(device / "mem_info_vram_used")
        if used is None:
            continue
        clocks = _read(device / "pp_dpm_sclk")
        temperatures = sorted(device.glob("hwmon/hwmon*/temp1_input"))
        result["hbm_devices"].append(
            {
                "bus": device.resolve().name,
                "used_bytes": used,
                "total_bytes": _integer(device / "mem_info_vram_total"),
                "busy_percent": _integer(device / "gpu_busy_percent"),
                "temperature_millicelsius": _integer(temperatures[0]) if temperatures else None,
                "active_clock": next((line.strip() for line in clocks.splitlines() if "*" in line), None)
                if clocks
                else None,
            }
        )
    meminfo = _read(Path("/proc/meminfo"))
    if meminfo:
        statistics = {
            line.split(":")[0]: line.split(":")[1].strip() for line in meminfo.splitlines() if ":" in line
        }
        value = statistics.get("MemAvailable")
        if value:
            result["host_ram_available_bytes"] = int(value.split()[0]) * 1024
    counters = _read(Path("/proc/stat"))
    if counters and counters.startswith("cpu "):
        values = [int(v) for v in counters.splitlines()[0].split()[1:9]]
        result["cpu_ticks"] = sum(values)
        result["idle_ticks"] = values[3] + values[4]
    if hasattr(os, "getloadavg"):
        result["host_load"] = list(os.getloadavg())
    return result


def summarize(samples):
    devices = {}
    for sample in samples:
        for device in sample.get("hbm_devices", []):
            devices.setdefault(device["bus"], []).append(device["used_bytes"])
    cpu = [s for s in samples if "cpu_ticks" in s]
    utilization = None
    if len(cpu) > 1:
        total = cpu[-1]["cpu_ticks"] - cpu[0]["cpu_ticks"]
        if total > 0:
            utilization = 100 * (1 - (cpu[-1]["idle_ticks"] - cpu[0]["idle_ticks"]) / total)
    return [
        {
            "bus": bus,
            "sampled_peak_bytes": max(values),
            "last_bytes": values[-1],
            "samples": len(values),
            "host_cpu_percent": utilization,
        }
        for bus, values in devices.items()
    ]


def map_ranks(samples, bdf_by_rank):
    """Map sampled sysfs buses to TP ranks by normalized BDF without remapping."""
    devices = {str(device["bus"]).strip().lower(): device for device in summarize(samples)}
    ranks = {}
    missing = []
    expected_buses = set()
    for rank, bdf in sorted(bdf_by_rank.items(), key=lambda item: int(item[0])):
        key = str(bdf).strip().lower()
        expected_buses.add(key)
        if key in devices:
            ranks[str(rank)] = {"rank": int(rank), "bdf": key, **devices[key]}
        else:
            missing.append(int(rank))
    return {
        "available": bool(devices),
        "ranks": ranks,
        "missing": missing,
        "unmapped_buses": sorted(set(devices) - expected_buses),
    }
