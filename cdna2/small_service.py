"""Plan a loopback Small experiment. Only the explicit launch command starts Docker."""
import argparse
import json
from pathlib import Path
import re
import socket
import subprocess

from .io import read, save
from .layouts import SMALL
from .runtime import runtime, verified_site
from .small_cache import INPUT, OUTPUT, blocks_per_request, check_capacity
from .small_weights import verify
from .stage import check_tree

PORTS = (18180, 18181)


def example():
    """One synthetic host with deliberately non-adjacent die pairs."""
    return dict(synthetic=True, hosts=[
        dict(host="example", fabric="XGMI", package_source="fixture",
             packages=[dict(id=f"package-{i}", replica=i//4, devices=[
                 dict(rocr=j, bdf=f"0000:{j+1:02x}:00.0", product="MI250", arch="gfx90a")
                 for j in (i, i+8)]) for i in range(8)])])


def groups(inventory):
    if type(inventory.get("synthetic")) is not bool:
        raise ValueError("Identify synthetic inventories explicitly")
    result = [dict(devices=[]), dict(devices=[])]
    hosts = set()
    for node in inventory["hosts"]:
        host = node["host"]
        if (not host or host in hosts or not node["packages"]
                or any(node.get(k, "").lower() in ("", "unknown") for k in ("fabric", "package_source"))):
            raise ValueError("Missing host, fabric or package provenance")
        hosts.add(host)
        ids, buses, packages = set(), set(), set()
        for card in node["packages"]:
            role = card["replica"]
            if (type(role) is not int or role not in (0, 1) or not card["id"]
                    or card["id"] in packages or len(card["devices"]) != 2):
                raise ValueError("Expected unique two-die packages")
            packages.add(card["id"])
            group = result[role]
            if group.setdefault("host", host) != host:
                raise ValueError("Keep a TP8 replica within one host")
            for device in card["devices"]:
                index, bdf = device["rocr"], device["bdf"].lower()
                if (type(index) is not int or index < 0 or index in ids or bdf in buses
                        or not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", bdf)
                        or device["product"] != "MI250" or device["arch"] != "gfx90a"):
                    raise ValueError("Missing, duplicate or unsupported device")
                ids.add(index)
                buses.add(bdf)
                group["devices"].append(index)
    if any(len(g["devices"]) != 8 for g in result):
        raise ValueError("Require two disjoint groups of four packages")
    return result


def command(replica, users, chunk=512, asynchronous=False, prefix_cache=False):
    if replica not in (0, 1) or users not in (4, 6, 8) or chunk not in (256, 512):
        raise ValueError("Unsupported launch profile")
    return ["vllm", "serve", "/small", "--served-model-name", SMALL, "--host", "127.0.0.1",
            "--port", str(PORTS[replica]), "--tokenizer-mode", "inkling",
            "--reasoning-parser", "inkling", "--tensor-parallel-size", "8",
            "--distributed-executor-backend", "mp", "--model-impl", "vllm", "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16", "--gpu-memory-utilization", "0.92",
            "--max-model-len", str(INPUT+OUTPUT), "--max-num-seqs", str(users//2),
            "--max-num-batched-tokens", str(chunk), "--enable-chunked-prefill",
            "--enable-hybrid-kv-cache-manager", "--disable-extensible-kv-cache",
            "--enable-prefix-caching" if prefix_cache else "--no-enable-prefix-caching",
            "--disable-custom-all-reduce", "--enforce-eager", "--limit-mm-per-prompt", '{"image":0}',
            *(["--async-scheduling", "--async-scheduling-depth", "2"] if asynchronous
              else ["--no-async-scheduling"])]


def proxy(users):
    if users not in (4, 6, 8):
        raise ValueError("Expected 4, 6 or 8 users")
    servers = "\n".join(f"    server small{i} 127.0.0.1:{port} check maxconn {users//2}"
                        for i, port in enumerate(PORTS))
    return f"""defaults
    mode http
    timeout connect 5s
    timeout client 2h
    timeout server 2h
    timeout queue 30s
    retries 0

listen inkling
    bind 127.0.0.1:18179
    balance leastconn
    option http-server-close
    option httpchk GET /health
{servers}
"""


def plan(inventory, users, chunk, asynchronous, prefix_cache):
    roles = groups(inventory)
    for i, role in enumerate(roles):
        role["command"] = command(i, users, chunk, asynchronous, prefix_cache)
    return dict(replicas=roles, synthetic=inventory["synthetic"], users=users, chunk=chunk,
                async_scheduling=asynchronous, prefix_cache=prefix_cache,
                usable_blocks_per_die=users//2 * blocks_per_request(chunk*(2 if asynchronous else 1)),
                stock_image=runtime()["stock_image"], qualified=False)


def launch(args, profile):
    role = profile["replicas"][args.replica]
    if profile["synthetic"] or role["host"] != socket.gethostname():
        raise ValueError("A real inventory matching this host is required")
    root, site = args.checkpoint.resolve(strict=True), args.site.resolve(strict=True)
    fingerprint = verified_site(site)
    check_tree(site/"cdna2_inkling", "stock")
    checked = verify(root)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"profile.json", dict(profile, role=args.replica, checkpoint=checked, build=fingerprint))
    env = dict(PYTHONPATH="/opt/cdna2", PYTHONDONTWRITEBYTECODE=1, VLLM_PLUGINS="cdna2",
               CDNA2_INKLING=1, CDNA2_TRAFFIC=1, CDNA2_EVIDENCE_DIR="/results",
               VLLM_ROCM_USE_AITER=0, VLLM_USE_RUST_FRONTEND=0, VLLM_NO_USAGE_STATS=1,
               HF_HUB_OFFLINE=1, NCCL_DEBUG="INFO", VLLM_KV_CACHE_LAYOUT="LBNHC",
               ROCR_VISIBLE_DEVICES=",".join(map(str, role["devices"])))
    docker = ["docker", "run", "--pull", "never", "--rm", "--init", "--network", "host",
              "--device", "/dev/kfd", "--device", "/dev/dri", "--shm-size", "16g",
              "--mount", f"type=bind,src={site},dst=/opt/cdna2,readonly",
              "--mount", f"type=bind,src={root},dst=/small,readonly",
              "--mount", f"type=bind,src={args.output.resolve()},dst=/results"]
    for key, value in env.items():
        docker.extend(["-e", f"{key}={value}"])
    with (args.output/"server.log").open("xb") as log:
        subprocess.run(docker + ["--entrypoint", "vllm", profile["stock_image"], *role["command"][1:]],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def assess(path):
    profile = read(path/"profile.json")
    if (profile["synthetic"] or not profile["checkpoint"]["payload_authenticated"]
            or profile["checkpoint"]["model"] != SMALL or profile["stock_image"] != runtime()["stock_image"]):
        raise ValueError("Missing live snapshot or runtime evidence")
    result = check_capacity(read(path/"capacity.json"), profile["users"]//2,
                            profile["chunk"], profile["async_scheduling"])
    devices = []
    for rank in range(8):
        row = read(path/f"reserved-{rank}.json")
        if (row["rank"] != rank or not re.search(r"\bMI250\b", row["device"])
                or row["reserved"] <= 0 or row["free"] < 0):
            raise ValueError("Check live TP8 identity and reservation")
        devices.append(row)
    return dict(result, replica=profile["role"], qualified=False,
                min_free_bytes=min(d["free"] for d in devices),
                max_reserved_bytes=max(d["reserved"] for d in devices))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("example")
    commands.add_parser("assess").add_argument("directory", type=Path)
    for name in ("plan", "launch"):
        sub = commands.add_parser(name)
        sub.add_argument("inventory", type=Path)
        sub.add_argument("output", type=Path)
        sub.add_argument("--users", type=int, choices=(4, 6, 8), default=4)
        sub.add_argument("--chunk", type=int, choices=(256, 512), default=512)
        sub.add_argument("--async-scheduling", action="store_true")
        sub.add_argument("--prefix-cache", action="store_true")
        if name == "launch":
            sub.add_argument("--replica", type=int, choices=(0, 1), required=True)
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--site", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "example":
        print(json.dumps(example(), indent=2))
    elif args.action == "assess":
        print(json.dumps(assess(args.directory)))
    else:
        profile = plan(read(args.inventory), args.users, args.chunk, args.async_scheduling, args.prefix_cache)
        if args.action == "launch":
            launch(args, profile)
        else:
            args.output.mkdir(parents=True, exist_ok=False)
            save(args.output/"plan.json", profile)
            (args.output/"haproxy.cfg").write_text(proxy(args.users), encoding="ascii", newline="\n")
