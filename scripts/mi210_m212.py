"""Isolated M2.12 synthetic expert screen. No model, server or session control."""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

M28 = "9bffd7073a09b2d53e704193f1ddf0b7b280866d3659422ed7acf72007af6a2c"
SHA = "396dc95e84e769238a1e5e4bde044a86711a4c0afe19c8a7dd5f636590f07e05"
TILE = "VLLM_CDNA2_NANO_EXPERT_TILE"
REUSE = "VLLM_CDNA2_NANO_EXPERT_REUSE"
CASES = (("decode8", 8), ("decode32", 32), ("repeat", 16), ("skew", 16), ("disjoint", 16))
WARM, TRIALS = 2, 7


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def admit(session, remaining):
    require(740 <= remaining <= 7200, "Skip M2.12 outside the available time")
    require(
        session["campaign"] == "qualify-combined"
        and session["status"] == "complete"
        and session["active"] is None
        and session["production_enabled"] is False
        and session["attempted_order"] == session["order"] == ["nano"],
        "M2.8 did not finish cleanly",
    )
    nano = session["nano"]
    require(
        nano["manifest"] == M28
        and nano["status"] == "complete"
        and nano["campaign"] == "qualify-combined"
        and nano["target_checks"] == "passed"
        and nano["boundary_stats"],
        "Missing frozen M2.8 qualification",
    )


def check_time(start, stop_epoch):
    require(time.monotonic() - start < 240 and time.time() < stop_epoch - 440, "Deadline")


def unpack(folder):
    (wheel,) = Path(__file__).parent.glob("*.whl")
    require(hashlib.sha256(wheel.read_bytes()).hexdigest() == SHA, "Wrong wheel")
    with zipfile.ZipFile(wheel) as package:
        package.extractall(folder)
    sys.path.insert(0, folder)


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def banks(torch, device, latent=768, hidden=4096):
    from vllm_cdna2.models.mistral5.mistral5_fast import activation_table

    generator = torch.Generator(device=device).manual_seed(212)

    def matrix(n, k):
        # Preserve the 512-expert ABI. Only IDs 0..169 occur.
        raw = torch.empty((512, n, k // 2), dtype=torch.uint8, device=device)
        scales = torch.empty((512, n, k // 32), dtype=torch.uint8, device=device)
        raw[:170].random_(0, 256, generator=generator)
        scales[:170].random_(118, 125, generator=generator)
        return raw, scales

    return matrix(hidden, latent), matrix(latent, hidden), activation_table(routed=True).to(device)


def fixture(torch, bank, case):
    up, down, table = bank
    device = table.device
    n, k = up[0].size(1), down[0].size(1)
    ten = torch.arange(10, dtype=torch.int32)
    if case.startswith("decode"):
        ids = ten.flip(0)[None]
    elif case == "repeat":
        ids = torch.stack([ten.roll(i) for i in range(17)])
    elif case == "skew":
        ids = torch.stack([torch.cat((ten[:5], 5 + (ten[5:] + 5 * i) % 165)) for i in range(32)])
    elif case == "disjoint":
        ids = torch.arange(170, dtype=torch.int32).reshape(17, 10).flip(0)
    else:
        raise ValueError(case)
    rows = len(ids)
    require(ids.min() >= 0 and ids.max() < 170, "Uninitialised expert")
    owners = ids.flatten().sort().values
    matches = int((owners[::2] == owners[1::2]).sum())
    require((matches > 0) == (case in ("repeat", "skew")), "Invalid routes")
    gen = torch.Generator().manual_seed(212 + rows)
    x = torch.randn(rows, k, generator=gen).bfloat16().to(device)
    gains = torch.rand(rows, 10, generator=gen)
    gains[::2, 3] = 0
    gains = (3.16 * gains / gains.sum(1, keepdim=True)).to(device)
    scratch = (
        torch.empty_like(x),
        x.new_empty((10 * rows, n)),
        x.new_empty((10 * rows, n)),
        x.new_empty((10 * rows, k)),
    )
    return SimpleNamespace(
        case=case,
        matches=matches,
        ids=ids.to(device),
        gains=gains,
        x=x,
        bank=bank,
        scratch=scratch,
        out=torch.empty_like(x),
    )


def configure(tile, reuse):
    from vllm_cdna2.models.mistral5_nano.candidate import Ordered, expert_options
    from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

    os.environ[TILE], os.environ[REUSE] = str(tile), str(int(reuse))
    require(expert_options() == (tile, reuse), "Wrong switches")
    target = object.__new__(Ordered)
    target.expert_reuse = reuse
    target.expert_dispatch = Counter()
    target.project = projector(
        experts=True,
        panels=True,
        four=True,
        max_rows=512,
        expert_tile=tile,
        reuse=reuse,
        dispatch=target.expert_dispatch,
    )
    return target


def execute(target, data):
    from vllm_cdna2.models.mistral5.mistral5_launch import expert_block

    routes = target.expert_routes(data.ids)
    expert_block(
        data.x,
        data.ids,
        data.gains,
        *data.bank,
        data.scratch,
        data.out,
        routing=routes,
        projector=target.project,
    )


def arm(data, tile, enabled):
    return configure(tile if enabled else 16, enabled and len(data.ids) > 1)


def evidence(target, data, tile, enabled, count):
    expected = (
        {"pairs": 2 * count, "sort": count}
        if enabled and len(data.ids) > 1
        else {f"tile{tile if enabled else 16}": 2 * count}
    )
    require(target.expert_dispatch == expected, f"Unexpected dispatch {target.expert_dispatch}")
    return dict(target.expert_dispatch)


def oracle(torch, data):
    # Independent spot check of W1/W2 using the prepared inputs, plus every combined channel.
    from vllm_cdna2.models.mistral5.mistral5_fast import _decode_pairs

    a, y1, b, y2 = data.scratch
    for source, output, (raw, scale), repeat in ((a, y1, data.bank[0], 10), (b, y2, data.bank[1], 1)):
        for slot in (0, data.ids.numel() - 1):
            expert = int(data.ids.flatten()[slot])
            weights = _decode_pairs(raw[expert, -8:].cpu(), scale[expert, -8:].cpu())
            products = weights.float() * source[slot // repeat].cpu().float()
            sums = torch.zeros(8, 4)
            for group in products.split(4, dim=1):
                sums += group
            ref = sum(sums.unbind(1)).bfloat16()
            require(torch.equal(ref, output[slot, -8:].cpu()), "CPU ordered projection mismatch")
    weighted = y2.cpu().float().reshape(len(data.ids), 10, -1) * data.gains.cpu()[..., None]
    require(torch.equal(sum(weighted.unbind(1)).bfloat16(), data.out.cpu()), "CPU gain mismatch")


def parity(torch, data, tile, check):
    original = [t.clone() for t in (data.ids, data.gains, data.x)]
    dispatch = []
    for enabled in (False, True, False):
        check()
        target = arm(data, tile, enabled)
        outputs = (*data.scratch, data.out)
        for tensor in outputs:
            tensor.fill_(float("nan"))
        execute(target, data)
        dispatch.append(evidence(target, data, tile, enabled, 1))
        require(
            all(torch.equal(t, o) for t, o in zip((data.ids, data.gains, data.x), original)), "Input mutation"
        )
        require(all(torch.isfinite(t).all() for t in outputs) and data.out.any(), "Invalid expert output")
        words = [t.view(torch.int16) for t in outputs]
        if len(dispatch) == 1:
            oracle(torch, data)
            ref = [t.clone() for t in words]
        else:
            require(
                all(torch.equal(a, b) for a, b in zip(ref, words)), f"Parity or rollback failed {data.case}"
            )
    check()
    return dispatch


def timings(torch, data, tile, check):
    for order in ("01", "10"):
        for flag in order:
            enabled = flag == "1"
            check()
            target = arm(data, tile, enabled)
            for _ in range(WARM):
                check()
                execute(target, data)
            torch.cuda.synchronize()
            times = []
            for _ in range(TRIALS):
                check()
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                execute(target, data)
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            check()
            counts = evidence(target, data, tile, enabled, WARM + TRIALS)
            require(all(math.isfinite(t) and t > 0 for t in times), "Bad event time")
            emit(
                case=data.case,
                rows=len(data.ids),
                order=order,
                enabled=int(flag),
                dispatch=counts,
                samples_ms=times,
                median_ms=statistics.median(times),
                range_ms=[min(times), max(times)],
            )


def run(check, folder, *, manifest=M28):
    import torch

    import vllm_cdna2.models.mistral5_nano.ordered_mx as mx

    require(Path(mx.__file__).resolve().is_relative_to(Path(folder).resolve()), "Wrong package")
    require(torch.version.hip and torch.cuda.device_count() == 1, "Expected one ROCm device")
    gpu = torch.cuda.get_device_properties(0)
    require("MI210" in gpu.name and gpu.gcnArchName.split(":")[0] == "gfx90a", "Expected gfx90a MI210")
    emit(wheel=SHA, manifest=manifest, gpu=gpu.name, arch=gpu.gcnArchName, torch=torch.__version__)
    torch.set_num_threads(2)
    os.environ["VLLM_CDNA2_NANO_4K"] = "1"
    try:
        check()
        bank = banks(torch, "cuda")
        cases = []
        for name, tile in CASES:
            check()
            data = fixture(torch, bank, name)
            counts = parity(torch, data, tile, check)
            emit(parity="passed", case=name, rows=len(data.ids), matches=data.matches, dispatch=counts)
            cases.append((data, tile))
        for data, tile in cases:
            timings(torch, data, tile, check)
        for data, tile in cases:
            counts = parity(torch, data, tile, check)
            emit(rollback="passed", case=data.case, dispatch=counts)
        torch.cuda.synchronize()
        check()
    finally:
        os.environ[TILE], os.environ[REUSE], os.environ["VLLM_CDNA2_NANO_4K"] = "16", "0", "0"


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("session", type=Path)
    parser.add_argument("stop_epoch", type=int)
    parser.add_argument("--approved-m212", action="store_true", required=True)
    args = parser.parse_args()
    session = json.loads(args.session.read_bytes())
    require(session.get("stop_epoch", args.stop_epoch) == args.stop_epoch, "Changed stop epoch")
    admit(session, args.stop_epoch - time.time())
    require(os.environ.get("TRITON_INTERPRET", "0") == "0", "Interpreter forbidden")
    require(
        not any(k.startswith("VLLM_CDNA2_NANO_") and v not in ("", "0") for k, v in os.environ.items()),
        "Inherited Nano experiments",
    )

    def check():
        check_time(started, args.stop_epoch)

    with tempfile.TemporaryDirectory() as folder:
        unpack(folder)
        check()
        run(check, folder)
    check()
    emit(status="complete", scope="synthetic experts only", elapsed_s=time.monotonic() - started)


if __name__ == "__main__":
    main()
