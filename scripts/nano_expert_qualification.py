"""M2.12 isolated synthetic Nano expert qualification on one gfx90a die."""

import argparse
import json
import math
import os
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

TILE = "VLLM_CDNA2_NANO_EXPERT_TILE"
REUSE = "VLLM_CDNA2_NANO_EXPERT_REUSE"
CASES = (
    ("decode8", 8),
    ("decode32", 32),
    ("repeat17", 16),
    ("skew32", 16),
    ("disjoint17", 16),
    ("repeat512", 16),
    ("tail504", 16),
)
EXPECTED_MATCHES = {
    "decode8": 0,
    "decode32": 0,
    "repeat17": 80,
    "skew32": 80,
    "disjoint17": 0,
    "repeat512": 2560,
    "tail504": 2437,
}
WARM, TRIALS = 2, 7
_EVIDENCE = None


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def emit(**data):
    line = json.dumps(data, allow_nan=False)
    print(line, flush=True)
    if _EVIDENCE is not None:
        _EVIDENCE.write(line)
        _EVIDENCE.write("\n")
        _EVIDENCE.flush()


def banks(torch, device, latent=768, hidden=4096):
    from vllm_cdna2.models.mistral5.mistral5_fast import activation_table

    generator = torch.Generator(device=device).manual_seed(212)

    def matrix(n, k):
        raw = torch.empty((512, n, k // 2), dtype=torch.uint8, device=device)
        scales = torch.empty((512, n, k // 32), dtype=torch.uint8, device=device)
        raw[:170].random_(0, 256, generator=generator)
        scales[:170].random_(118, 125, generator=generator)
        return raw, scales

    return matrix(hidden, latent), matrix(latent, hidden), activation_table(routed=True).to(device)


def route_ids(torch, case):
    ten = torch.arange(10, dtype=torch.int32)
    if case in ("decode8", "decode32"):
        return ten.flip(0)[None]
    if case == "repeat17":
        return torch.stack([ten.roll(i) for i in range(17)])
    if case == "repeat512":
        return torch.stack([ten.roll(i) for i in range(512)])
    if case == "skew32":
        return torch.stack([torch.cat((ten[:5], 5 + (ten[5:] + 5 * i) % 165)) for i in range(32)])
    if case == "disjoint17":
        return torch.arange(170, dtype=torch.int32).reshape(17, 10).flip(0)
    if case == "tail504":
        generator = torch.Generator().manual_seed(212)
        return torch.stack(
            [torch.randperm(170, generator=generator, dtype=torch.int32)[:10] for _ in range(504)]
        )
    raise ValueError(case)


def fixture(torch, bank, case):
    up, down, table = bank
    device = table.device
    n, k = up[0].size(1), down[0].size(1)
    ids = route_ids(torch, case)
    rows = len(ids)
    owners = ids.flatten().sort().values
    matches = int((owners[::2] == owners[1::2]).sum())
    require(ids.min() >= 0 and ids.max() < 170, "Uninitialised expert")
    require(matches == EXPECTED_MATCHES[case], f"Unexpected route matches for {case}: {matches}")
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


def configure(tile, reuse, *, tiles=(0, 0)):
    from vllm_cdna2.models.mistral5_nano.candidate import Ordered, expert_options
    from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

    os.environ[TILE], os.environ[REUSE] = str(tile), str(int(reuse))
    require(expert_options() == (tile, reuse), "Wrong switches")
    target = object.__new__(Ordered)
    target.expert_reuse = reuse
    target.expert_dispatch = Counter()
    target.petit_dispatch = Counter()
    target.project = projector(
        experts=True,
        panels=True,
        four=True,
        max_rows=512,
        tiles=tiles,
        dispatch=target.petit_dispatch if any(tiles) else None,
        expert_tile=tile,
        reuse=reuse,
        expert_dispatch=target.expert_dispatch,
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


def check_subnormals_and_tiles(torch, device):
    """Non-vacuous row-major/Petit block oracle plus direct subnormal projections."""
    from vllm_cdna2.models.mistral5 import mistral5_fast as fast
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch
    from vllm_cdna2.models.mistral5_nano import weights

    hidden, latent, rows = 64, 32, 17
    generator = torch.Generator(device="cpu").manual_seed(912)
    table = fast.activation_table(routed=True).to(device)
    ids = torch.arange(10, dtype=torch.int32).repeat(rows, 1).to(device)
    flat_ids = ids.flatten().cpu().tolist()
    gains = torch.rand(rows, 10, generator=generator)
    gains[::2, 3] = 0
    gains = (3.16 * gains / gains.sum(1, keepdim=True)).to(device)

    def full_oracle(source, output, raw, scale, repeat):
        for slot in range(rows * 10):
            expert = flat_ids[slot]
            values = fast._decode_pairs(raw[expert].cpu(), scale[expert].cpu())
            products = values.float() * source[slot // repeat].cpu().float()
            sums = torch.zeros_like(products[:, :4])
            for group in products.split(4, dim=1):
                sums += group
            ref = sum(sums.unbind(1)).bfloat16()
            require(torch.equal(ref, output[slot].cpu()), "Small CPU projection mismatch")

    def combine_oracle(out, y2):
        weighted = y2.cpu().float().reshape(rows, 10, -1) * gains.cpu()[..., None]
        require(torch.equal(sum(weighted.unbind(1)).bfloat16(), out.cpu()), "Small combined mismatch")

    raw_up = torch.randint(0, 256, (512, hidden, latent // 2), dtype=torch.uint8, generator=generator)
    scale_up = torch.randint(121, 128, (512, hidden, latent // 32), dtype=torch.uint8, generator=generator)
    raw_down = torch.randint(0, 256, (512, latent, hidden // 2), dtype=torch.uint8, generator=generator)
    scale_down = torch.randint(121, 128, (512, latent, hidden // 32), dtype=torch.uint8, generator=generator)
    up = (raw_up.to(device), scale_up.to(device))
    down = (raw_down.to(device), scale_down.to(device))

    x = torch.randn(rows, latent, generator=generator).bfloat16().to(device)
    a = torch.empty_like(x)
    y1 = x.new_empty((rows * 10, hidden))
    hidden_act = torch.empty_like(y1)
    y2 = x.new_empty((rows * 10, latent))
    row = torch.empty_like(x)
    target = configure(16, True)
    routes = target.expert_routes(ids)
    launch.expert_block(
        x,
        ids,
        gains,
        up,
        down,
        table,
        (a, y1, hidden_act, y2),
        row,
        routing=routes,
        projector=target.project,
    )
    require(target.expert_dispatch == {"pairs": 2, "sort": 1}, "Wrong row-major paired dispatch")
    require(
        all(bool(torch.isfinite(t).all()) and bool(t.any()) for t in (a, y1, hidden_act, y2, row)),
        "Small normal fixture output is zero or non-finite",
    )
    full_oracle(a, y1, raw_up, scale_up, 10)
    full_oracle(hidden_act, y2, raw_down, scale_down, 1)
    combine_oracle(row, y2)

    # Petit tiled storage must reproduce the oracle-verified row-major block
    # bit for bit, including asymmetric W1/W2 widths.
    for tiles in ((32, 32), (8, 32)):
        tiled = weights.Bank(device, 0, 1, False, tiles)
        for part, raw, scale in (("w1", raw_up, scale_up), ("w2", raw_down, scale_down)):
            width = tiles[0 if part == "w1" else 1]
            t_raw = torch.stack([weights.tile_expert(t, width, scales=False) for t in raw])
            t_scale = torch.stack([weights.tile_expert(t, width, scales=True) for t in scale])
            tiled.values[f"experts.{part}.weight"] = t_raw.to(device)
            tiled.values[f"experts.{part}.weight_scale"] = t_scale.to(device)
        tiled.ordered = configure(16, True, tiles=tiles)
        tiled.clamp = table
        out2 = tiled.partial(x, ids, gains, "")
        require(tiled.ordered.expert_dispatch == {"pairs": 2, "sort": 1}, "Wrong tiled paired dispatch")
        expected_petit = {("w1", tiles[0]): 1, ("w2", tiles[1]): 1}
        require(tiled.ordered.petit_dispatch == expected_petit, "Wrong tiled layout dispatch")
        require(
            bool(torch.isfinite(out2).all()) and bool(out2.any()),
            "Tiled row output is zero or non-finite",
        )
        require(torch.equal(row.view(torch.int16), out2.view(torch.int16)), "Tiled row mismatch")

    # Direct W1 and W2 projections with all-zero scales produce subnormal
    # decoded BF16 weights. Large BF16 inputs keep both projections nonzero, so
    # the CPU oracle checks subnormal handling and RNE stores non-vacuously.
    raw_sub_up = torch.randint(0, 256, (512, hidden, latent // 2), dtype=torch.uint8, generator=generator)
    scale_sub_up = torch.zeros((512, hidden, latent // 32), dtype=torch.uint8)
    raw_sub_down = torch.randint(0, 256, (512, latent, hidden // 2), dtype=torch.uint8, generator=generator)
    scale_sub_down = torch.zeros((512, latent, hidden // 32), dtype=torch.uint8)
    words_up = fast._decode_pairs(raw_sub_up[0, :16], scale_sub_up[0, :16]).view(torch.uint16)
    words_down = fast._decode_pairs(raw_sub_down[0, :16], scale_sub_down[0, :16]).view(torch.uint16)
    subnormals = int((((words_up & 0x7F80) == 0) & ((words_up & 0x007F) != 0)).sum())
    subnormals_down = int((((words_down & 0x7F80) == 0) & ((words_down & 0x007F) != 0)).sum())
    require(subnormals > 0 and subnormals_down > 0, "Fixture has no subnormal decoded weights")
    x_sub = (torch.randn(rows, latent, generator=generator) * (2.0**80)).bfloat16().to(device)
    hidden_sub = (torch.randn(rows * 10, hidden, generator=generator) * (2.0**80)).bfloat16().to(device)
    y1_sub = x_sub.new_empty((rows * 10, hidden))
    y2_sub = x_sub.new_empty((rows * 10, latent))
    sub_target = configure(16, True)
    sub_routes = sub_target.expert_routes(ids)
    sub_target.project(
        x_sub,
        raw_sub_up.to(device),
        scale_sub_up.to(device),
        ids,
        y1_sub,
        "packed",
        repeat=10,
        routing=sub_routes,
    )
    sub_target.project(
        hidden_sub,
        raw_sub_down.to(device),
        scale_sub_down.to(device),
        ids,
        y2_sub,
        "packed",
        repeat=1,
        routing=sub_routes,
    )
    require(sub_target.expert_dispatch == {"pairs": 2, "sort": 1}, "Wrong subnormal paired dispatch")
    require(
        bool(torch.isfinite(y1_sub).all())
        and bool(y1_sub.any())
        and bool(torch.isfinite(y2_sub).all())
        and bool(y2_sub.any()),
        "Subnormal projection output is zero or non-finite",
    )
    full_oracle(x_sub, y1_sub, raw_sub_up, scale_sub_up, 10)
    full_oracle(hidden_sub, y2_sub, raw_sub_down, scale_sub_down, 1)
    emit(
        tiled="passed",
        subnormals=subnormals,
        w2_subnormals=subnormals_down,
        subnormal_projection="passed",
        tiled_blocks=[32, 32, 8, 32],
    )


def changed_routes(torch, data, tile, check, check_pass):
    before = data.ids.clone()

    def run(enabled):
        check()
        target = arm(data, tile, enabled)
        execute(target, data)
        counts = evidence(target, data, tile, enabled, 1)
        return data.out.clone(), counts

    original, original_dispatch = run(False)
    rotated = torch.roll(before, 1, dims=1)
    require(not torch.equal(rotated, before), "Changed route fixture did not change")
    data.ids.copy_(rotated)
    changed, changed_dispatch = run(False)
    reuse_changed, reuse_dispatch = run(True)
    require(
        torch.equal(changed.view(torch.int16), reuse_changed.view(torch.int16)),
        "Changed route parity failed",
    )
    require(
        not torch.equal(original.view(torch.int16), changed.view(torch.int16)),
        "Changed routes did not change output",
    )
    data.ids.copy_(before)
    restored, restored_dispatch = run(True)
    require(torch.equal(original.view(torch.int16), restored.view(torch.int16)), "Route restore failed")
    emit(
        routes="passed",
        check_pass=check_pass,
        case=data.case,
        rows=len(data.ids),
        dispatch={
            "control": original_dispatch,
            "changed_control": changed_dispatch,
            "changed_reuse": reuse_dispatch,
            "restored_reuse": restored_dispatch,
        },
    )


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


def main():
    global _EVIDENCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require(
        os.getenv("SLURM_JOB_ID") and os.getenv("SLURM_JOB_PARTITION") in ("MI210", "MI250"),
        "Wrong allocation",
    )
    require(re.fullmatch(r"[0-9a-f]{40}", os.getenv("HEAD_SHA", "")), "Missing HEAD_SHA")
    require(re.fullmatch(r"[0-9a-f]{64}", os.getenv("SIF_SHA256", "")), "Missing SIF_SHA256")
    require(os.environ.get("TRITON_INTERPRET", "0") == "0", "Interpreter forbidden")
    require(
        not any(k.startswith("VLLM_CDNA2_NANO_") and v not in ("", "0") for k, v in os.environ.items()),
        "Inherited Nano experiments",
    )
    started = time.monotonic()
    args.output.mkdir(parents=True)
    with (args.output / "events.jsonl").open("x", encoding="utf8") as _EVIDENCE:
        try:
            import torch

            from vllm_cdna2 import runtime
            from vllm_cdna2.plugin import capability

            devices = capability(torch)
            require(
                len(devices) == 1
                and devices[0]["supported"]
                and ("MI210" in devices[0]["name"] or "MI250" in devices[0]["name"])
                and runtime.check_version() == runtime.rocm_build(),
                "Expected one pinned MI210 or MI250 gfx90a",
            )
            emit(
                status="start",
                job=os.environ["SLURM_JOB_ID"],
                partition=os.environ["SLURM_JOB_PARTITION"],
                device=devices[0],
                torch=torch.__version__,
                site_sha256=runtime.site_hash(),
                commit=os.environ["HEAD_SHA"],
                sif_sha256=os.environ["SIF_SHA256"],
            )
            torch.set_num_threads(2)
            os.environ["VLLM_CDNA2_NANO_4K"] = "1"

            def check():
                return None

            bank = banks(torch, "cuda")
            check_subnormals_and_tiles(torch, "cuda")
            cases = []
            for name, tile in CASES:
                data = fixture(torch, bank, name)
                counts = parity(torch, data, tile, check)
                emit(parity="passed", case=name, rows=len(data.ids), matches=data.matches, dispatch=counts)
                cases.append((data, tile))
            for data, tile in cases:
                if data.case in ("repeat17", "tail504"):
                    changed_routes(torch, data, tile, check, 1)
            for data, tile in cases:
                timings(torch, data, tile, check)
            for data, tile in cases:
                counts = parity(torch, data, tile, check)
                emit(rollback="passed", case=data.case, dispatch=counts)
                if data.case in ("repeat17", "tail504"):
                    changed_routes(torch, data, tile, check, 2)
            torch.cuda.synchronize()
        finally:
            os.environ[TILE], os.environ[REUSE], os.environ["VLLM_CDNA2_NANO_4K"] = "16", "0", "0"
        emit(status="complete", scope="synthetic experts only", elapsed_s=time.monotonic() - started)


if __name__ == "__main__":
    main()
