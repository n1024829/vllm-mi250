"""Synthetic TP1 decode component fixtures. Imported only by the opt-in worker."""

import os
from functools import partial
from time import perf_counter_ns

from vllm_cdna2.models.mistral5_nano.nano_full import require

SEED = 223


def hardware(torch):
    from vllm_cdna2.models.mistral5_nano.qualification_worker import check_environment

    compiler = check_environment(torch)
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    require(
        ("MI210" in props.name or "MI250" in props.name) and props.multi_processor_count == 104,
        "Expected a single MI210 or MI250 GCD",
    )
    require(free >= 6 * 1024**3, "Insufficient free memory for fixtures")
    return dict(
        name=props.name,
        arch=props.gcnArchName,
        cus=props.multi_processor_count,
        free=free,
        total=total,
        compiler=compiler,
        torch=torch.__version__,
        hip=torch.version.hip,
        seed=SEED,
    )


def exact(outputs, expected):
    import torch

    require(outputs.keys() == expected.keys(), "Incomplete output set")
    for key, actual in outputs.items():
        ref = expected[key]
        require(
            actual.shape == ref.shape
            and actual.dtype == ref.dtype
            and torch.isfinite(actual).all().item()
            and torch.equal(actual.view(torch.uint8), ref.view(torch.uint8)),
            f"Nonfinite output or bit mismatch: {key}",
        )


class Arm:
    def __init__(self, calls, outputs, expected, sync):
        self.calls = calls
        self.outputs = outputs
        self.expected = expected
        self.sync = sync

    def warm(self):
        for call in self.calls:
            call()

    def check(self):
        for tensor in self.outputs.values():
            tensor.fill_(float("nan"))
        self.warm()
        self.sync()
        exact(self.outputs, self.expected)

    def measure_ms(self):
        self.sync()
        start = perf_counter_ns()
        self.warm()
        self.sync()
        return (perf_counter_ns() - start) / 1e6


class Fixture:
    """One immutable input set and one reusable output set per workload and width."""

    def __init__(self, rows, width, sync):
        self.rows, self.width, self.sync = rows, width, sync
        self.kernels, self.outputs, self.expected = [], {}, {}

    def add(self, op, kernel, grid, args, ref, *constants):
        import torch

        key = f"{op}-{len(self.kernels)}"
        out = torch.empty_like(ref)
        self.outputs[key], self.expected[key] = out, ref
        self.kernels.append((op, kernel, grid, (*args, out, *constants)))
        return out

    def bind(self, settings):
        calls = []
        for op, kernel, grid, args in self.kernels:
            choice = settings[op]
            tile = choice["tile"]
            if op in ("w1", "w2"):
                # Expert grid.y stores N until the candidate tile is bound.
                grid = (grid[0], grid[1] // tile)
                args = (*args, tile)
            calls.append(
                partial(kernel[grid], *args, num_warps=choice["waves"], num_stages=1, enable_fp_fusion=False)
            )
        require(len(calls) == 5 * self.rows + 2, "Missing component launch")
        return Arm(calls, self.outputs, self.expected, self.sync)


def fixture(rows, width, banks, table):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_launch as launch
    from vllm_cdna2.models.mistral5_nano import ordered_device as gdp
    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix, _score
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four, projector
    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax

    case = Fixture(rows, width, torch.cuda.synchronize)
    gen = torch.Generator(device="cuda").manual_seed(SEED + width + rows)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    def bf(*shape):
        return rand(*shape).bfloat16()

    for _ in range(rows):
        k, v, beta = bf(24, 3, 128), bf(24, 3, 64), rand(24, 3).sigmoid()
        states = []
        gdp.recurrent(
            rand(24, 64, 128), bf(24, 128), k, v, beta, rand(24).sigmoid(), snapshots=states, divide=True
        )
        state, keys = states[0], gdp.normalize(k)
        for j in range(3):
            state = case.add("gdp", gdp._step, (24, 4), (state, keys, v, beta), states[j + 1], j, False)

    # Time only the two selected kernels. Freeze the intervening ordered
    # softmax from the control so candidate scratch cannot influence a peer.
    lengths = [width] if rows == 1 else [256, 257, width - 1, width]
    lengths = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    live = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
    grid = (rows, 16)
    q, cache = bf(rows, 16, 256), rand(rows, width, 512)
    score = torch.full((rows, 16, width), torch.nan, device="cuda")
    mixed = torch.full_like(q, torch.nan)
    _score[grid](q, cache, score, lengths, width, **gdp.OPTS)
    prob = vector_softmax(score, live)
    _mix[grid](prob, cache, mixed, lengths, width, **gdp.OPTS)
    case.add("score", _score, grid, (q, cache), score, lengths, width)
    case.add("mix", _mix, grid, (prob, cache), mixed, lengths, width)

    # The production ordered projector splits independent requests. Retain
    # ten routes per row and freeze the actual prepared W2 input from W1.
    reference = projector(experts=True, four=True)
    for i in range(rows):
        ids = torch.arange(10, device="cuda", dtype=torch.int32).flip(0).view(1, 10) + i * 7
        x = bf(1, 768)
        a, y1, hidden, y2 = [
            torch.full(shape, torch.nan, device="cuda", dtype=torch.bfloat16)
            for shape in ((1, 768), (10, 4096), (10, 4096), (10, 768))
        ]
        launch.expert_block(
            x,
            ids,
            rand(1, 10).softmax(-1),
            *banks,
            table,
            (a, y1, hidden, y2),
            torch.empty_like(x),
            projector=reference,
        )
        for op, source, pair, dst, repeat in (
            ("w1", a, banks[0], y1, 10),
            ("w2", hidden, banks[1], y2, 1),
        ):
            n, k = dst.size(1), source.size(1)
            case.add(op, _expert_four, (10, n), (source, *pair, ids), dst, k, n, repeat)
    return case


def execute(plan, record):
    require(os.getenv("TRITON_INTERPRET", "0") == "0", "Interpreter timings are invalid")
    import torch

    from vllm_cdna2.models.mistral5.mistral5_fast import activation_table
    from vllm_cdna2.models.mistral5_nano.finalists import CASES, qualify

    info = hardware(torch)
    record(dict(phase="hardware", **info))
    torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device="cuda").manual_seed(SEED)

    def bank(n, k):
        def byte(lo, hi, width):
            return torch.randint(lo, hi, (512, n, width), dtype=torch.uint8, device="cuda", generator=gen)

        return byte(0, 256, k // 2), byte(119, 125, k // 32)

    with torch.inference_mode():
        banks = bank(4096, 768), bank(768, 4096)
        table = activation_table(routed=True, device="cpu").cuda()
        fixtures = {name: fixture(*shape, banks, table) for name, shape in CASES.items()}
        result = qualify(plan, fixtures, record)
        info["peak_allocated"] = torch.cuda.max_memory_allocated()
        info["peak_reserved"] = torch.cuda.max_memory_reserved()
        return dict(hardware=info, **result)
