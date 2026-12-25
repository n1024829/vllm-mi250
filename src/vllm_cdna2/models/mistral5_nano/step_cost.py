"""Isolated TP1 step diagnostics. Never patch the service or timed trials."""

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
from time import perf_counter_ns
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano.nano_full import require


def opportunities(steps, depth):
    """Count reached positions only. The last window may be censored by a stop."""
    require(type(depth) is int and depth in (0, 1, 2) and len(steps) >= 3, "Incomplete step sample")
    accepted = [0] * depth
    reached = [0] * depth
    for width, commit in steps[1:-1]:
        require(1 <= commit <= width <= depth + 1, "Invalid verification progress")
        for i in range(width - 1):
            reached[i] += 1
            if commit == i + 1:
                break
            accepted[i] += 1
    return dict(
        accepted=accepted, reached=reached, steps=len(steps) - 2, committed=sum(n for _, n in steps[1:-1])
    )


def materialized_bytes(output):
    """Selected D2H payload in the pinned runner, including padded token buffers."""
    sizes = {}
    for name in (
        "sampled_token_ids",
        "num_sampled_tokens_np",
        "num_drafted_tokens_per_req_np",
        "num_verified_tokens_per_req_np",
        "num_nans",
    ):
        value = getattr(output, name, None)
        if value is not None:
            sizes[name] = int(value.nbytes)
    for group in ("logprobs_tensors", "sampling_mask_tensors"):
        value = getattr(output, group, None)
        if value is not None:
            for name in (
                "logprob_token_ids",
                "logprobs",
                "selected_token_ranks",
                "cu_num_generated_tokens_tensor",
                "token_ids",
                "packed_mask",
                "counts",
            ):
                t = getattr(value, name, None)
                if t is not None:
                    sizes[name] = t.numel() * t.element_size()
    return sizes


@contextmanager
def observe(target, depth, *, length):
    """Measure separate scored diagnostic requests in a single process."""
    import torch
    from vllm.v1.worker.gpu.async_utils import AsyncOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    times = defaultdict(list)
    copies = Counter()
    host = Counter()
    counts = []
    widths = []
    data = {}

    def timed(fn, name):
        @wraps(fn)
        def run(*args, **kwargs):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            result = fn(*args, **kwargs)
            b.record()
            times[name].append((a, b))
            if name == "target":
                widths.append(len(result))
            return result

        return run

    def host_read(fn, name):
        @wraps(fn)
        def run(t, *args, **kwargs):
            if not t.is_cuda:
                return fn(t, *args, **kwargs)
            start = perf_counter_ns()
            value = fn(t, *args, **kwargs)
            host[name + "_ns"] += perf_counter_ns() - start
            host[name + "_calls"] += 1
            copies[name] += t.element_size() * t.numel()
            return value

        return run

    init = AsyncOutput.__init__
    original = AsyncOutput.get_output

    def created(obj, *args, **kwargs):
        init(obj, *args, **kwargs)
        # A pipelined terminal lookahead may never be consumed by get_output.
        # Retain only the pinned count array and read it after the stream drains.
        counts.append(obj.num_sampled_tokens_np)
        copies.update(materialized_bytes(obj))

    def output(obj):
        start = perf_counter_ns()
        result = original(obj)
        host["get_output_ns"] += perf_counter_ns() - start
        host["copy_event_waits"] += 1
        return result

    # Hook the concrete draft type lazily once the runner becomes available.
    sample = GPUModelRunner.sample
    with ExitStack() as stack:
        patched = False

        def sampler(runner, *args, **kwargs):
            nonlocal patched
            if not patched:
                owner = runner.model_state
                stack.enter_context(
                    patch.object(
                        owner, "compute_sample_logits", timed(owner.compute_sample_logits, "vocabulary")
                    )
                )
                if depth:
                    draft = runner.speculator
                    stack.enter_context(patch.object(draft, "propose", timed(draft.propose, "draft")))
                patched = True
            return timed(sample, "sample")(runner, *args, **kwargs)

        stack.enter_context(patch.object(GPUModelRunner, "sample", sampler))
        stack.enter_context(
            patch.object(
                GPUModelRunner,
                "postprocess_sampled",
                timed(GPUModelRunner.postprocess_sampled, "postprocess"),
            )
        )
        stack.enter_context(patch.object(AsyncOutput, "__init__", created))
        stack.enter_context(patch.object(AsyncOutput, "get_output", output))
        stack.enter_context(patch.object(target, "forward", timed(target.forward, "target")))
        for key in ("item", "tolist", "cpu"):
            stack.enter_context(patch.object(torch.Tensor, key, host_read(getattr(torch.Tensor, key), key)))
        yield data
    torch.cuda.synchronize()
    steps = [int(a[0]) for a in counts]
    require(
        len(widths) == len(steps) and len(steps) > 2,
        f"Incomplete runner events {len(widths)} vs {len(steps)}",
    )
    require(times["vocabulary"] and times["sample"] and (not depth or times["draft"]), "Missing step cost")
    data.update(
        device_ms={key: [a.elapsed_time(b) for a, b in pairs] for key, pairs in times.items()},
        host=dict(host),
        copy_bytes=dict(copies),
        widths=widths,
        outputs=steps,
    )
    data["progress"] = committed_progress(data, depth, length)


def snapshot_bytes(depth, *, direct):
    """Logical GPU reads + writes for 32 layers. Exclude indices and GDP arithmetic."""
    require(type(depth) is int and depth in (1, 2), "Unsupported history depth")
    conv = 16896 * 2
    state = 24 * 64 * 128 * 4
    rows = depth + 1
    # Reading an accepted state and writing each candidate both use indexed copies.
    select = 2 * (state + 3 * conv)
    publish = 2 * (rows * state + (depth + 3) * conv)
    temporary = 0 if direct else 2 * ((depth + 3) * conv + rows * state)
    return 32 * (select + publish + temporary)


def slot_cost(depth, *, direct):
    """Replay only the real slot selection/publication with fixed replacement GDP results."""
    from types import SimpleNamespace

    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_graph import recurrent_one

    traffic = snapshot_bytes(depth, direct=direct)
    width = depth + 1
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        slots = torch.arange(1, width + 2, device="cuda")
        x = torch.empty(width, 1, device="cuda")
        layers = []
        for _ in range(32):
            conv = torch.zeros((width + 1, depth + 3, 16896), device="cuda", dtype=torch.bfloat16)
            memory = torch.zeros((width + 1, 24, 64, 128), device="cuda")
            past = (
                torch.arange(depth + 3, device="cuda", dtype=conv.dtype)[:, None]
                .expand_as(conv[0])
                .contiguous()
            )
            states = [torch.full_like(memory[0], i + 1) for i in range(width)]
            layers.append(((conv, memory), past, states))

        def one():
            values = []
            for pool, past, states in layers:

                def window(bank, prefix, x, history, state, *, publish=None, past=past, states=states):
                    if publish is not None:
                        for i, tensor in enumerate(states):
                            publish(i, tensor)
                    return (history, state), past, torch.stack(states) if publish is None else None

                bank = SimpleNamespace(ordered=SimpleNamespace(window=window), direct_mtp=direct)
                values.append(recurrent_one(bank, "", x, pool, slots))
            return values

        slots[-1].zero_()
        one()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            values = one()
        samples = {}
        for accepted in range(1, width + 1):
            slots[-1].fill_(accepted - 1)
            graph.replay()
            ok = []
            for (history, state), (_, past, states) in zip(values, layers, strict=True):
                ok.extend(
                    [
                        (history == past[accepted - 1 : accepted + 2]).all(),
                        (state == states[accepted - 1]).all(),
                    ]
                )
            require(torch.stack(ok).all().item(), "Wrong selected prefix")
            trials = []
            for _ in range(7):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(10):
                    graph.replay()
                end.record()
                end.synchronize()
                trials.append(start.elapsed_time(end) / 10)
            samples[str(accepted)] = trials
    stream.synchronize()
    return dict(logical_bytes=traffic, slot_ms=samples)


def committed_progress(trace, depth, length):
    """Stop counting at the first terminal window, including for pipelined lookahead."""
    steps = list(zip(trace["widths"], trace["outputs"], strict=True))
    require(length >= 4 and steps and steps[0][1] == 1, "Expected one prefill result")
    count = 1
    for index, (width, commit) in enumerate(steps[1:], 1):
        require(1 <= commit <= width <= depth + 1, "Invalid sampled count")
        count += commit
        if count >= length:
            require(len(steps) <= index + 2, "Unexpected extra windows")
            return opportunities(steps[: index + 1], depth)
    raise ValueError("Missing terminal window")


def position_progress(windows, prompt, outputs, depth):
    """Infer nonterminal commits from consecutive live target positions after chunked prefill."""
    require(windows and all(windows) and outputs > 2 and windows[0][0] == prompt, "Missing first decode")
    terminal = prompt + outputs - 1
    steps = [(prompt, 1)]
    for i, frame in enumerate(windows):
        first = frame[0]
        require(
            1 <= len(frame) <= depth + 1 and frame == list(range(first, first + len(frame))),
            "Wrong verification positions",
        )
        if first >= terminal:
            require(i + 1 == len(windows), "Multiple lookaheads")
            break
        end = windows[i + 1][0] if i + 1 < len(windows) else terminal
        require(1 <= end - first <= len(frame), "Invalid cursor advance")
        steps.append((len(frame), min(end, terminal) - first))
    require(sum(c for _, c in steps) == outputs, "Incomplete output coverage")
    return opportunities(steps, depth)
