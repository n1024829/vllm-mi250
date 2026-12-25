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
def observe(target, depth):
    """Measure separate scored diagnostic requests in a single process."""
    import torch
    from vllm.v1.worker.gpu.async_utils import AsyncOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    times = defaultdict(list)
    copies = Counter()
    host = Counter()
    steps = []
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

    original = AsyncOutput.get_output

    def output(obj):
        start = perf_counter_ns()
        result = original(obj)
        host["get_output_ns"] += perf_counter_ns() - start
        host["copy_event_waits"] += 1
        copies.update(materialized_bytes(obj))
        steps.append(int(obj.num_sampled_tokens_np[0]))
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
        stack.enter_context(patch.object(AsyncOutput, "get_output", output))
        stack.enter_context(patch.object(target, "forward", timed(target.forward, "target")))
        for key in ("item", "tolist"):
            stack.enter_context(patch.object(torch.Tensor, key, host_read(getattr(torch.Tensor, key), key)))
        yield data
    torch.cuda.synchronize()
    require(len(widths) == len(steps) and len(steps) > 2, "Incomplete runner events")
    require(times["vocabulary"] and times["sample"] and (not depth or times["draft"]), "Missing step cost")
    data.update(
        device_ms={key: [a.elapsed_time(b) for a, b in pairs] for key, pairs in times.items()},
        host=dict(host),
        copy_bytes=dict(copies),
        widths=widths,
        outputs=steps,
        progress=opportunities(list(zip(widths, steps, strict=True)), depth),
    )
