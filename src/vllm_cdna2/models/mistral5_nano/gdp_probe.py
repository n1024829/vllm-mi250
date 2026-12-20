"""Weight-free ordered delta checks. Device execution requires explicit --device."""

import argparse
from pathlib import Path

import torch

from vllm_cdna2.io import save
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu


def fixture():
    # Unit keys with pairwise inner products 7/8, 7/8, 3/4. All updates
    # are exactly representable. Later errors must read the updated state.
    state = torch.zeros(24, 64, 128)
    state[0, 0, 0], state[0, 0, 1], state[0, 1, 2] = 1.0, 0.5, -0.25
    q = torch.zeros(24, 128, dtype=cpu.BF)
    q[0, 0] = 1
    k = torch.zeros(24, 3, 128, dtype=cpu.BF)
    k[0, :, :16] = 0.25
    k[0, 1, 0] = k[0, 2, 1] = -0.25
    v = torch.zeros(24, 3, 64, dtype=cpu.BF)
    v[0, :, :2] = torch.tensor([[1.0, 0.5], [0.0, -0.5], [-1.0, 0.0]])
    beta = torch.zeros(24, 3)
    beta[0] = 0.5
    return state, q, k, v, beta, torch.zeros(24)


def difference(a, b):
    """Report first and worst bit differences separately, including signed zeros."""
    a, b = a.cpu().contiguous(), b.cpu().contiguous()
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype not in (torch.float32, cpu.BF):
        raise ValueError("Incompatible stage tensors")
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Non-finite stage")
    a, b = a.flatten(), b.flatten()
    dtype = torch.int16 if a.dtype == cpu.BF else torch.int32
    changed = a.view(dtype) != b.view(dtype)
    count = int(changed.sum())
    if not count:
        return dict(unequal=0, max_abs=0.0)
    delta = (a.double() - b.double()).abs()
    first = int(changed.nonzero()[0, 0])
    worst = int(delta.argmax()) if delta.max() else first

    def pair(i):
        return dict(flat_index=i, control=float(a[i]), observed=float(b[i]))

    return dict(unequal=count, max_abs=float(delta[worst]), first=pair(first), worst=pair(worst))


def step(state, q, k, v, beta, log_decay):
    if not state.is_cuda:
        return cpu.gdp_step(state, q, k, v, beta, log_decay)
    from vllm_cdna2.models.mistral5.mistral5_launch import recurrent

    states = torch.full_like(state[None], float("nan"))
    out = torch.full_like(v[None, :, 0, :], float("nan"), memory_format=torch.contiguous_format)
    recurrent(q[None], k[None], v[None], beta[None], log_decay[None], state, states, out)
    return out[0], states[0]


def prefixes(state, q, k, v, beta, log_decay):
    before = state.clone()
    results = {}
    for n in range(4):
        masked = beta.clone()
        masked[:, n:] = 0
        output, memory = step(state, q, k, v, masked, log_decay)
        results[f"memory{n}"] = memory
        if n == 3:
            results["readout"] = output
    if not torch.equal(before, state):
        raise ValueError("Mutated initial state")
    return results


def device_info():
    from vllm_cdna2.models.mistral5_nano.nano_study import check_triton

    if (
        not torch.version.hip
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a"
    ):
        raise ValueError("Expected one visible ROCm gfx90a device")
    return dict(arch="gfx90a", torch=torch.__version__, **check_triton())


def check(device=False):
    report = dict(diagnostic_only=True, device_execution=device, torch=torch.__version__)
    if device:
        report.update(device_info())
    inputs = fixture()
    ref = prefixes(*inputs)
    expected = torch.zeros_like(inputs[0])
    expected[0, 0, :16] = torch.tensor([7609, 5959] + [-887] * 14) / 8192
    expected[0, 1, :16] = torch.tensor([2701, -397, -4195] + [-99] * 13) / 16384
    if not torch.equal(ref["memory3"], expected):
        raise ValueError("Incorrect final CPU state")
    for n, (a, b) in enumerate(((1, 0), (69 / 64, 9 / 128), (1123 / 1024, 319 / 2048))):
        if ref[f"memory{n}"][0, :2, 0].tolist() != [a, b]:
            raise ValueError("Incorrect intermediate CPU state")
    report["exact_cpu"] = True
    if device:
        actual = prefixes(*(x.cuda() for x in inputs))
        report["exact_fixture"] = {k: difference(v, actual[k]) for k, v in ref.items()}
        # A separate, non-exact exp(-0.5) diagnostic, with all updates masked.
        state, q, k, v, beta, decay = inputs
        decaying = state, q, k, v, beta.zero_(), decay.fill_(-0.5)
        report["decay_only"] = difference(step(*decaying)[1], step(*(x.cuda() for x in decaying))[1])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output")
    torch.set_num_threads(1)
    result = check(args.device)
    save(args.out, result)
    if any(v["unequal"] for k, v in result.get("exact_fixture", {}).items() if k.startswith("memory")):
        raise SystemExit("Unexpected device state on exact ordered fixture")
