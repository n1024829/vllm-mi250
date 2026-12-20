"""Short CPU diagnostics for cancellation in the real Ergo DSpark draft."""

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from vllm_cdna2.io import read, save
from vllm_cdna2.models.ergo import ergo_dspark_cpu as draft
from vllm_cdna2.models.ergo.ergo_dspark import configuration
from vllm_cdna2.models.ergo.ergo_dspark_cpu_pin import pinned
from vllm_cdna2.models.inkling2.cpu_drafts import verify
from vllm_cdna2.runtime import source_dir


def _pair(c):
    """Split a constant once. All operations on input data below use FP32."""
    high = torch.tensor(c, dtype=torch.float32)
    return high, torch.tensor(c - high.item(), dtype=torch.float32)


def _two_sum(a, b):
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


def _add(x, y):
    s, error = _two_sum(x[0], y[0])
    return _two_sum(s, error + (x[1] + y[1]))


def _split(x):
    # Dekker split for a 24-bit binary significand. The fixture is far from overflow.
    t = 4097 * x
    a = t - (t - x)
    return a, x - a


def _multiply(x, y):
    a, b = x[0], y[0]
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    e = (((ah * bh - p) + ah * bl) + al * bh) + al * bl
    return _two_sum(p, e + (a * y[1] + b * x[1]))


def _sum(hi, lo):
    """Pairwise reduction retaining the rounding residual of each addition."""
    while hi.shape[-1] > 1:
        if hi.shape[-1] % 2:
            hi, lo = F.pad(hi, (0, 1)), F.pad(lo, (0, 1))
        hi, lo = _add((hi[..., ::2], lo[..., ::2]), (hi[..., 1::2], lo[..., 1::2]))
    return hi, lo


def _exp(x):
    """exp(x) for max-shifted scores, via base-2 range reduction and a short polynomial."""
    # Arguments below -87 have negligible mass for the observed value scales.
    hi, lo = x
    active = hi >= -87
    hi = torch.where(active, hi, 0.0)
    n = (hi / math.log(2)).round()
    reduced = _add((hi, lo), _multiply((-n, 0.0), _pair(math.log(2))))
    # On [-ln(2)/2, ln(2)/2], the degree-12 Taylor remainder is below 3e-16.
    p = _pair(1 / math.factorial(12))
    for k in reversed(range(12)):
        p = _add(_pair(1 / math.factorial(k)), _multiply(p, reduced))
    scale = torch.where(active, torch.ldexp(torch.ones_like(n), n.int()), 0.0)
    return p[0] * scale, p[1] * scale


def compensated(q, k, v, window):
    """FP32 pairs throughout masked attention, rounded once at the output.

    Inputs are BF16 and each unscaled query-key product is exact in FP32 at
    the exponents seen here. Evaluate one query at a time to bound scratch.
    """
    if (
        any(t.dtype != torch.bfloat16 or t.device.type != "cpu" for t in (q, k, v))
        or k.shape != v.shape
        or len(q) > len(k)
        or q.size(1) % k.size(1)
        or q.size(2) != k.size(2)
        or window <= 0
    ):
        raise ValueError("Require compatible CPU BF16 attention operands")
    heads, width = q.shape[1:]
    group = torch.arange(heads) // (heads // k.size(1))
    scale = _pair(width**-0.5)
    positions = torch.arange(len(k))
    outputs = []
    for i, row in enumerate(q.float()):
        delta = len(k) - len(q) + i - positions
        visible = (delta >= 0) & (delta < window)
        chunks = []
        # Limit each 3D temporary to about 4 MiB on the real short fixtures.
        block = max(1, (1 << 20) // (width * len(k)))
        for queries, idx in zip(row.split(block), group.split(block), strict=True):
            keys = k[:, idx].transpose(0, 1).float()
            values = v[:, idx].permute(1, 2, 0).float()
            products = queries[:, None, :] * keys
            dot = _sum(products, torch.zeros_like(products))
            # Center unscaled scores first. Scaling each absolute score before
            # subtracting the largest one would introduce two rounding errors.
            hi, lo = dot[0].mT, dot[1].mT
            largest = hi.masked_fill(~visible, -torch.inf).amax(-1, keepdim=True)
            residual = lo.masked_fill(~visible | (hi != largest), -torch.inf).amax(-1, keepdim=True)
            peak = (-largest, -residual)
            shift = _multiply(_add((hi, lo), peak), scale)
            weights = _exp((shift[0].masked_fill(~visible, -torch.inf), shift[1]))
            den = _sum(*weights)
            num = _sum(*_multiply(weights, (values, 0.0)))
            estimate = num[0] / den[0]
            rem = _add(num, _multiply((-estimate, 0.0), den))
            chunks.append((estimate + (rem[0] + rem[1]) / den[0]).squeeze(-1))
        outputs.append(torch.cat(chunks))
    return torch.stack(outputs)


def discrepancy(actual, expected):
    a, b = actual.double(), expected.double()
    if a.shape != b.shape or not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError("Invalid comparison")
    gap = (a - b).abs()
    return dict(
        max_abs=gap.max().item(),
        outside=int((gap > (5e-5 + 5e-5 * b.abs())).sum()),
        fp32_changes=int((actual.float() != expected.float()).sum()),
        bf16_changes=int((actual.bfloat16() != expected.bfloat16()).sum()),
    )


def screen(q, k, v, window, *, use_cropped):
    """The independent reference crops K/V per row before calling FP64 SDPA."""
    n, heads, width = q.shape
    length, repeat = len(k), heads // k.size(1)
    x = q.float().transpose(0, 1)
    key, value = [t.float().transpose(0, 1).repeat_interleave(repeat, 0) for t in (k, v)]
    bounds = range(length - n + 1, length + 1)
    ref = torch.cat(
        [
            F.scaled_dot_product_attention(
                x[:, i : i + 1].double(),
                key[:, max(0, j - window) : j].double(),
                value[:, max(0, j - window) : j].double(),
            )
            for i, j in enumerate(bounds)
        ],
        1,
    )
    positions = torch.arange(length)
    delta = positions[-n:, None] - positions[None, :]
    exclude = (delta < 0) | (delta >= window)
    scores = ((x @ key.mT) * width**-0.5).masked_fill(exclude, -torch.inf)
    exact = ((x.double() @ key.double().mT) * width**-0.5).masked_fill(exclude, -torch.inf)
    masked64 = exact.softmax(-1) @ value.double()
    torch.testing.assert_close(masked64, ref, atol=1e-10, rtol=1e-10)
    candidate = compensated(q, k, v, window).transpose(0, 1)
    # Hold the operands fixed. Restore only the indicated stage to FP32.
    weights = exact.softmax(-1)
    stats = dict(
        elements=ref.numel(),
        fp64_max_abs=(masked64 - ref).abs().max().item(),
        compensated=discrepancy(candidate, ref),
        uncorrected=discrepancy(scores.softmax(-1) @ value, ref),
        qk_only=discrepancy(scores.double().softmax(-1) @ value.double(), ref),
        softmax_only=discrepancy(exact.float().softmax(-1).double() @ value.double(), ref),
        weighted_sum_only=discrepancy(weights.float() @ value, ref),
    )
    # Both paths retain the original FP32 attention output and BF16 store boundary.
    y = ref.float() if use_cropped else candidate
    return y.transpose(0, 1).reshape(n, -1).bfloat16(), stats


def audit_baseline(q, k, v, window, *, use_cropped):
    """Run the historical implementation unchanged, then assess the remedy on the same Q/K/V."""
    y, original = draft.attention(q, k, v, window, use_cropped=use_cropped)
    _, fixed = screen(q, k, v, window, use_cropped=False)
    return y, dict(**original, fixed_inputs=fixed)


def _magnitude(x):
    return dict(max_abs=x.abs().max().item(), rms=x.double().square().mean().sqrt().item())


def _case(c, get, heads, stock_sample, seed, anchor, length):
    taps, query_ids, embeddings, readout = draft.target_fixture(c, anchor, seed, length)
    previous = torch.tensor([anchor, c["vocab_size"] - 1])
    histories = {}
    results = {}
    for name, fn, cropped in (
        ("explicit", audit_baseline, False),
        ("cropped", audit_baseline, True),
        ("compensated", screen, False),
        ("reference", screen, True),
    ):
        magnitudes = []

        def observe(i, **states):
            # Verify the largest MLP value with an FP64 dot over saved BF16 inputs.
            mlp = states["mlp"]
            token, col = divmod(int(mlp.abs().argmax()), mlp.size(1))
            weight = get(f"layers.{i}.mlp.down_proj.weight")[col]
            dot = states["activated"][token].double() @ weight.double()
            witness = dict(
                token=token,
                channel=col,
                fp64=dot.item(),
                actual=mlp[token, col].item(),
                rounded_match=bool(dot.bfloat16() == mlp[token, col]),
            )
            magnitudes.append(
                dict(layer=i, peak_mlp_witness=witness, **{key: _magnitude(x) for key, x in states.items()})
            )

        hidden, layers = draft.backbone(
            c,
            get,
            taps,
            embeddings,
            attend=fn,
            use_cropped=cropped,
            observe=observe if name == "compensated" else None,
        )
        base = readout(hidden)
        args = (hidden.repeat(2, 1, 1), base.repeat(2, 1, 1), previous, *heads)
        ids, confidence = draft.sample(*args)
        stock_ids, stock_probs = stock_sample(*args)
        torch.testing.assert_close(ids, stock_ids, rtol=0, atol=0)
        torch.testing.assert_close(confidence, stock_probs, rtol=0, atol=2e-6)
        histories[name] = (hidden, ids, confidence)
        data = dict(
            layers=layers,
            proposals=ids.tolist(),
            confidence=confidence.tolist(),
            stock_chain_matches=ids.numel(),
            stock_confidence_gap=(confidence - stock_probs).abs().max().item(),
        )
        if magnitudes:
            data.update(magnitudes=magnitudes, final_norm=_magnitude(hidden))
        if fn is audit_baseline:
            data.update(outside=sum(row["attention"]["fp32_outside_tolerance"] for row in layers))
            checks = [row["attention"]["fixed_inputs"]["compensated"] for row in layers]
        else:
            data.update(outside=sum(row["attention"]["compensated"]["outside"] for row in layers))
            checks = [row["attention"]["compensated"] for row in layers]
        data["compensated_outside"] = sum(check["outside"] for check in checks)
        data["compensated_fp32_changes"] = sum(check["fp32_changes"] for check in checks)
        results[name] = data

    def compare(a, b):
        x, ids, p = histories[a]
        y, target, prob = histories[b]
        return dict(
            changed_hidden=int((x != y).sum()),
            hidden_max_abs=(x - y).float().abs().max().item(),
            changed_ids=int((ids != target).sum()),
            confidence_max_abs=(p - prob).abs().max().item(),
        )

    baseline = compare("explicit", "cropped")
    corrected = compare("compensated", "reference")
    return dict(
        seed=seed,
        query_ids=query_ids,
        previous=previous.tolist(),
        length=length,
        paths=results,
        baseline=baseline,
        corrected=corrected,
        explicit_vs_reference=compare("explicit", "reference"),
        cropped_vs_reference=compare("cropped", "reference"),
        matched=not any(corrected.values()) and not any(p["compensated_outside"] for p in results.values()),
        exact_fp32=not any(p["compensated_fp32_changes"] for p in results.values()),
    )


@torch.inference_mode()
def run(directory, source):
    policy = configuration(draft.LOCK)
    files = verify("ergo", directory)
    c = draft.LOCK["config"]
    if read(directory / "config.json") != c or "attention_value_scale" in c["dflash_config"]:
        raise ValueError("Review the draft config and V scaling")
    contract, compare = pinned(source, c)
    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as file:
        draft.validate_layout(file, c)
        used = set()

        def get(name):
            used.add(name)
            return file.get_tensor(name)

        heads = [
            get(key)
            for key in (
                "markov_head.markov_w1.weight",
                "markov_head.markov_w2.weight",
                "confidence_head.proj.weight",
                "confidence_head.proj.bias",
            )
        ]
        # Inspect fixed slices separately from the tensor consumption check.
        scale = {
            key: _magnitude(file.get_tensor(key)[:64]) for key in file.keys() if key.startswith("layers.")
        }
        cases = []
        for seed, anchor, length in [(1406, 37, 5), (24039, 170061, 11)]:
            case = _case(c, get, heads, compare, seed, anchor, length)
            cases.append(case)
            print(
                seed,
                {name: row["outside"] for name, row in case["paths"].items()},
                case["baseline"],
                case["corrected"],
                flush=True,
            )
        if used != set(file.keys()):
            raise ValueError("Unused draft tensor")
    return dict(
        **policy,
        files=files["files"],
        contract=contract,
        device="cpu",
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        synthetic_target=True,
        qualified=False,
        acceptance_measured=False,
        consumed=len(used),
        fp32_atol=5e-5,
        fp32_rtol=5e-5,
        weight_first_64_rows=scale,
        cases=cases,
        corrected_matches=all(case["matched"] for case in cases),
        corrected_exact_fp32=all(case["exact_fp32"] for case in cases),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", type=Path, default=source_dir())
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a fresh report path")
    torch.set_num_threads(3)
    report = run(args.directory, args.source)
    save(args.output, report)
    if not report["corrected_matches"]:
        raise SystemExit("Compensated CPU arithmetic diverged. Inspect the report.")
