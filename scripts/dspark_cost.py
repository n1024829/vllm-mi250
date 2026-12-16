"""Break-even estimates for a single matched workload and concurrency at a time."""

import argparse
import math
from fractions import Fraction
from pathlib import Path

from cdna2.io import read, save, sha

HISTORICAL = "84543c224748353e1ca27f1fa09bcfd8aa88213d9d623f242cf002982625c908"
FIELDS = ("ttft_s", "decode_tps", "total_s", "peak_hbm_bytes", "throughput_tps")
WIDTHS = (1, 3, 5, 7)


def prefix_histogram(steps, positions):
    """Recover counts of exactly 0..7 accepts from prefix survival counts."""
    counts = [steps, *positions, 0]
    if (len(positions) != 7 or any(type(n) is not int for n in counts) or steps <= 0
            or counts != sorted(counts, reverse=True)):
        raise ValueError("Expected seven nested nonnegative position counts")
    return [a-b for a, b in zip(counts, counts[1:])]


def prefix_bounds(post, steps, positions, width):
    """At the *observed starts* only, assume the first k proposals are identical.

    Exactly the final round can lose output to the stop. Its acceptance count
    is unknown, but must be observed and at least the total loss. Shortening
    a block can absorb some or all of that loss. These are bounds on credit
    at the same starts, not on the number of rounds in a new generation.
    """
    hist = prefix_histogram(steps, positions)
    loss = steps + sum(positions) - post
    if type(post) is not int or loss < 0 or width not in WIDTHS or type(width) is not int:
        raise ValueError("Invalid delivery or width")
    untrimmed = steps + sum(positions[:width])
    delivered = [untrimmed - max(0, loss - max(0, accepts-width))
                 for accepts, n in enumerate(hist) if n and accepts >= loss]
    if not delivered:
        raise ValueError("No feasible final round")
    return min(delivered), max(delivered)


def adaptive_width(previous_accepts):
    """Start wide. Use three after a weak round, reopen at two accepts."""
    return 7 if previous_accepts is None or previous_accepts >= 2 else 3


def renewal(post, survival, policy):
    """Expected counts under i.i.d. draws, including the paid terminal round.

    The simulator knows the eventual number of post-first tokens. A policy
    can only see the previous (possibly censored) accepted count. There is
    one bonus on full acceptance and one correction otherwise, before trim.
    """
    if type(post) is not int or post < 0 or len(survival) != 7 or not all(
        type(p) in (float, int) and 0 <= p <= 1 for p in survival
    ) or list(survival) != sorted(survival, reverse=True):
        raise ValueError("Invalid remaining length or survival probabilities")
    adaptive = policy == "adaptive"
    if not adaptive and (type(policy) is not int or policy not in WIDTHS):
        raise ValueError("Unknown width policy")
    first = adaptive_width(None) if adaptive else policy
    # Flow through a finite acyclic chain. Each visit consumes at least one
    # token. Branching is by observable min(accepts, width), not future draws.
    states = [{} for _ in range(post + 1)]
    states[post][first] = 1.
    rounds = dict.fromkeys(WIDTHS, 0.)
    accepted = bonus = correction = lost = 0.
    for remaining in range(post, 0, -1):
        for k, mass in states[remaining].items():
            rounds[k] += mass
            tails = [1., *survival[:k], 0.]
            for a in range(k + 1):
                prob = mass * (tails[a] - tails[a+1])
                if not prob:
                    continue
                accepted += prob * a
                if a < remaining:
                    bonus += prob * (a == k)
                    correction += prob * (a != k)
                lost += prob * max(0, a + 1 - remaining)
                if remaining > a + 1:
                    target = states[remaining-a-1]
                    nxt = adaptive_width(a) if adaptive else k
                    target[nxt] = target.get(nxt, 0.) + prob
    return dict(rounds=sum(rounds.values()), rounds_by_width=rounds,
                accepted_before_trim=accepted, emitted_bonus=bonus,
                emitted_correction=correction, terminal_loss=lost)


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive measurement")
    return Fraction(str(value))


def crossover(extra, saving):
    """Integer output lengths satisfying extra <= (length - 1) * saving."""
    if saving == 0:
        return dict(outcome="tie" if extra == 0 else "always" if extra < 0 else "never",
                    first=1 if extra <= 0 else None)
    if saving < 0:
        if extra > 0:
            return dict(outcome="never", first=None)
        return dict(outcome="short_only", first=1, last=1 + math.floor(extra / saving))
    return dict(outcome="recover" if extra > 0 else "always",
                first=1 + max(0, math.ceil(extra / saving)))


def block_model(ordinary_s, step_s, accepted, remaining, extra=0):
    """One paid verification yields a correction/bonus plus up to seven accepts."""
    ratio = step_s / ordinary_s
    threshold = max(0, ratio - 1)
    out = dict(required_accepted_per_step=float(threshold),
               feasible=threshold <= 7, perfect_only=threshold == 7)
    if remaining is not None:
        # Charge a whole final step, even when only one more token fits.
        affordable = math.floor((remaining * ordinary_s - extra) / step_s)
        required = max(0, math.ceil(remaining / affordable) - 1) if affordable > 0 else None
        if remaining == 0:
            required = 0 if extra <= 0 else None
        out["finite_required_uniform_accepts"] = required if required is not None and required <= 7 else None
        out["finite_feasible"] = out["finite_required_uniform_accepts"] is not None
        if accepted is not None:
            if type(accepted) not in (float, int) or not 0 <= accepted <= 7:
                raise ValueError("Expected 0 to 7 accepts per step")
            width = 1 + Fraction(str(accepted))
            steps = math.ceil(remaining / width)
            out.update(estimated_steps=steps, unused_final_capacity=float(steps * width - remaining),
                       estimated_extra_total_s=float(extra + steps * step_s - remaining * ordinary_s))
    return out


def compare(pair):
    ordinary, draft = pair["none"], pair["dspark"]
    report = {k: pair[k] for k in ("workload", "concurrency", "mode")}
    length = pair.get("generated")
    if type(pair["concurrency"]) is not int or pair["concurrency"] < 1 or (
        length is not None and (type(length) is not int or length < 1)
    ):
        raise ValueError("Invalid concurrency or output length")
    report.update(generated=length, crossover=None, block=None)
    for key in FIELDS:
        a, b = ordinary.get(key), draft.get(key)
        if a is not None:
            positive(a)
        if b is not None:
            positive(b)
        comparable = None not in (a, b)
        report[key] = dict(none=a, dspark=b, difference=b-a if comparable else None,
                           dspark_over_none=b/a if comparable else None)
    if report["ttft_s"]["difference"] is not None:
        extra = positive(draft["ttft_s"]) - positive(ordinary["ttft_s"])
        if report["decode_tps"]["difference"] is not None:
            saving = 1/positive(ordinary["decode_tps"]) - 1/positive(draft["decode_tps"])
            report["crossover"] = crossover(extra, saving)
            if length is not None:
                report["linear_extra_total_s"] = float(extra - (length - 1) * saving)
    else:
        extra = None
    step = pair.get("draft_and_verify_s")
    if step is not None:
        report["step_basis"] = pair.get("step_basis", "supplied combined draft and verification cost")
        report["draft_and_verify_s"] = float(positive(step))
    if step is not None and ordinary.get("decode_tps") is not None:
        remaining = length - 1 if length is not None and extra is not None else None
        report["block"] = block_model(1/positive(ordinary["decode_tps"]), positive(step),
                                      pair.get("accepted_per_step"), remaining, extra or 0)
    if "accepted_per_step" in pair:
        rate = pair["accepted_per_step"]
        if type(rate) not in (float, int) or not 0 <= rate <= 7:
            raise ValueError("Invalid accepted tokens per step")
        report["accepted_per_step"] = rate
    if "engine" in pair:
        report.update(engine=pair["engine"], inputs=pair["inputs"], held_out=pair["held_out"],
                      lengths=pair["lengths"], frames=pair["frames"])
    return report


def historical(path):
    # This is a specific, local, independently rechecked eager export. Never mix builds/modes.
    if sha(path) != HISTORICAL:
        raise ValueError("Unrecognised historical comparison")
    record = read(path)["eager"]
    data = dict(workload="historical T 1024/128", mode="eager", concurrency=1,
                generated=record["output"])
    for arm in ("none", "dspark"):
        item = record[arm]
        data[arm] = dict(ttft_s=item["median_ttft_s"], decode_tps=item["median_decode_tps"],
                         total_s=item["median_total_s"], peak_hbm_bytes=item["peak_hbm_bytes"])
    data["accepted_per_step"] = record["dspark"]["accepted"] / record["dspark"]["steps"]
    return dict(source="historical matched eager", paired_median=record["paired_median"],
                results=[compare(data)])


def calculate(source, path):
    if source == "historical":
        return historical(path)
    if source == "measured":
        from scripts.dspark_pair import verify

        result = verify(path)
        if result["source"] != "device":
            raise ValueError("Synthetic receipts are not measurements")
        pairs = []
        for record in result["pairs"]:
            # An effective wall-clock step cost, including the final partial
            # block. Never infer an isolated kernel time or mix overlapping streams.
            item = dict(record)
            if item["concurrency"] == 1:
                elapsed = (item["generated"] - 1) / item["dspark"]["decode_tps"]
                item.update(draft_and_verify_s=elapsed / item["counters"]["steps"],
                            step_basis="estimated from serial decode wall time per verified step")
            pairs.append(item)
    elif source == "hypothetical":
        data = read(path)
        if data["source"] != source:
            raise ValueError("Hypothetical data must be explicitly labelled")
        pairs = data["pairs"]
    else:
        raise ValueError("Unknown data source")
    if not pairs:
        raise ValueError("No pairs")
    return dict(source=source, results=[compare(p) for p in pairs])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("historical", "hypothetical", "measured"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh result")
    save(args.output, calculate(args.source, args.input))
