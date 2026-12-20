"""Sequential MTP verification, replay and depth selection for CPU experiments."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

from vllm_cdna2.models.inkling2.draft_cpu import accepted_prefix
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5.mistral5_vocab import logits


@dataclass(frozen=True)
class Decision:
    accepted: int
    emitted: tuple
    bonus: bool


def verify(proposed, target):
    """Target has one extra token for full acceptance. Stop at the first divergence."""
    width = len(proposed)
    if width not in (1, 2, 3) or len(target) != width + 1:
        raise ValueError("A target window must include a bonus token")
    n = accepted_prefix(proposed, target[:-1], width=width)
    return Decision(n, (*proposed[:n], target[n]), n == width)


def sample_verify(proposed, target, proposal, generator):
    """Exact rejection sampling on normalized post-policy categorical probabilities."""
    width = len(proposed)
    if (
        width not in (1, 2, 3)
        or target.ndim != 2
        or proposal.ndim != 2
        or target.shape != (width + 1, proposal.shape[1])
        or len(proposal) != width
    ):
        raise ValueError("Mismatched sampling windows")
    p, q = target.double(), proposal.double()
    for probs in (p, q):
        if (
            not torch.isfinite(probs).all()
            or (probs < 0).any()
            or not torch.allclose(
                probs.sum(1), torch.ones(len(probs), dtype=torch.float64), atol=1e-7, rtol=1e-6
            )
        ):
            raise ValueError("Expected normalized probabilities")
    p = p / p.sum(1, keepdim=True)
    q = q / q.sum(1, keepdim=True)
    for i, token in enumerate(proposed):
        if not 0 <= token < p.size(1) or not q[i, token] > 0:
            raise ValueError("Impossible proposal")
        if torch.rand((), generator=generator, dtype=torch.float64) * q[i, token] >= p[i, token]:
            correction = (p[i] - q[i]).clamp_min(0)
            token = int(torch.multinomial(correction, 1, generator=generator))
            return Decision(i, (*proposed[:i], token), False)
    bonus = int(torch.multinomial(p[-1], 1, generator=generator))
    return Decision(width, (*proposed, bonus), True)


def summarize(rounds):
    """Separate acceptance from an emitted correction or bonus and from padding."""
    if not rounds:
        raise ValueError("Empty verification trace")
    attempts = [0] * 3
    hits = [0] * 3
    for width, n in rounds:
        if width not in (1, 2, 3) or not 0 <= n <= width:
            raise ValueError("Invalid acceptance count")
        for i in range(width):
            attempts[i] += 1
            hits[i] += int(n > i)
    accepted = sum(hits)
    return dict(
        rounds=len(rounds),
        proposed=sum(attempts),
        accepted=accepted,
        attempts=attempts,
        hits=hits,
        by_position=[h / a if a else None for h, a in zip(hits, attempts)],
        rate=accepted / sum(attempts),
        mean_accepted=accepted / len(rounds),
        full=sum(n == w for w, n in rounds) / len(rounds),
        emitted_per_round=1 + accepted / len(rounds),
    )


def depth_choice(conditional, verify_cost, step_cost):
    """Choose 0–3 drafts by expected emitted tokens per time unit, including target only."""
    if (
        len(conditional) != 3
        or len(verify_cost) != 4
        or len(step_cost) != 3
        or not all(0 <= p <= 1 for p in conditional)
        or not all(0 < c < float("inf") for c in (*verify_cost, *step_cost))
    ):
        raise ValueError("Invalid depth model")
    survival = expected = 1.0
    scores = [1 / verify_cost[0]]
    for i, chance in enumerate(conditional):
        survival *= chance
        expected += survival
        scores.append(expected / (verify_cost[i + 1] + sum(step_cost[: i + 1])))
    return max(range(4), key=scores.__getitem__), scores


def replay(tokens, hidden, prompt_length, w, cfg, *, depth=3, margin=None):
    """Replay a *greedy* target trajectory with one last-layer state per input token.

    tokens[i+1] must be the target argmax from hidden[i] after the prompt.
    A correct committed prefix uses target states for its draft KV rows, never
    cached hidden states from a rejected or provisionally accepted draft.
    """
    if (
        depth not in (1, 2, 3)
        or len(tokens) != len(hidden) + 1
        or not 1 <= prompt_length < len(hidden)
        or hidden.ndim != 2
        or hidden.size(1) != cfg["dim"]
        or len(hidden) > cfg["mtp"]["dsa"]["topk"]
        or (margin is not None and not 0 <= margin < float("inf"))
    ):
        raise ValueError("Invalid short greedy trace")
    from vllm_cdna2.models.mistral5.mistral5_vocab import greedy

    for i in range(prompt_length - 1, len(hidden)):
        if greedy(hidden[i : i + 1], w["output.weight"]) != tokens[i + 1]:
            raise ValueError(f"Target token mismatch at {i + 1}")
    committed, cache, events = 0, None, []
    token_index = prompt_length
    emitted = [tokens[token_index]]
    with ThreadPoolExecutor(max_workers=1) as pool:
        while token_index + 1 < len(hidden):
            while committed < token_index - 1:
                cache = draft.prepare(
                    tokens[committed + 1], hidden[committed : committed + 1], cache, w, cfg
                )[0]
                committed += 1
            state = tokens[token_index], hidden[token_index - 1 : token_index], cache
            proposed, gaps = [], []

            def score(h, matrix):
                row = logits(h, matrix)[0]
                pair = row.topk(2).values
                gaps.append(float(pair[0] - pair[1]))
                return int(row.argmax())

            for _ in range(min(depth, len(hidden) - token_index - 1)):
                _, state = draft.optimized_step(state, w, cfg, pool, head=score)
                proposed.append(state[0])
                if margin is not None and gaps[-1] < margin:
                    break
            target = tokens[token_index + 1 : token_index + len(proposed) + 2]
            decision = verify(proposed, target)
            events.append(
                dict(
                    position=token_index,
                    proposed=proposed,
                    margins=gaps,
                    target=target,
                    accepted=decision.accepted,
                    emitted=decision.emitted,
                    bonus=decision.bonus,
                )
            )
            token_index += len(decision.emitted)
            emitted.extend(decision.emitted)
    # A final singleton has no draft budget. Include it in the reconstructed
    # sequence without charging an extra proposal or verification round.
    emitted.extend(tokens[token_index + 1 :])
    if emitted != list(tokens[prompt_length:]):
        raise ValueError("Replay diverged from greedy target")
    rounds = [(len(e["proposed"]), e["accepted"]) for e in events]
    return dict(events=events, summary=summarize(rounds) if rounds else None, emitted=emitted)
