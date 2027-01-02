"""Greedy MTP verification on frozen and streamed target states with independent draft feedback."""

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5 import mistral5_spec as spec
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5_flash.mi210 import _error

# At position p the first proposal attends to p pairs. Reserving a bonus
# caps width at positions - p - 1, so the last attention sees at most
# positions - 2 pairs. The final two teacher pairs only append KV.
MAX_DRAFT_ATTENTION = 8


def _check_window(start, positions, cfg):
    if not 1 <= start <= positions - 2 or positions > MAX_DRAFT_ATTENTION + 2 or cfg["mtp"]["depth"] != 3:
        raise ValueError("Expected a bounded Flash target history")


class Checks:
    """Capture CPU results, or compare the candidate without feeding it any reference outputs."""

    def __init__(self, reference=None):
        self.reference = reference
        self.values = {}
        self.peaks = {}

    def check(self, key, name, actual):
        label = f"{key}.{name}"
        if label in self.values or not torch.isfinite(actual).all():
            raise ValueError(f"Duplicate or nonfinite Flash output at {label}")
        if self.reference is None:
            self.values[label] = actual.cpu().contiguous().clone()
            return
        if label not in self.reference:
            raise ValueError(f"Missing Flash control at {label}")
        expected = self.reference[label]
        self.values[label] = None
        if name == "ids":
            if actual.dtype != expected.dtype or not torch.equal(actual.cpu(), expected):
                raise ValueError(f"Changed ordered draft route at {key}")
            return
        try:
            errors = _error(name, actual, expected)
        except ValueError as exc:
            raise ValueError(f"Flash verification at {key} failed, {exc}") from exc
        for metric, value in errors.items():
            field = f"{name}_{metric}"
            self.peaks[field] = max(self.peaks.get(field, 0.0), value)
        if name == "logits":
            token = int(actual.argmax())
            if token != int(expected.argmax()):
                raise ValueError(f"Changed greedy decision at {key}")
            delta = abs(float(actual[0].log_softmax(0)[token]) - float(expected[0].log_softmax(0)[token]))
            if not delta <= 0.1:
                raise ValueError(f"Selected log-probability mismatch at {key}")
            self.peaks["logprob"] = max(self.peaks.get("logprob", 0.0), delta)


def _extend(cache, end, tokens, hidden, weights, cfg, ops):
    """Append only committed target pairs. Speculative hidden rows never enter a rebuild."""
    begin = 0 if cache is None else len(cache)
    if not begin <= end <= len(hidden):
        raise ValueError("Invalid committed Flash prefix")
    for i in range(begin, end):
        cache = draft.prepare(tokens[i + 1], hidden[i : i + 1], cache, weights, cfg, ops=ops, cache_only=True)
    return cache


def _check_prefix(cache, clean, end):
    if end == 0 and cache is None:
        return
    if cache is None or len(cache) != end or not torch.equal(cache, clean[:end]):
        raise ValueError(f"Stale draft cache after rollback at row {end}")


def _propose(tokens, hidden, position, depth, width, cache, weights, cfg, ops, head, checks):
    token, h = tokens[position], hidden[position - 1 : position]
    proposals = []
    for slot in range(width):
        key = f"draft.{depth}.{position}.{slot}"
        step = draft.prepare(token, h, cache, weights, cfg, ops=ops)
        checks.check(key, "ids", step[-1])
        scores, h, cache = draft.finish(step, weights, cfg, head=head, ops=ops)
        if len(cache) != position + slot or any(
            t.device != hidden.device for t in (h, cache, scores, step[-1])
        ):
            raise ValueError(f"Wrong Flash state at {key}")
        checks.check(key, "kv", cache)
        checks.check(key, "hidden", h)
        checks.check(key, "logits", scores)
        token = int(scores.argmax())
        proposals.append(token)
    return proposals, cache


def _rounds(tokens, hidden, start, weights, cfg, depth, ops, head, clean, checks):
    position = start
    emitted = tokens[: start + 1]
    cache = _extend(None, position - 1, emitted, hidden, weights, cfg, ops)
    rounds, fallbacks = [], 0
    while position + 1 < len(hidden):
        _check_prefix(cache, clean, position - 1)
        width = min(depth, len(hidden) - position - 1)
        proposals, cache = _propose(
            tokens, hidden, position, depth, width, cache, weights, cfg, ops, head, checks
        )
        decision = spec.verify(proposals, tokens[position + 1 : position + width + 2])
        rounds.append((width, decision.accepted))
        emitted.extend(decision.emitted)
        # Only the first new KV row used a real target pair. Drop even accepted
        # provisional pairs and replace their hidden inputs with target rows.
        cache = cache[:position].clone()
        _check_prefix(cache, clean, position)
        position += len(decision.emitted)
        if emitted != tokens[: position + 1]:
            raise ValueError("Flash correction or bonus differs from target-only output")
        if not decision.bonus:
            # Exercise stopping speculation altogether on every rejected branch.
            fallback = emitted + tokens[len(emitted) :]
            recovered = _extend(cache, len(hidden), fallback, hidden, weights, cfg, ops)
            _check_prefix(recovered, clean, len(hidden))
            fallbacks += 1
        cache = _extend(cache, position - 1, emitted, hidden, weights, cfg, ops)
        _check_prefix(cache, clean, position - 1)
    tail = len(hidden) - position
    emitted.extend(tokens[position + 1 :])
    if not rounds or tail not in (0, 1) or emitted != tokens:
        raise ValueError("Incomplete Flash verification")
    _check_prefix(_extend(cache, len(hidden), emitted, hidden, weights, cfg, ops), clean, len(hidden))
    return _summary(rounds, depth, tail, fallbacks, len(hidden))


def _summary(rounds, depth, tail, fallbacks, committed):
    return dict(
        rounds=rounds,
        summary=spec.summarize(rounds),
        eligible=[sum(i < width and i <= accepted for width, accepted in rounds) for i in range(depth)],
        target_only_tail=tail,
        fallbacks=fallbacks,
        committed=committed,
    )


def verify(trace, hidden, weights, cfg, checks, *, ops=cpu):
    """Score the target-only continuation, then verify all draft depths against those decisions."""
    start = len(trace["prompt_ids"])
    _check_window(start, len(hidden), cfg)
    head = vocab.logits if ops is cpu else ops.logits
    hidden = hidden.to(weights["output.weight"].device)
    tokens = list(trace["prompt_ids"])
    peak = 0.0
    for i in range(start - 1, len(hidden)):
        scores = head(hidden[i : i + 1], weights["output.weight"])
        checks.check(f"target.{i}", "logits", scores)
        token = int(scores.argmax())
        delta = abs(float(scores[0].log_softmax(0)[token]) - trace["rows"][i]["reference"])
        if scores.device != hidden.device or not delta <= 0.1 or token != trace["tokens"][i + 1]:
            raise ValueError(f"Target-only decision mismatch at position {i}")
        peak = max(peak, delta)
        tokens.append(token)
    if tokens != trace["tokens"]:
        raise ValueError("Incomplete target-only sequence")
    clean = _extend(None, len(hidden), tokens, hidden, weights, cfg, ops)
    checks.check("teacher", "kv", clean)
    results = {}
    for d in (1, 2, 3):
        results[str(d)] = _rounds(tokens, hidden, start, weights, cfg, d, ops, head, clean, checks)
        if ops is not cpu:
            print(f"Flash depth {d}, verified rounds {results[str(d)]['rounds']}", flush=True)
    if checks.reference is not None and checks.values.keys() != checks.reference.keys():
        raise ValueError("Unused Flash controls")
    return dict(depths=results, decisions=len(tokens) - start, target_logprob_error=peak, peaks=checks.peaks)


class LiveDraft:
    """Follow a single greedy target stream at three depths. Never speculate into target state."""

    def __init__(self, prompt, positions, weights, cfg, checks, *, ops=cpu):
        _check_window(len(prompt), positions, cfg)
        self.start = len(prompt)
        self.tokens = list(prompt)
        self.positions = positions
        self.weights, self.cfg, self.checks, self.ops = weights, cfg, checks, ops
        self.rows = []
        self.pending = {}
        self.cache = {d: None for d in (1, 2, 3)}
        self.windows = {d: [] for d in self.cache}
        self.fallbacks = {d: [] for d in self.cache}
        self.tail = dict.fromkeys(self.cache, 0)
        self.clean = None

    def observe(self, h, scores):
        """Consume one actual target row and issue proposals before the next target call."""
        pos = len(self.rows) + 1
        if pos > self.positions or (scores is None) != (pos < self.start):
            raise ValueError("Misaligned live Flash decision")
        if scores is not None:
            self.checks.check(f"target.{pos - 1}", "logits", scores)
            self.tokens.append(int(scores.argmax()))
        self.rows.append(h.clone())
        hidden = torch.cat(self.rows)
        args = self.tokens, hidden, self.weights, self.cfg, self.ops
        self.clean = _extend(self.clean, pos, *args)
        if pos < self.start:
            return
        for depth in self.cache:
            if depth in self.pending:
                begin, proposals = self.pending[depth]
                slot = pos - begin - 1
                if slot < len(proposals) and proposals[slot] == self.tokens[-1]:
                    continue
                # A mismatch commits the correction immediately. Otherwise this is the bonus.
                self.windows[depth].append((begin, proposals, slot))
                del self.pending[depth]
                if slot < len(proposals):
                    self.fallbacks[depth].append(self.cache[depth].clone())
            elif pos > self.start:
                self.tail[depth] += 1
            cache = _extend(self.cache[depth], pos - 1, *args)
            _check_prefix(cache, self.clean, pos - 1)
            width = min(depth, self.positions - pos - 1)
            if width > 0:
                head = vocab.logits if self.ops is cpu else self.ops.logits
                proposals, trial = _propose(
                    self.tokens,
                    hidden,
                    pos,
                    depth,
                    width,
                    cache,
                    self.weights,
                    self.cfg,
                    self.ops,
                    head,
                    self.checks,
                )
                self.pending[depth] = pos, proposals
                # Only the first pair has a target hidden row. Discard provisional KV.
                cache = trial[:pos].clone()
                _check_prefix(cache, self.clean, pos)
            self.cache[depth] = cache

    def finish(self, tokens):
        if len(self.rows) != self.positions or self.pending or self.tokens != tokens:
            raise ValueError("Incomplete streamed Flash verification")
        hidden = torch.cat(self.rows)
        args = tokens, hidden, self.weights, self.cfg, self.ops
        clean = _extend(None, self.positions, *args)
        _check_prefix(self.clean, clean, self.positions)
        self.checks.check("teacher", "kv", clean)
        results = {}
        for depth, cache in self.cache.items():
            for prefix in [cache, *self.fallbacks[depth]]:
                _check_prefix(_extend(prefix, self.positions, *args), clean, self.positions)
            emitted = tokens[: self.start + 1]
            rounds = []
            for begin, proposals, accepted in self.windows[depth]:
                decision = spec.verify(proposals, tokens[begin + 1 : begin + len(proposals) + 2])
                if begin != len(emitted) - 1 or decision.accepted != accepted:
                    raise ValueError("Changed live acceptance or bonus")
                emitted.extend(decision.emitted)
                rounds.append((len(proposals), accepted))
            tail = self.tail[depth]
            if tail not in (0, 1) or emitted + tokens[len(tokens) - tail :] != tokens:
                raise ValueError("Changed live emitted tokens")
            results[str(depth)] = _summary(rounds, depth, tail, len(self.fallbacks[depth]), self.positions)
        if self.checks.reference is not None and self.checks.values.keys() != self.checks.reference.keys():
            raise ValueError("Unused Flash controls")
        return results
