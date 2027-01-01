"""Record successful stock draft calls, separately from target FULL metrics."""

import os
import re
from pathlib import Path

from vllm_cdna2.io import canonical, read, rows, save, sha
from vllm_cdna2.models.inkling2_mini.mini_profiles import ALLOWED_TP


def mark(directory, start_id, phase):
    """Atomic controller-to-worker marker. No worker clocks or GPU reads."""
    save(directory / "draft-phase.json", dict(start_id=start_id, phase=phase))


def worker_evidence(worker, directory):
    """Return this worker's single-writer evidence directory, rank and TP size.

    TP1 keeps the historical root paths. TP2/TP4 write only under rank-{rank}/
    and fail closed if the process rank cannot be established.
    """
    spec = getattr(worker, "speculative_config", None)
    tp = getattr(getattr(spec, "target_parallel_config", None), "tensor_parallel_size", 1)
    directory = Path(directory)
    if type(tp) is not int or tp not in ALLOWED_TP:
        raise ValueError("Mini DSpark evidence supports TP1, TP2 or TP4")
    if tp == 1:
        return directory, None, tp
    try:
        from vllm.distributed import get_tensor_model_parallel_rank
    except Exception as exc:
        raise ValueError("Missing tensor-parallel rank for Mini DSpark evidence") from exc
    try:
        rank = get_tensor_model_parallel_rank()
    except Exception as exc:
        raise ValueError("Cannot establish tensor-parallel rank for Mini DSpark evidence") from exc
    if type(rank) is not int or not 0 <= rank < tp:
        raise ValueError("Invalid tensor-parallel rank for Mini DSpark evidence")
    path = directory / f"rank-{rank}"
    path.mkdir(parents=True, exist_ok=True)
    return path, rank, tp


ROOT_WORKER_FILES = (
    "draft-calls.jsonl",
    "draft-worker.jsonl",
    "draft-execution.json",
    "draft.json",
    "joint.json",
    "snapshot.json",
    "draft-checkpoint.json",
    "verifier-routes.jsonl",
)


def worker_directories(directory, tp=None):
    """Validate and return the stream directories for TP1 or per-rank evidence.

    TP1 stays at the evidence root and must not contain rank directories.
    TP2/TP4 keep every worker stream under rank-{rank}/ and never mix TP1 files
    at the root. When ``tp`` is omitted, infer it from complete rank dirs.
    """
    directory = Path(directory)
    rank_dirs = {}
    if directory.is_dir():
        for path in directory.iterdir():
            match = re.fullmatch(r"rank-([0-9]+)", path.name)
            if path.is_dir() and match:
                rank = int(match.group(1))
                if rank in rank_dirs or str(rank) != match.group(1):
                    raise ValueError("Malformed per-rank DSpark evidence directory")
                rank_dirs[rank] = path
    if tp is None:
        if not rank_dirs:
            return [directory]
        ranks = sorted(rank_dirs)
        if ranks != list(range(len(ranks))):
            raise ValueError("Incomplete per-rank DSpark evidence")
        tp = len(ranks)
    if type(tp) is not int or tp not in ALLOWED_TP:
        raise ValueError("Mini DSpark evidence supports TP1, TP2 or TP4")
    if tp == 1:
        if rank_dirs:
            raise ValueError("Unexpected per-rank evidence for TP1")
        return [directory]
    if sorted(rank_dirs) != list(range(tp)):
        raise ValueError("Incomplete per-rank DSpark evidence")
    for name in ROOT_WORKER_FILES:
        if (directory / name).exists():
            raise ValueError("Mixed TP1 and per-rank DSpark evidence")
    return [rank_dirs[rank] for rank in range(tp)]


def classify(call, mode, width):
    """Keep pure prefill separate, including a prompt chunk exactly width tokens long."""
    n, sizes, prefill = call["num_reqs"], call["scheduled"], call["is_prefilling"]
    drafts = call["draft_tokens"]
    if not (
        n > 0
        and len(sizes) == len(prefill) == n
        and min(sizes) > 0
        and sum(sizes) == call["width"] <= call["padded"]
        and any(prefill) == call["has_prefill"]
        and 0 <= drafts <= n * (width - 1)
        and call["execution"] in ("eager", "decode-graph")
    ):
        raise ValueError("Invalid DSpark proposal geometry or missing execution")
    if call["phase"] == "startup":
        return "startup"
    # A one-token prefix extension may run as decode in the pinned planner.
    # Never hide an eligible fallback under the pure-prefill exception.
    if all(prefill) and drafts == 0 and not call["decode_graph_eligible"]:
        return "prefill"
    if call["execution"] != mode:
        raise ValueError(f"Unexpected DSpark execution in {call['phase']} at call {call['seq']}")
    if any(prefill):
        return "mixed"
    if sizes != [width] * n or drafts != (width - 1) * n or not call["decode_graph_eligible"]:
        raise ValueError("Incomplete DSpark verification block")
    return "serial" if n == 1 else "batched"


def _verify_calls_dir(directory, marker, start_id, mode, blocks, warmups, steps, width):
    """Reconstruct one rank's delay, never counting a pre-ready warmup."""
    phases = ["recovery"] + [f"warmup-{i}" for i in range(warmups, 0, -1)]
    phases += [f"measured-{i}" for i in range(blocks)]
    if marker != dict(start_id=start_id, phase=phases[-1]):
        raise ValueError("Stale or incomplete DSpark phase marker")
    path = directory / "draft-calls.jsonl"
    expected = "MiniDSparkSpeculator"
    counts, lifetime = {}, set()
    for seq, call in enumerate(rows(path)):
        phase = call["phase"]
        if (
            call["start_id"] != start_id
            or call["seq"] != seq
            or call["speculator"] != expected
            or call["query_width"] != width
            or (phase in counts and phase != next(reversed(counts)))
        ):
            raise ValueError("Invalid DSpark worker, sequence or phase")
        group = counts.setdefault(phase, {})
        kind = classify(call, mode, width)
        key = kind + "/" + call["execution"]
        group[key] = group.get(key, 0) + 1
        if call["width"] == width and call["num_reqs"] == 1:
            lifetime.add(call["execution"])
    if list(counts) not in (phases, ["startup", *phases]):
        raise ValueError("Missing or reordered DSpark phases")
    serial = [counts[p].get("serial/" + mode, 0) for p in phases]
    measured = sum(serial[-blocks:])
    # Asynchronous lookahead may run one extra proposal per request. The
    # engine counters count completed verification, not every proposal.
    if not min(serial) or measured < max(blocks, steps):
        raise ValueError("Missing DSpark verification calls")
    if (directory / "draft-execution.json").is_file():
        execution = read(directory / "draft-execution.json")
    else:
        execution = None
    if execution != dict(speculator=expected, modes=sorted(lifetime), width=width):
        raise ValueError("Inconsistent DSpark lifetime execution")
    return dict(
        start_id=start_id,
        mode=mode,
        by_phase=counts,
        steps=steps,
        measured_serial=measured,
        calls_sha256=sha(path),
        lifetime_modes=sorted(lifetime),
    )


def verify_calls(directory, start_id, mode, blocks, warmups, steps, width, *, tp=1):
    """Reconstruct successful serving calls for TP1 or all TP ranks."""
    directory = Path(directory)
    marker_path = directory / "draft-phase.json"
    if not marker_path.is_file():
        raise ValueError("Stale or incomplete DSpark phase marker")
    marker = read(marker_path)
    directories = worker_directories(directory, tp)
    summaries = [
        _verify_calls_dir(rank_dir, marker, start_id, mode, blocks, warmups, steps, width)
        for rank_dir in directories
    ]
    if tp == 1:
        return summaries[0]
    for summary in summaries[1:]:
        if (
            summary["by_phase"] != summaries[0]["by_phase"]
            or summary["measured_serial"] != summaries[0]["measured_serial"]
            or summary["lifetime_modes"] != summaries[0]["lifetime_modes"]
        ):
            raise ValueError("Inconsistent per-rank DSpark verification")
    return {**summaries[0], "ranks": len(summaries), "rank_summaries": summaries}


def verify_versioned(directory, start_id, mode, blocks, warmups, steps, width, *, version, tp=1):
    """Select only the recorder pinned before launch. Never retry a refusal."""
    from vllm_cdna2.models.inkling2_mini import dspark_observe as obs

    marker = directory / obs.MARKER
    if type(version) is int and version == 1:
        if marker.exists() and read(marker).get("version") != 1:
            raise ValueError("DSpark proof version mismatch")
        return verify_calls(directory, start_id, mode, blocks, warmups, steps, width, tp=tp)
    if tp != 1:
        raise ValueError("DSpark proof v2 supports TP1 only")
    if (
        type(version) is not int
        or version != 2
        or not marker.is_file()
        or canonical(read(marker)) != canonical(dict(version=2, start_id=start_id, smoke=warmups == 0))
    ):
        raise ValueError("Missing or mismatched DSpark v2 marker")
    from vllm_cdna2.models.inkling2_mini import dspark_proof

    return dspark_proof.verify_calls(directory, start_id, mode, blocks, warmups, steps, width)


class DraftExecution:
    _observed = None
    _call_seq = 0

    def _prepare_graph_replay(self, *args, **kwargs):
        result = super()._prepare_graph_replay(*args, **kwargs)
        self._execution = "decode-graph"
        return result

    def _generate_draft(self, *args, **kwargs):
        result = super()._generate_draft(*args, **kwargs)
        self._execution = "eager"
        return result

    def propose(self, *args, **kwargs):
        # During FULL replay the Python _generate_draft callback only ran at
        # capture. _prepare_graph_replay precedes run_fullgraph in stock 0.35.
        self._execution = None
        directory = os.environ.get("VLLM_CDNA2_EVIDENCE_DIR")
        root = Path(directory) if directory else None
        output = worker_evidence(self, root)[0] if root is not None else None
        active = (
            root is not None and not kwargs.get("dummy_run", False) and not kwargs.get("is_profile", False)
        )
        phase = root / "draft-phase.json" if active else None
        marker = read(phase) if phase and (self._call_seq or phase.is_file()) else None
        result = super().propose(*args, **kwargs)
        if marker is not None:
            batch = args[0] if args else kwargs["input_batch"]
            # Only host scalars from InputBatch. Log after successful propose,
            # which includes the stock run_fullgraph call on the replay path.
            record = dict(
                **marker,
                seq=self._call_seq,
                execution=self._execution,
                speculator=type(self).__name__,
                query_width=int(self.num_query_per_req),
                num_reqs=int(batch.num_reqs),
                width=int(batch.num_tokens),
                padded=int(batch.num_tokens_after_padding),
                draft_tokens=int(batch.num_draft_tokens),
                scheduled=[int(v) for v in batch.num_scheduled_tokens],
                is_prefilling=[bool(v) for v in batch.is_prefilling_np],
                has_prefill=bool(batch.has_prefill),
                decode_graph_eligible=bool(batch.decode_graph_eligible),
            )
            if marker.get("observe_requested_steps"):
                # The separate diagnostic needs to distinguish a successful
                # context-only call (K=0) from a missing execution callback.
                record["requested_steps"] = kwargs.get("num_speculative_tokens")
            with (output / "draft-calls.jsonl").open("a", encoding="utf-8") as log:
                log.write(canonical(record) + "\n")
            self._call_seq += 1
        if self._execution and active:
            batch = args[0] if args else kwargs["input_batch"]
            # Prefill can run eagerly. Only record serial verification blocks.
            target_width = getattr(self, "_observed_target_width", self.num_query_per_req)
            if batch.num_reqs == 1 and batch.num_tokens == target_width:
                if self._observed is None:
                    self._observed = set()
                if self._execution not in self._observed:
                    self._observed.add(self._execution)
                    save(
                        output / "draft-execution.json",
                        dict(
                            speculator=type(self).__name__,
                            modes=sorted(self._observed),
                            width=self.num_query_per_req,
                        ),
                    )
        return result
