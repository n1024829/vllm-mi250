"""Torch-free planning for the bounded Mini parity prefill path."""

from typing import NamedTuple

BOUNDED_TILE = 128


class PrefillSpan(NamedTuple):
    """One conversation's launch plan inside the bounded prefill buffer."""

    request: int
    start: int
    end: int
    chunks: tuple[tuple[int, int], ...]


def bounded_chunk_rows(num_tokens: int, per_row_bytes: int, partial_limit: int) -> int:
    """Return rows per launch, keeping chunk boundaries on 128-query tiles."""
    if num_tokens < 0 or per_row_bytes <= 0 or partial_limit <= 0:
        raise ValueError("Mini parity bounded prefill requires positive sizes")
    if per_row_bytes * num_tokens <= partial_limit:
        return num_tokens
    count = partial_limit // per_row_bytes // BOUNDED_TILE * BOUNDED_TILE
    if not count:
        raise ValueError("One Mini parity query tile exceeds the partials limit")
    return count


def _validate(num_tokens: int, cu_seqlens_q, cache_seqlens) -> tuple[list[int], list[int]]:
    cu = [int(value) for value in cu_seqlens_q]
    lengths = [int(value) for value in cache_seqlens]
    if len(cu) < 2:
        raise ValueError("Mini parity prefill cu_seqlens_q requires at least two entries")
    if len(lengths) != len(cu) - 1:
        raise ValueError("Mini parity prefill requires one cache length per conversation")
    if num_tokens < 0:
        raise ValueError("Mini parity prefill requires a non-negative token count")
    if cu[0] != 0:
        raise ValueError("Mini parity prefill cu_seqlens_q must start at 0")
    for index in range(len(cu) - 1):
        start, end = cu[index], cu[index + 1]
        if start < 0 or end < start:
            raise ValueError("Mini parity prefill cu_seqlens_q must be nondecreasing")
        if end > num_tokens:
            raise ValueError("Mini parity prefill cu_seqlens_q exceeds the token count")
        if lengths[index] < end - start:
            raise ValueError("Mini parity prefill cache length is shorter than its query span")
    return cu, lengths


def conversation_spans(cu_seqlens_q, cache_seqlens, num_tokens: int) -> tuple[tuple[int, int, int], ...]:
    """Validate packed query spans and return non-empty ``(request, start, end)`` spans."""
    cu, _ = _validate(num_tokens, cu_seqlens_q, cache_seqlens)
    return tuple(
        (request, cu[request], cu[request + 1])
        for request in range(len(cu) - 1)
        if cu[request + 1] > cu[request]
    )


def plan_bounded_prefill(
    num_tokens: int,
    per_row_bytes: int,
    cu_seqlens_q,
    cache_seqlens,
    partial_limit: int,
) -> tuple[tuple[PrefillSpan, ...], int]:
    """Plan bounded launches and return ``(spans, padded_tail_start)``.

    A single conversation keeps the existing whole-buffer chunking, including
    any padded graph rows. Multiple conversations are validated and planned
    per non-empty conversation span; their zero-length spans and padded graph
    tail beyond ``cu_seqlens_q[-1]`` are ignored.
    """
    cu, _ = _validate(num_tokens, cu_seqlens_q, cache_seqlens)
    if len(cu) == 2:
        if num_tokens == 0:
            return (), cu[-1]
        chunk = bounded_chunk_rows(num_tokens, per_row_bytes, partial_limit)
        chunks = tuple((start, min(start + chunk, num_tokens)) for start in range(0, num_tokens, chunk))
        return (PrefillSpan(0, 0, num_tokens, chunks),), cu[-1]
    spans = []
    for request in range(len(cu) - 1):
        start, end = cu[request], cu[request + 1]
        if end == start:
            continue
        chunk = bounded_chunk_rows(end - start, per_row_bytes, partial_limit)
        chunks = tuple((first, min(first + chunk, end)) for first in range(start, end, chunk))
        spans.append(PrefillSpan(request, start, end, chunks))
    return tuple(spans), cu[-1]
