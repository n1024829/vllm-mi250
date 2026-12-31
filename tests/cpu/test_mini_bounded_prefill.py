"""CPU contracts for bounded Mini parity prefill span planning."""

import pytest

from vllm_cdna2.kernels.common.attention.bounded import (
    bounded_chunk_rows,
    conversation_spans,
    plan_bounded_prefill,
)


def test_single_conversation_chunking_unchanged():
    per_row, limit = 1000, 200_000
    assert bounded_chunk_rows(100, per_row, limit) == 100
    assert bounded_chunk_rows(300, per_row, limit) == 128
    spans, tail_start = plan_bounded_prefill(300, per_row, [0, 300], [300], limit)
    assert tail_start == 300
    assert len(spans) == 1
    span = spans[0]
    assert (span.request, span.start, span.end) == (0, 0, 300)
    assert span.chunks == ((0, 128), (128, 256), (256, 300))
    # Existing single-conversation path chunks all supplied rows, including
    # padded graph rows past cu_seqlens_q[-1].
    padded, tail_start = plan_bounded_prefill(320, per_row, [0, 300], [300], limit)
    assert tail_start == 300
    assert padded[0].chunks == ((0, 128), (128, 256), (256, 320))


def test_mixed_prefill_decode_multiple_conversations():
    # A cached decode conversation plus a new prefill conversation.
    spans, tail_start = plan_bounded_prefill(4096, 1000, [0, 8, 4096], [256, 4088], 2_000_000)
    assert tail_start == 4096
    assert [(span.request, span.start, span.end) for span in spans] == [
        (0, 0, 8),
        (1, 8, 4096),
    ]
    assert spans[0].chunks == ((0, 8),)
    assert spans[1].chunks == ((8, 1928), (1928, 3848), (3848, 4096))


def test_padded_tail_and_zero_length_spans_ignored():
    spans, tail_start = plan_bounded_prefill(500, 1000, [0, 0, 5, 5, 9], [0, 5, 0, 9], 200_000)
    assert tail_start == 9
    assert [(span.request, span.start, span.end) for span in spans] == [(1, 0, 5), (3, 5, 9)]
    assert [span.chunks for span in spans] == [((0, 5),), ((5, 9),)]
    assert all(end <= 9 for span in spans for _, end in span.chunks)
    assert conversation_spans([0, 0, 5, 5, 9], [0, 5, 0, 9], 500) == ((1, 0, 5), (3, 5, 9))

    empty, tail_start = plan_bounded_prefill(10, 1000, [0, 0, 0], [0, 0], 200_000)
    assert empty == () and tail_start == 0


def test_chunk_boundaries_align_to_128_query_tiles():
    assert bounded_chunk_rows(1000, 1000, 256_000) == 256
    assert bounded_chunk_rows(1000, 1000, 255_999) == 128
    assert bounded_chunk_rows(1000, 1000, 128_000) == 128
    with pytest.raises(ValueError, match="query tile"):
        bounded_chunk_rows(1000, 1000, 127_999)

    spans, tail_start = plan_bounded_prefill(1300, 1000, [0, 300, 1300], [300, 1000], 256_000)
    assert tail_start == 1300
    assert [(span.request, span.start, span.end) for span in spans] == [(0, 0, 300), (1, 300, 1300)]
    assert spans[0].chunks == ((0, 256), (256, 300))
    assert spans[1].chunks == (
        (300, 556),
        (556, 812),
        (812, 1068),
        (1068, 1300),
    )


@pytest.mark.parametrize(
    "num_tokens,cu,cache,match",
    [
        (0, [], [], "at least two entries"),
        (0, [0], [], "at least two entries"),
        (4, [0, 4], [], "cache length"),
        (4, [0, 4], [4, 4], "cache length"),
        (4, [1, 4], [4], "start at 0"),
        (5, [0, 5, 3], [5, 3], "nondecreasing"),
        (5, [0, 6], [6], "exceeds the token count"),
        (5, [0, 5], [4], "shorter than its query span"),
        (-1, [0, 0], [0], "non-negative token count"),
    ],
)
def test_invalid_cu_seqlens_rejected(num_tokens, cu, cache, match):
    with pytest.raises(ValueError, match=match):
        plan_bounded_prefill(num_tokens, 1000, cu, cache, 200_000)


def test_one_query_tile_above_limit_rejected():
    with pytest.raises(ValueError, match="query tile"):
        plan_bounded_prefill(2, 1000, [0, 2], [2], 1000)
