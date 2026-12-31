# Independent Nano retrieval at 16K, 29 December 2026

**Visible answers passed 4 of 6 cases. Raw responses passed 0 of 6.**
Both early prompts exhausted 512 generated tokens. Keep 16K retrieval
unqualified. The four later prompts stopped naturally with the correct
visible answer, including both changes of answer. The six cases cover
only three distinct keys. They cannot establish a success rate or
isolate the cause of the two failures.

## Frozen comparison

The [earlier 128-token study](https://github.com/n1024829/vllm-mi250/pull/237)
returned three visible answers out of four and zero raw passes.
[Extending the known failure](https://github.com/n1024829/vllm-mi250/pull/258)
preserved the first 128 decisions and produced an answer at stop 141.
That observation motivated a new test with independent prompts.

The [registration](https://github.com/n1024829/vllm-mi250/issues/260#issuecomment-8185154843)
predates generation. Rebuild the [fixtures](../../scripts/nano_register_pairs.py)
at 0d8eb1c with the pinned tokenizer. Each prompt has 16,256 tokens.
The pair at each depth differs only in the six requested digits. The
new keys and answers are disjoint from the previous registers. The CPU
and device workers reproduced the earlier input hashes and the new
digest of case names, prompt hashes and zero-based answer offsets,
`7b5232ae9026bc5ecb84aaa605617b6f9623075706d88843e3d702a35ff7a31d`.

Require six exact visible answers with natural stops under the original
parser. A length cap always fails. The raw check also requires the
answer without a preceding reasoning block. Only six visible successes
permit a second worker to repeat the two middle prompts in reverse
order and compare complete histories. No retry after an incorrect
answer. Stop on missing dispatch, memory or state failure, or a warm
time to first token above 95 seconds.

## MI210 job 12861

The table follows execution order. Timings include checks. The first
request is cold. No throughput comparison is intended.

| Case | Offset | Output tokens | Finish | Visible | Raw | First token, s | Max sparse error |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: |
| Early | 1,648 | 512 | Length | Fail | Fail | 75.883 | 0.0078125 |
| Middle | 8,130 | 99 | Stop | Pass | Fail | 72.871 | 0.00390625 |
| Late | 14,598 | 99 | Stop | Pass | Fail | 72.871 | 0.0078125 |
| Late swap | 14,598 | 100 | Stop | Pass | Fail | 72.873 | 0.0078125 |
| Middle swap | 8,130 | 85 | Stop | Pass | Fail | 72.879 | 0.0078125 |
| Early swap | 1,648 | 512 | Length | Fail | Fail | 72.869 | 0.0078125 |

Use the same ordered eager path as job 12831.2. Private integration
d9e61d8 adds the fixture and test to a77367d with the #246 allocation
guard set to 32,768 for output headroom. There is one TP1 request,
no speculation or prefix reuse, and no 32K input test. Clear state
between requests. On each, 31 chunks of 512 and a tail of 384 produced
1,280 prefill calls, 3,072 QKV calls, 1,792 streamed expert calls and
2,560 signed panel calls. Each first decode step matched all eight CPU
sparse selections after sorting. The attention outputs met the existing
elementwise absolute and relative tolerances of 0.002 and 0.01.
The table reports maximum absolute error.

Initial mapped cache was 5,398,069,248 bytes for 726 blocks. Initial
peak allocation was 58,152,810,496 bytes. The separately reset peak
was 57,730,468,864 bytes on each request. Short controls and binding
restoration passed. The visible grade blocked the conditional repeat.
A fresh stock 4K worker passed rollback with peak 58,152,810,496 bytes.
Slurm recorded **FAILED, exit 1** after 20 min 14 s. The offline reader
was corrected to accept the rank-zero prefix on that specific exception.
The answers, budget, grades and failed job remain unchanged.

Runtime SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel SHA-256
`ef19162cb0fd0ba9284badea0d51d5f859bfb3bfbc0ceef50149095aa4c6264e`.
No change to the installed model, default limits or official decoder.
