# Nano multi-turn prefix reuse on the pinned runtime · 1 January 2027

[Comparison and gates](https://github.com/n1024829/vllm-mi250/issues/74#issuecomment-8281757065).
This is a private engine experiment. Leave serving prefix caching disabled.
Use a fresh worker with the 0.35.0+rocm101 plugin, the locked Nano checkpoint
and tokenizer, TP1, BF16, ordered eager target only. No graph, MTP,
Mooncake, KV transfer or long context.

## Controls

Use the usual Nano plugin opt-in and `VLLM_CDNA2_NANO_4K=1`. Build
arguments with [prefix_reuse.settings](../../src/vllm_cdna2/models/mistral5_nano/prefix_reuse.py).
Start with one slot. Only after single-session checks pass, repeat with
four slots and `VLLM_CDNA2_NANO_C4_EAGER=1`. Both arms use synchronous
scheduling, 512-token chunk limit and 4,096 total tokens per slot.

| Arm | VLLM_CDNA2_NANO_PREFIX_4K | reuse | Session |
| --- | --- | --- | --- |
| Cold and fresh rollback | 0 | False | New |
| Full recomputation with cache enabled | 1 | True | New |
| Continuation | 1 | True | Original |

Give each trusted conversation its own `Session()`. Retain that object for
turns in the same generation. Discard it on retirement, reset or model
change. Submit only `session.prompt(full_token_ids)` through the private
engine. The request carries a random salt in the first block hash, which
vLLM chains through subsequent pages. Do not log salts or accept them from
clients. The model sees block tables after lookup and cannot enforce salt
ownership on arbitrary direct or HTTP requests. Do not expose this worker
to other callers.

The stock hybrid manager owns allocation, eviction and copy-on-write.
Dense retention keeps complete 1,408-token checkpoints eligible until
eviction. A hit needs eight sparse layers and all four groups of eight
recurrent layers at the boundary. Each sparse block holds 7,434,240 bytes.
Each recurrent group uses 7,102,464 bytes in a block of the same stride.
A second retained boundary can therefore cost five more pool blocks per
conversation. Recheck actual mapped bytes under pressure.

## Evidence and remaining gates

The pinned CPU scheduler split a 2,819-token prompt into 512, 512, 384
twice and a final three tokens. The real cache manager used logical block
IDs with no GPU allocation. Expected and observed hits agreed.

| Follow-up | Reused tokens |
| --- | ---: |
| Identical or extended, or changed partial tail | 2,816 |
| Exactly 2,816 tokens, leaving a final logit to recompute | 1,408 |
| Changed second page or missing second recurrent checkpoint | 1,408 |
| Exactly one page, changed first page or new session | 0 |

Four live allocations had disjoint writable slots. A released reader
could resume with a different suffix while three peers retained their
slots. The [earlier reduced numerical checks](2026-12-27-nano-prefix-reuse.md)
use CPU snapshots. Neither check establishes installed device parity.

For installed checks seed turns from `qualification.boundaries()` at
2,819 tokens. Append the actual answer and a follow-up, then fork before
and after each boundary. Also use 3,968-token histories with 128 output
positions. Obtain a fresh off control per history. Use `run_turns` for
scored comparisons with those controls, including independent sessions
with identical histories and distinct suffixes. Require the exact reported
hit, decisions and stop and at most 0.10 nat chosen-score error on every
step. Check cancellation while decoding, peer progress, immediate refill,
eviction under pressure and cold misses after reset. Independently compare
all live packed rows, convolution history, FP32 state and routes bitwise at
matching positions including the first decode. Confirm private destination
slots and unchanged shared sources. Stop on any mismatch.

After correctness, run two clean passes with three uninstrumented trials
per order, cold then cached and cached then cold. Report median and range
for actual hits, TTFT, decode latency, allocator peak, committed blocks,
mapped bytes and free memory. Verify clearing with no live requests, tear
down all workers, drop namespaces, disable both switches and rebuild the
original cache and any reference graphs in a fresh process. Rerun cold
controls. No device performance, capacity or serving claim yet.
