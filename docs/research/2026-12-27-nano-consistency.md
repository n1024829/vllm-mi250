# Nano single-request consistency through 64K · 27 December 2026

The ordered TP1 eager target passed the [#102 checks](https://github.com/n1024829/vllm-mi250/issues/102)
through **65,536 positions** on MI210. At each length both prefill chunk
sizes produced the same eight greedy IDs, the same length stop and exactly
the same recorded chosen-token log probabilities (maximum gap 0.00 nat,
limit 0.10). The synthetic survey forces eight outputs. Independent
long-history generation, retrieval, natural stopping, concurrent users
and [256K capacity](https://github.com/n1024829/vllm-mi250/issues/62) remain open.

| Slurm job | Input + output | Prompt SHA-256 prefix | Largest absolute attention error |
| --- | ---: | --- | ---: |
| 12505 | 8,184 + 8 | `b180d026f9645fb3` | 0.00390625 |
| 12505 | 16,376 + 8 | `6fb4f6df14255fee` | 0.015625 |
| 12505 | 32,760 + 8 | `0f483eb2a2596f1e` | 0.00006103515625 |
| 12512 | 65,528 + 8 | `90a9afd486e6731e` | 0.0078125 |

## Protocol

Use checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and the
[qualification settings](../../src/vllm_cdna2/models/mistral5_nano/qualification.py)
at depth zero. Set `VLLM_CDNA2_NANO_4K=1`, scalar indexing, one sequence
and both `VLLM_CDNA2_NANO_LONG_CONTEXT` and `max_model_len` to the exact
limit. Disable graph replay, fused prefill, prefix caching and speculation.
Start a fresh worker per chunk with `max_num_batched_tokens` set to 512 or 256.
Verify the ordered target and scheduler configuration before generating.

1. Clear state between the five locked short controls (English, French,
   code, maths and JSON). Compare each with the reference before continuing.
2. Reset again. Encode the synthetic survey with the locked tokenizer
   and truncate to the input length above. Hash the JSON-encoded token list
   with Python's default separators. Require the complete hashes to match
   across workers. Generate eight greedy tokens ignoring EOS.
3. At the final decode input (limit minus one), compare each of eight
   sparse layers with the CPU calculation using the captured query and
   packed cache. Require the same set of 2,048 positions and elementwise
   attention agreement within 0.002 absolute plus 1% relative. The table
   reports the largest absolute difference across both workers.
4. Check tokens, stops and scores across chunks before increasing length.
   Keep the [earlier 8K and 16K checks](2026-12-27-nano-long-context.md)
   separate from these integrated runs.

Jobs 12462–12465 were cancelled before execution. Job 12505 ran 8K, 16K
and 32K in sequence with 512 first, then 256. Other work shared the
allocation. Job 12512 checked the 32K prerequisite and ran two concurrent TP1
workers, one per MI210 in the same single-node allocation. Both allocations completed with exit
0:0. Each combination ran once with CPU instrumentation. These results
support consistency only, with no speed comparison or timing qualification.

## Memory and build

Each chunk size gave the same readings at all four lengths. Peak is the
PyTorch allocation high-water mark after resetting statistics before the
long request. Mapped bytes describe committed cache capacity. Free memory
was sampled after generation.

| Chunk | Peak bytes | Mapped bytes | Cache-pool blocks | Free bytes |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 57,869,929,472 | 5,278,531,584 | 710 | 4,636,803,072 |
| 256 | 57,482,099,712 | 6,224,347,136 | 837 | 4,133,486,592 |

All runs used revision `e335814c12a5008309b890c8a68210bdeaaf2fcd`
and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Job 12461 passed Ruff, formatting, wheel build, 1,266 CPU, 627 draft CPU
and 428 pinned runtime CPU tests.

| Job and scope | Installed wheel SHA-256 |
| --- | --- |
| 12461 CPU | `b65cf668d0e994b13f59f5e563bbeb8dd95e5e420d2aae09180b4df02c53ded7` |
| 12505 8K | `cdd5317eef134a9aa1d06fcf6be95fc03fb337fa75f8a5e8730a55fbe4cd0b72` |
| 12505 16K | `89f01b55afe081c5357a664a28d11a07615e6d6a51e3ec9f26e741add4871346` |
| 12505 32K | `1ec27b446af8ed5120318a4f610965d2c7c0ab92bb407b58bc21eea230ede644` |
| 12512 64K both | `808816bea95e0c2a0546423b331a7a8a160493e0e1d9015faf10743e660f0b07` |

Keep the extension opt-in. To roll back, unset
`VLLM_CDNA2_NANO_LONG_CONTEXT`, restore the 4,096-position profile
and restart the worker. The two jobs did not measure a separate rollback run.

## Integration and rollback, 28 December 2026

Job 12612 tested the local integration of `8aefa58` and `e317681` on
the image above. Ruff, wheel build, 1,360 CPU, 650 draft CPU and 430
pinned runtime CPU tests passed. Wheel SHA-256
`71884c405bb0c803b18c57284dc89da17aa4b8f7c08d59441b40710cbd5c4652`.

After an interrupted 12604, the first MI210 worker in job 12614 at
`e335814` restarted with the long-context selector unset. Both the
target and ordered instance reported 4,096 positions. With TP1, one
slot, 512-token chunks and all other settings as above, all five
short controls passed ID, stop and 0.10 nat checks. Each reset cleared
72 caches. Peak allocation was 58,152,810,496 bytes. Same image as
above, wheel SHA-256
`06f76cf7eef691f36037ad7489b38699524b948598151bc186ac6e4ad651f69c`.

The opt-in selector also admits 131,072 and 262,144 for separate
[#62 experiments](https://github.com/n1024829/vllm-mi250/issues/62).
Jobs 12522 and 12524 checked consistency on a forced survey at these
limits. Independent retrieval and production qualification remain open.
The guard accepts only the 256- and 512-token chunk sizes used above
and rejects prefix caching, KV transfer and offload in long-context
mode. This restriction leaves the default 4K profile unchanged.
