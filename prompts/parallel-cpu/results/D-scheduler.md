# Mini scheduler budgets at 8K input

**No winner yet.** The 13 December scan had one launch per setting. At 8K input, moving from 512 to 4,096 saved 733.590 ms to first token (12.9%). Doubling again saved 21.877 ms to first token but only 0.330 ms overall. The 8,192 setting decoded 0.84 tokens/s slower and sampled 148 MiB higher than 4,096. Their measured total latency ranges overlapped. Keep 4,096 as the next candidate and 512 as the fixed correctness and kernel-study control.

## Historical scan

The [offline checker](../../../scripts/cpu_scheduler.py) reproduced all ten rows from the redacted audit. All 40 prompt and output digest pairs matched the respective 512 controls. Each row uses three measured streams after one excluded warmup, with 32 outputs per stream. The two lengths share each whole-launch peak. Positive savings mean lower first-token latency.

| Budget | Input | First token (s) | Total (s) | Decode (tok/s) | Peak (MiB) | Saved vs 512 (ms) | Saved vs 4,096 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1,024 | 0.683 | 1.560 | 35.35 | 61,618 | 0 | −53.72 |
| 512 | 8,192 | 5.698 | 6.594 | 34.59 | 61,618 | 0 | −733.59 |
| 8,192 | 1,024 | 0.627 | 1.506 | 35.29 | 61,684 | 56.20 | 2.48 |
| 8,192 | 8,192 | 4.942 | 5.838 | 34.65 | 61,684 | 755.47 | 21.88 |
| 2,048 | 1,024 | 0.629 | 1.496 | 35.75 | 61,446 | 54.36 | 0.64 |
| 2,048 | 8,192 | 5.020 | 5.904 | 35.07 | 61,446 | 677.79 | −55.80 |
| 4,096 | 1,024 | 0.630 | 1.486 | 36.20 | 61,536 | 53.72 | 0 |
| 4,096 | 8,192 | 4.964 | 5.839 | 35.49 | 61,536 | 733.59 | 0 |
| 1,024 | 1,024 | 0.629 | 1.494 | 35.81 | 61,794 | 54.15 | 0.43 |
| 1,024 | 8,192 | 5.229 | 6.112 | 35.10 | 61,794 | 469.26 | −264.33 |

The redacted final export matched its audit, sidecar and all 21 member checksums. Job timestamps confirmed the order above. Its 954 HBM samples split into 303, 166, 162, 161 and 162 in launch order. The largest gap including job boundaries was 1.096 s rounded up. Each launch had one rank-zero ordinary worker with prefix caching off. The post-request receipts recorded 181, 187, 186, 186 and 186 size-one FULL steps. The startup dispatch flag predates these requests. Aggregate counts cannot assign replay to individual requests.

The [scan runner](../../../scripts/mi210/prefill_scan.py) checks scheduler values live. Its historical receipts preserve the requested command digest, but omit independent start IDs and effective scheduler, TP and KV snapshots. They also omit stream timestamps and raw IDs. Recover genuine observations separately if retained. Never copy requested values into observed fields. No reversed launch was supplied. The history-only command returned `incomplete` with no leader.

## Dry plan and comparison

Use a verified parity site SHA-256 for all launches. The plan generates configuration data only, with one fresh server per budget in the order **512 → 4,096 → 2,048 → 8,192**. Keep the same kernel cache, TP1, BF16 KV, one client, 8,320 context, decode graph and prefix caching off. Use [the existing schedule](../../mi210-diagnostics.md#prefill-budget-scan) for both lengths. Keep 16K in a separate study.

```sh
export PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 UV_OFFLINE=1
python -m scripts.cpu_scheduler plan --build-sha256 "$BUILD_SHA256"
python -m scripts.cpu_scheduler compare --history "$AUDIT" --history-export "$FINAL_ZIP"
python -m scripts.cpu_scheduler compare --history "$AUDIT" --history-export "$FINAL_ZIP" \
  --history-launches "$OLD_OBSERVATIONS" --repeat "$REPEAT_AUDIT" \
  --repeat-export "$REPEAT_ZIP" --repeat-launches "$NEW_OBSERVATIONS"
```

Supply each audit in the original format with its ordered `expected` names, job summaries, states, health, archive inventory and named receipts. Each redacted final ZIP needs its adjacent SHA-256 sidecar. Each observations file is a JSON array in launch order. Each object carries `receipt_sha256` from `cdna2.io.digest` of that redacted receipt, `starts` from the same digest of a unique launch ID as in [short_pair](../../../scripts/mi210/short_pair.py), and `effective` with the plan's field names observed from the running scheduler and worker. The checker validates bindings and uniqueness. A human reviewer still needs to confirm provenance.

| Observation | Decision |
| --- | --- |
| Partial, duplicated, misordered or mixed sweep, inconsistent digests, missing peak, bad worker, skipped replay or mismatched effective profile | Invalid. Investigate before ranking. |
| No reversed sweep, final export or verified start and profile observations | Incomplete. Keep available launch medians separate. |
| Tied or overlapping measured 8K first-token ranges or a different leader in the repeat | Inconclusive. Repeat with fresh launches. |
| Same fastest 8K first-token budget with separated ranges in both sweeps | Descriptive first-token lead only. Check total latency, decode and memory before any decision. |

For this offline screen, a gap over two seconds in nominal one-second samples flags incomplete coverage. Range separation is a conservative descriptive check. Three timings on one launch cannot estimate between-launch confidence. The checker never authorises adoption. The next hardware question is whether 8,192 still saves time over 4,096 in reverse order without reducing decode throughput or increasing peak memory. Recheck the fixed 1,024/128 case and application suite before extending context.

## Verification

Base `7bc84f4e9345101fa63c91c0a40cd38fed1e9cb2`. The dry plan and history-only command were rehearsed with the historical audit and redacted export. Only [synthetic tests](../../../tests/tiers/cpu/test_cpu_scheduler.py) exercised two complete sweeps. **47 CPU tests passed** and `git diff --cached --check` was clean. No launcher changed.

```sh
python -m pytest --tier cpu -q tests/tiers/cpu/test_cpu_scheduler.py \
  tests/tiers/cpu/test_mini_prefill_scan.py tests/tiers/cpu/test_mini_short_pair.py
```
