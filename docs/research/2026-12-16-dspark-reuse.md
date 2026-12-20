# DSpark code reuse across Mini, Small and Ergo

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

15 December 2026 · Local checkout at `a4c4126`, including the in-progress Mini width and Intuit experiments

**Mini and Small share one Inkling draft implementation.** The CPU selector, replay checks, BF16 checkpoint layout and offline compiler tools now reuse more code. Ergo shares the common layout and test tools while retaining its own draft equations.

Only [Mini TP1](README.md#mi210-results) has end-to-end DSpark timing here. [Small TP8](SMALL-DSPARK.md) has simulated ranks and [Ergo](ERGO-DSPARK.md) has a CPU reference with synthetic target inputs. The [serving checks](cdna2/speculation.py#L28) restrict DSpark to Mini. Serving eligibility, model arithmetic and kernel launches are unchanged.

## Where the models agree

Mini and Small use the same [profile and tensor definitions](cdna2/dspark.py#L27), [unsharded reference](cdna2/dspark_cpu.py#L55), [CPU emulator](cdna2/dspark_emulate.py#L82) and [Inkling draft model](plugin/cdna2_inkling/dspark.py#L398). The plugin already splits projections by tensor-parallel rank and folds the shared language model head at attachment. A future Small worker can reuse that model with its own binding and rank checks. The [Mini validator](cdna2/dspark.py#L53) specifically checks a looped target and TP1.

| Configuration | Draft query rows | Proposals produced | Proposals verified | Target rows for a full verification |
|---|---:|---:|---:|---:|
| Mini bundled or Intuit, Small | 8 | 7 | 7 | 8 |
| Mini trim4 | 8 | 7 | 4 | 5 |
| Mini direct4 | 5 | 4 | 4 | 5 |
| Ergo | 8 | 8 | 8 | 9 |

Inkling samples after the anchor. Ergo samples from the anchor. The [Mini experiments](cdna2/mini_width.py#L15) and [Ergo source checks](cdna2/ergo_dspark_cpu_pin.py#L24) show why a single block size cannot describe all four cases.

## Implemented offline

1. **Greedy selection.** The [CPU emulator](cdna2/dspark_emulate.py#L50) and [Small's TP8 simulation](cdna2/small_dspark_cpu.py#L63) now share [rank-local selection](cdna2/draft_cpu.py#L6). It excludes padding, treats NaNs as negative infinity and picks the lowest valid ID on ties. The emulator returns 64-bit IDs. The previous emulator selected token 0 for a row starting with NaN and 3 followed by zeros. It now selects token 1, in agreement with the [plugin](plugin/cdna2_inkling/ops/dspark.py#L258). The full-gather check and independent reference remain separate.
2. **Verification and rollback.** [CPU decode](cdna2/dspark_cpu.py#L132) accepts `draft_width` and `verify_width`. It rejects a truncated draft before calling the target. In trim4, `generated_draft` retains all seven IDs, `draft` holds the four submitted for verification and `proposed` counts the submitted IDs. The default seven-token report is unchanged. [DFlash](cdna2/dflash_cpu.py#L158) still requires seven. The [shared tests](tests/tiers/draft_cpu/test_dspark.py#L12) cover every acceptance length, corrections, bonus tokens and EOS. The [Mini worker proof](cdna2/dspark_proof.py#L53) remains specific to Mini.
3. **Checkpoint verification.** [Shared layer shapes](cdna2/dspark.py#L153) cover the 11 common tensor names and preserve the original ordering for seeded tests. Inkling retains separate context projections. [Ergo](cdna2/ergo_dspark.py#L8) defines its feature projection and confidence head outside the PyTorch code. [Offline verification](cdna2/cpu_drafts.py#L37) now checks Ergo's names, BF16 types, shapes, offsets and total length after the file hashes. The weighted replay still checks that it consumed all tensors.
4. **Triton probes.** [Shared compilation](scripts/dspark_triton.py) checks the signature, gfx90a object and register statistics. Each model still selects its own compiler options and report format. The [page fixture](scripts/dspark_interpret.py#L43) exercises reordered requests, discarded slots and padding. [Mini](scripts/dspark_interpret.py#L121) and [Ergo](scripts/ergo_dspark_triton.py#L56) retain independent checks for sample indices and predicted positions. `SAMPLE_FROM_ANCHOR` remains a compile-time constant.

## Performance boundaries

* **Preserve specialised launches.** I compared [executable-section hashes](scripts/dspark-compile.py#L58) from archived Triton 3.9.0 gfx90a builds. Mini and Small matched for the rank-256 Markov gate, BF16 softcap and rotary-only kernel. The normalising Q/K kernels use different head counts. Mini and Ergo share the input-preparation signature but produced different instructions for the two anchor modes. The current Mini parity attention file has changed since that archive. These comparisons cover the named kernels only.
* **Keep Small's communication experiment separate.** The [compact TP8 selector](cdna2/small_dspark_ops.py#L40) reduces the logical gathered result from 402,048 to 64 bytes per row per proposal. It still needs a collective and extra reductions. Mini TP1 has no inter-rank traffic to save. Test only greedy TP8 without stored logits, preserving BF16 softcap and lowest global ID on ties. Keep the full gather available.
* **Preserve the numerical differences.** Inkling mixes features per layer, attends bidirectionally within the block and uses a recurrent head. [Ergo](cdna2/ergo_dspark_cpu.py#L79) projects the taps once, uses causal 32,768-position attention and applies a previous-token bias with confidence. The [Small ordered sum](SMALL-DSPARK.md#numerical-investigation) serialises simulated ranks. [Ergo's compensated attention](ERGO-DSPARK.md#numerical-investigation) addresses a case where two FP32 implementations changed nine proposal IDs. Keep both as diagnostic references.

For any later serving change, compare each model against its own unchanged DSpark build. Require identical proposals, accepted prefixes, output IDs and stops on the same requests. Check graph replay, launches, copies and collectives separately from timing. Compare paired end-to-end latency, time to first token and decode throughput at each intended concurrency. Keep the existing path if results regress or the timing is inconclusive.

## Verification

The controller suite passed 1,148 tests and three subtests. The draft CPU suite passed 212 tests. All four local draft files passed SHA-256 and header verification. The shape maps retained every key, dimension and insertion order. All 88 default seven-proposal reports matched the original implementation.

The weighted CPU reports matched their saved baselines byte for byte. Mini used its bundled draft and 73 saved prefix windows across ten prompts. Small used 9, 33 and 1,025 synthetic context rows. Ergo consumed all 62 draft tensors on its five-row fixture. The previously documented numerical differences remain visible, including Ergo's FP32 attention discrepancy.

The CPU selector microbenchmark used four threads and finite BF16 logits. It timed the softcap and selection for one, two and eight rows, alternating old and new across 16 measured pairs of 20 calls. The median paired speedup ranged from 1.59× to 2.51× for the full vocabulary and from 1.45× to 1.57× for Small's last shard. These numbers cover CPU primitives only. No GPU latency was measured.

The three Triton interpreter reports matched the originals byte for byte. Both versions emitted the existing warning for the log of zero on empty Small attention splits. All 16 combined results passed, with maximum absolute error 5.96 × 10⁻⁷. Separate offline builds with Triton 3.9.0 produced identical whole-object hashes for all 56 gfx90a cases (22 Mini, 31 Small and 3 Ergo). Local logs and before-and-after reports are in `runs/dspark-reuse-implementation/` outside Git.
