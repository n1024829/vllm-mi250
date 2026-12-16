# Compare Intuit and bundled DSpark on Mini

The [Intuit checkpoint](https://huggingface.co/intuit/Inkling-2-Mini-dspark/tree/35d4bae4291d95dda9170c02b970c7d999baea06) is an opt-in alternative for the pinned Inkling 2 Mini target. Both drafts use 54 BF16 tensors, an anchor plus seven proposals, rank 256 and target visits 5, 23, 41 and 48. All arms use the same Mini parity build with fusion off. MI210 results for Intuit are pending.

## Prepare the drafts

Keep the target, bundled draft and Intuit draft in three separate directories. The [stager](cdna2/dspark.py) uses the locked Mini config for both drafts. Intuit's published config has the same parsed contents with different formatting. The stager verifies the revision-specific SHA-256 and checks all tensor names, types, shapes, offsets and payload length.

~~~bash
export INKLING2_DSPARK_CHECKPOINT="$PWD/staging/mini-mtp"
export INKLING2_INTUIT_CHECKPOINT="$PWD/staging/mini-intuit-mtp"
# Skip the first command when the original draft is already staged.
python -m cdna2.dspark --checkpoint "$INKLING2_MINI_CHECKPOINT" \
  --output "$INKLING2_DSPARK_CHECKPOINT" --cap-bytes 635801416
python -m cdna2.dspark --checkpoint "$INKLING2_MINI_CHECKPOINT" --variant intuit \
  --output "$INKLING2_INTUIT_CHECKPOINT" --cap-bytes 635801416
python -m scripts.intuit_study --job intuit-r3-c1
~~~

For an offline build, replace the download budget with `--local /path/to/mtp.safetensors` for that variant. Both files are 635,801,416 bytes. The original SHA-256 starts with `7c3b6513` and Intuit with `fe7eefe5`. The preview prints the full expected hashes. The preparation command never replaces a staged directory.

## MI210 handoff

Use [the paired build procedure](prompts/mi210-parity.md#prepare-offline) with this source revision. Pack fresh measured and mini-parity builds. Use a clean Linux extraction with the [locked 12 inputs](configs/dspark-workloads.json) and both weight directories outside it. Set `run` to the private run directory. These checks require no GPU, real container launch or provider session.

~~~bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
python3 scripts/parity-handoff.py verify
python3 scripts/mi210/reasoning.py plan proof-v2 > "$run/proof-v2.json"
python3 scripts/mi210/native.py plan "$run/inputs.private.json" --graph-only --intuit > "$run/intuit-plan.json"
python3 scripts/mi210/rehearse_native.py "$run/inputs.private.json" "$run/intuit-rehearsal" --graph-only --intuit
python3 scripts/parity-handoff.py verify
~~~

The [supervisor](scripts/mi210/native.py) keeps the first 18 proof-v2 jobs, including smoke, eager and graph checks with the original draft. Each of the four application jobs runs ordinary Mini once for output validation, then fresh engines in order **original, Intuit, Intuit, original**. The ordinary reference is excluded from the draft speed ratios. Every start has three non-held-out warmups and separate compiler caches.

| Job | Clients | Repeats per start | Paired batches | Paired requests | Timeout |
|---|---:|---:|---:|---:|---:|
| intuit-r3-c1 | 1 | 3 | 72 | 72 | 65 min |
| intuit-r3-c2 | 2 | 3 | 36 | 72 | 65 min |
| intuit-r5-c1 | 1 | 5 | 120 | 120 | 75 min |
| intuit-r5-c2 | 2 | 5 | 60 | 120 | 75 min |

The 22 individual timeout ceilings sum to 10 h 08 min before overhead. Actual runtime may be shorter. The supervisor checks remaining time before each launch. Keep the [existing protection and transfer procedure](prompts/mi210-parity.md#bounded-guest-runner). Account for the additional draft when transferring it. The plan grants no hardware access.

For an authorised session, include absolute guest paths `mini`, `mtp` (original) and `intuit_mtp` (Intuit) in the protected limits file. Bind `native_plan`, `reasoning_plan` and `reasoning` from the new plan's `native_plan`, `reasoning_plan` and `fixed` fields before obtaining the protection receipt. Append `--graph-only --intuit` to **both** supervised services, `scripts/mi210/native.py watch "$run"` and `scripts/mi210/native.py queue "$run"`. The four comparison jobs mount both verified drafts read-only. Omitting `--intuit` preserves the original graph-only queue.

## Read the result

From the same extraction, with the final export and its SHA-256 sidecar together, run

~~~bash
python3 scripts/mi210/native.py intuit-report "$run/exports/final.zip" > "$run/intuit-results.json"
~~~

The [comparison](scripts/intuit_study.py) checks the worker's checkpoint hash, server command, FULL graph replays, scheduler returns, draft evidence, isolation and suffix recovery. Every output ID and stop must match ordinary Mini, including warmups. Prompt answers must also agree across jobs. Timed batches use greedy decoding, TP1, BF16 KV, 4,096 context, natural EOS, the manifest caps and no prefix cache or response reserve. The two held-out cases enter the timed device runs.

Read `paired_total_speedup` as original seconds divided by Intuit seconds. Above 1 favours Intuit. Decode and throughput ratios are Intuit divided by original. For the first-token ratio, lower is better. Each batch has one vote. The 95% interval resamples 12 prompt groups at one client or six mixed groups at two clients, keeping repeats together. It describes this small suite. Check fully completed batches, capped counts, memory and both launch orders before changing defaults.

Acceptance counts come before EOS or length trimming. `emitted_per_step` uses actual tokens after the first token. At two clients the counters describe the whole batch. Use the serial results for per-prompt conclusions. The export contains paired measurements and summary statistics. Private token arrays and worker traces stay on the host.

## CPU checks

The [paired CPU diagnostic](scripts/intuit_cpu.py) replays ten development trajectories from the [earlier CPU study](DSPARK-DESKTOP.md#real-weight-cpu-observations). Set `history` to its directory containing `study/` and `greedy/`, `inputs` to the locked input file, and `site` to a verified plugin site. Use the CPU PyTorch environment and fresh private output paths.

~~~bash
python -m scripts.intuit_cpu --checkpoint "$INKLING2_MINI_CHECKPOINT" --native "$inputs" \
  --output "$run/prefixes" capture --history "$history"
python -m scripts.intuit_cpu --checkpoint "$INKLING2_MINI_CHECKPOINT" --native "$inputs" \
  --output "$run/paired-cpu.json" compare --prefixes "$run/prefixes" --site "$site" \
  --original "$INKLING2_DSPARK_CHECKPOINT" --intuit "$INKLING2_INTUIT_CHECKPOINT"
~~~

The CPU target reproduced all 113 saved IDs. Both drafters then saw identical prefixes. The scorer hides all target features from the anchor onward and counts only consecutive matches. The windows overlap and cover early reasoning only. The two held-out prompts were excluded.

| Check | Original | Intuit |
|---|---:|---:|
| Correct next token across 103 prefixes | 92 | 95 |
| Correct token ranked second | 7 | 5 |
| Consecutive matches across 44 complete seven-token windows | 219 / 308 | 217 / 308 |
| Prefixes with a draft ID difference against independent CPU arithmetic | 1 | 1 |

The original SQL case first diverged at proposal three after one accepted token. Intuit's clock case diverged at proposal four after two accepted tokens. Both differences were in already rejected suffixes. Neither changed the observed accepted prefix. This screen cannot predict full-response acceptance or MI210 speed.
