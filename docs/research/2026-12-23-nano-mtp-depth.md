# M2.36 · Offline Nano depth study · 23 December 2026

The [depth-one study](2026-12-20-nano-mtp-replay.md) visited 187 windows, accepting 125 proposals. Its visited positions depend on the chosen depth. Applying that acceptance ratio to later draft positions or counting every possible start would bias a depth comparison. The pinned vLLM dynamic scheduler chooses depth from batch-size ranges. The existing Mistral 5 cost helper takes externally supplied conditional rates. The [CPU study](../../src/vllm_cdna2/models/mistral5_nano/mtp_depth.py) instead evaluates how learning those rates online changes the positions visited as requests finish and refill.

## Offline reproduction

Use the existing private M2.2 capture, sealed CPU kit and full draft with Tekken. Use the same pinned CPU environment as M2.2 with no visible device. No target checkpoint or network access is needed. Keep all reports outside Git.

~~~sh
python -m pytest --tier draft_cpu tests/draft_cpu/test_nano_mtp_depth.py
module=vllm_cdna2.models.mistral5_nano.mtp_depth
python -m "$module" "$DRAFT_ROOT" "$KIT" "$CAPTURE" "$PRIVATE/serial.json"
python -m "$module" "$DRAFT_ROOT" "$KIT" "$CAPTURE" "$PRIVATE/simulation.json" --costs "$COSTS"
~~~

The runner requires the published hidden-file hash, rechecks all five continuations and the 0.10 nat score limit, then reproduces the proposal and acceptance counts for each prompt at depth one. At each possible start the first KV row uses a teacher state and survives rollback. Later draft rows are provisional. A contiguous match emits the accepted prefix plus one target correction or bonus. Serial output assigns every round unit cost, including a target-only tail. Its tokens per unit are tokens per round. Seeds are excluded.

An optional JSON object maps consecutive live batch sizes starting at "1" to four positive costs in a common time unit, ordered by draft depth 0 through 3. Include the whole batch with drafting, padded verification and recovery. The largest batch size is the simulated slot limit. A synthetic sensitivity input could be `{"1":[1,1.2,1.5,1.9],"2":[1.5,2.1,2.9,3.7]}`. These are assumptions. No timing data was collected.

Each round uses a common maximum depth, clipped per request to leave room for the bonus. With a uniform Beta(1,1) prior per position, estimate conditional acceptance from matches and reached positions. A rejection censors later positions. Sum the successive survival probabilities plus one guaranteed token, add across live requests and choose the highest expected tokens per cost, preferring shallower ties. Compare against every fixed depth on identical FIFO traffic. This pooled policy can stay at depth zero without observing new evidence. It is a sensitivity study, with no deployment recommendation.

The offline opportunity scan stops at the first mismatch for each starting position. Only the first teacher row survives. For seven immediate misses, this takes seven draft calls instead of 18. The simulator still charges the full scheduled width, including discarded proposals. This saves CPU replay work without assuming any device timing gain.

## Checks and limits

[Forced tests](../../tests/draft_cpu/test_nano_mtp_depth.py) compare fixed schedules to the original greedy replay, preserve teacher state through rejected suffixes, and check all accepted prefixes against serial native convolution and FP32 GDP with poisoned discarded storage. A separate sampler uses pure conditional probability callbacks and two independently seeded, request-local generators. Cancelling discards tentative draws. On rejection only proposal draws through the rejected position survive. Interleaving four requests must reproduce serial draws and decisions. Mixed speculative metadata must fail the existing target graph slot check.

The private capture was unavailable during development. Synthetic inputs give no acceptance or speed evidence. CPU tooling requires zero GPU minutes. [M2.2](https://github.com/n1024829/vllm-mi250/pull/14) must first demonstrate depth-one rollback, real acceptance, late rejection and speed in both orders against the fastest qualified eager target. Keep deeper hardware experiments, graph replay and optimised prefill combinations disabled. A future depth change needs its own device gate and numerical review. To roll back omit this offline study and restart the eager target with fresh caches.
