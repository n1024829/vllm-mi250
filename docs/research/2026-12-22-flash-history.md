# M3.1 · Flash target histories · 22 December 2026

[The CPU runner](../../src/vllm_cdna2/models/mistral5_flash/history.py) builds a short greedy text history for M3.2. It leaves the [synthetic controls](2026-12-19-mistral-5.md) intact. It runs without device access. No serving registration, checkpoint, precision or runtime change. M3.1 requires zero GPU minutes. Device parity, memory fit, MTP acceptance, performance and deployment rollback remain open under M3.2.

## Reproduction

Install CPU PyTorch and the project draft and mistral5 extras from the checkout. Set FLASH to the private directory containing the pinned Flash headers, index, params, sample, draft and full-draft directories. Its parent must contain tekken.json. Set PRIVATE to separate private scratch space. Use the same PyTorch build and thread count for reproduction. All raw inputs, tokens, states and reports stay outside Git.

The default prompt is the digit 1 after BOS. Three greedy decisions need four input positions. Allow up to 26,032,927,098 bytes of previously unstaged text layers after reusing the locked samples and up to 4,211,343,360 routed bytes per position. The cap covers unique payload reservations per invocation, including the full extent of incomplete core ranges. HTTP overhead and retries are additional. No downloads occur without a positive budget.

~~~sh
module=vllm_cdna2.models.mistral5_flash.history
python -m "$module" "$FLASH" "$PRIVATE/flash-history" --threads 8 \
    --fetch-target-bytes 42878300538 --resume "$PRIVATE/flash-progress"
sha256sum "$PRIVATE/flash-history/manifest.json"
~~~

Restart an interrupted run with identical inputs and the same private progress directory. The runner validates the last completed token, both CPU states, generation settings, local code hashes and previously used target ranges before continuing. It keeps two alternating state slots. Use a fresh output directory if final publication was interrupted. Only resume local checkpoints you trust. Keep one writer per cache and progress directory. With a separate core stager already running, use `--wait-core-seconds 1200` to wait for verified sidecars as each layer is needed. The reader then only needs the expert budget of 16,845,373,440 bytes for these four input positions.

Record the printed manifest digest independently as EXPECTED. Start a new process without the resume directory or any download allowance.

~~~sh
python -m "$module" "$FLASH" "$PRIVATE/flash-history" --threads 8 --verify "$EXPECTED"
~~~

The cold check replays every input, compares the full manifest and reloads the safetensors payload. A failed check invalidates the fixture. Stop, keep diagnostic files private and return to the existing synthetic controls. Revert the CPU tooling to roll back.

## Evidence contract

- Verify the model revision, sample range checksums, all 13 headers, the tensor index, full draft segment hashes and Tekken digest. Fetch only pinned HTTP byte ranges. Local checksums bind new ranges to the trace. They cannot authenticate complete publisher shards.
- Preserve [publisher arithmetic](../decisions/0001-preserve-publisher-precision.md). Compare prepared projections and mapped experts with unprepared projections and independently decoded packed CPU experts. Run separate recurrent states and compare sparse attention against the full chronological prefix. The paths share CPU routing, GDP and residual primitives. This tests internal consistency and cannot establish parity with an external serving implementation.
- Require identical ordered routes and finite, equal residuals at every physical layer. Require identical next-token IDs and maximum absolute log-probability error of at most 0.0001 nat across the entire vocabulary against a separate matrix-vector scan with double-precision log normalisation. Stop on drift, premature EOS or more than 64 input positions.
- The manifest binds zero-based input positions, next-token positions, IDs, scores, route digests, hidden fingerprints and source range digests. For M3.2 use the verified history returned by `run(..., expected=...)` with its tokens and prompt length. Hidden row i consumes token i and predicts token i+1 after the prompt. This fixture alone measures no acceptance rate.

## Desktop preparation

The 12,427,241,984-byte draft, tokenizer and staged CPU controls for layers 0 and 5 passed local validation. The independent control reproduced both layer fingerprints. Full-history evidence and cold reproduction are separate gates.
