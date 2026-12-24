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

The 12,427,241,984-byte draft, tokenizer and staged CPU controls for layers 0 and 5 passed local validation. The independent control reproduced both layer fingerprints. Saving and restoring their two independent GDP and sparse states reproduced the original convolution, recurrent memory, FP8 cache, index bytes and reference rows. These two layer inputs were synthetic.

## Real trace

On 22 December, local source `3ba8a27262e0b8bc99b199ce75ab752d09d9e9c6` completed the default trace on Windows with Python 3.14, PyTorch 2.16.0+cpu and eight threads. The run overlapped separate core staging with the live route fetches. The 17 new shared ranges and 1,027 routed ranges totalled 38,046,953,850 bytes. All 224 layer comparisons matched across the four positions. The three greedy IDs matched the independent scan. Maximum absolute log-probability differences over 262,144 rows were 0.000063919, 0.000002454 and 0.000006585 nat, rounded up.

| Artifact | SHA256 |
|---|---|
| Private manifest | `10c938d36dd6e880bd044d0977bebf0a713079259327ec25874934f987cd9a67` |
| Private BF16 history file | `179d3f14c235a1ad00c46626e978b3896fa31ba71f6c89c90495b169f38b9829` |
| Installed wheel with optional token checkpoints | `9216f3634e50d54e601ba43aa36603c059a61927c3c13a5220dd5588850c888e` |

On 22 December a fresh process using the installed wheel repeated all four positions in 483 seconds with eight CPU threads, zero download budget and no resume state. The full manifest matched the original, including all 1,044 range digests, routes, decisions and scores. The recomputed BF16 hidden rows exactly matched the saved tensor. M3.2 can use this private fixture for speculative replay. Acceptance and device parity remain unmeasured.

Local build `470a72ca3acb7bb01c8c772fe388c1315546eca6` used source tree `0100f6f508b04d4a943b03d2a413dabda82aec35` under src. Ruff, formatting, source and wheel builds, archive notices, dependency-free imports, repository hygiene and static vLLM 0.35.0 checks passed. All 17 new tests passed. Windows CPU results were 757 passed, six Linux skips and one failure launching the container-context test because Bash was unavailable. Draft CPU had 475 passes and one glibc-only skip that kept the tier incomplete. The [Linux implementation checks](https://github.com/n1024829/vllm-mi250/actions/runs/51186490863) passed on published commit `a40e874574d1ba4e0a74c922b4217dc6622f774d` with the same source tree. The pinned runtime was unavailable locally.
