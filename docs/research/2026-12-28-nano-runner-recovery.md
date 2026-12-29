# Standalone Nano campaign recovery

This is an offline controller check for #106. It incorporates the trial timestamp and HTTP replay
checks from the unmerged #27 at `1b8fc25`. Run the following in a CPU test environment.

```sh
python -m pytest --tier cpu tests/cpu/test_nano_4k.py tests/cpu/test_nano_performance.py tests/cpu/test_nano_layout_qualification.py
```

- A timeout, interrupt or crash may leave a valid-looking receipt. Stop on the process failure.
  Signal the isolated worker group, reap its leader and clean up any remaining group members even
  if the leader exited first. Restore the controller's previous termination handler.
- Reject missing, truncated and stale campaign receipts. Compare the run ID, arm and kit with
  the launch. The run ID is the fresh output directory name. Use a distinct ID for each retry.
  Keep the failed directory untouched. The test retries from verification, then checks that
  both fresh eager reports equal the pre-fault eager control.
- Require the observed prompt length and elapsed interval from first to last token to reproduce
  the two recorded rates. Wall time includes final synchronisation. A pass digest must be a
  SHA-256 string. Boolean values cannot stand in for timings or numeric errors.
- Fail on transport errors, unexpected HTTP status or incomplete JSON. Close each connection.
  On the expected 4097-token rejection, require the 4096 limit in the reason, then replay
  English and code against the same server. Validate both batches and the chat response
  against their controls again at the campaign boundary.

The entry-point checks run the actual receipt writers for verification, campaign measurement,
HTTP and rejection with synthetic engine and transport inputs. Linux tests start an isolated
group with a TERM-resistant member, both with a live leader and after its exit. The controller
defers additional SIGTERM during cleanup, finishes the group kill and wait, propagates the
interrupt and restores the previous handler. As with other PID-based cleanup, a small group
ID reuse window remains after the last group member exits.

The pinned vLLM 0.35 renderer's `_token_len_check` was also exercised offline on 4,097 input
tokens with one output token reserved. The HTTP guard accepted its 4,096-limit error and
rejected a 2,048-limit error. This isolated check used a stand-in validation exception.
Both campaign and layout workers use the same length guard.

The checks exercise process, request and receipt failures without a device or model.
They do not establish device reset, live HTTP recovery or a performance result. For those claims
use a fresh MI210 campaign. Roll back by discarding the failed worker, clearing campaign flags
and rebuilding the preceding controller and worker together. Preserve old evidence separately.
Earlier receipts lack the run ID, replay or last-token timestamp and cannot qualify a new run.
