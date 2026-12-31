# Ordered Nano convolution and gated RMS in the packed 4K graph

**Retain for 4K experiments.** The 3,968-token prompt with 128 outputs decoded at 14.38–14.41 tokens/s on one MI210. The two orders improved decode by 14.84% and 14.31% and cut median elapsed time by 1.33 and 1.28 seconds. Time to first token changed by less than 0.14% on either input. Most of the boundary request is prompt processing, so its faster seven decode intervals reduced total time by only about 0.5%.

## Method

Job 12888, 29 December 2026 UTC, tested [02fb84a](https://github.com/n1024829/vllm-mi250/commit/02fb84a) with the #207 signed prefill helper and #240 packed attention. Use one TP1 request, 4,096 context, 512-token chunks and `wide16_expert128_qkv`. A repeats the retained job 12833 path. B uses [the scoped pair](../../scripts/nano_long_fusion.py) on the same one-row graph. Both keep the same prefill kernels and the same 2,048-key packed attention. The wrapper manages one fresh graph and invalidates it on exit. No change to serving flags.

Private integration `836995e8eaaa73b0aaa55e8ae3a45702f5ebfe4c`, image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA256 `002a706b68e499129161f69bf73841353768c8f8a92d74784761a805cc7d9c80`. The default profile uses checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and scalar indexing. No prefix reuse or speculation. Slurm reported exit code zero and no visible overlapping allocations on the node.

## Checks before timing

Each fresh worker passed five short controls. A separate audit compared the pinned #240 records for each prompt and required matching decisions, stops, scores, top two, routes, residual and recurrent histories, sparse indices and attention outputs. Both arms also matched the BF16 convolution and readout words at all seven and 127 decode steps. The candidate recorded 32 calls of each fused kernel per warm-up and capture. The control recorded none.

Each audit counted 640 signed projections and 448 streamed expert projections. The eight attention layers dispatched the expected unpack and packed products in warm-up and capture, with matching assembly and zero spills. The scored requests replayed the body and head six or 126 times after warm-up. Check the ordered path again after removing the wrapper. Reject changed bank contents, hooks left installed, recapture or a changed timed output.

## Timings

Run fresh A1 B1 B2 A2 workers. Reset request state, warm once per input and arm, then measure three unscored requests with fixed output caps and EOS ignored. Preserve graph identity throughout the measured trials. Report median (minimum–maximum) and maximum memory. Prompt rate divides input length by time to first token. Decode divides the number of outputs after the first by the first-to-last interval.

| Input | Arm | TTFT (s) | Prompt tokens/s | Decode tokens/s | Elapsed (s) | Peak MiB | Reserved MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4088 | A1 | 17.192 (17.186–17.196) | 237.784 (237.727–237.869) | 12.641 (12.634–12.645) | 17.746 (17.740–17.750) | 55217.09 | 55486 |
| 4088 | B1 | 17.170 (17.168–17.173) | 238.092 (238.041–238.115) | 14.332 (14.326–14.334) | 17.658 (17.657–17.662) | 55217.09 | 55486 |
| 4088 | B2 | 17.168 (17.164–17.172) | 238.123 (238.068–238.174) | 14.349 (14.343–14.351) | 17.655 (17.652–17.660) | 55217.09 | 55486 |
| 4088 | A2 | 17.188 (17.184–17.193) | 237.843 (237.772–237.897) | 12.578 (12.571–12.581) | 17.744 (17.740–17.750) | 55217.09 | 55486 |
| 3968 | A1 | 16.702 (16.699–16.702) | 237.578 (237.578–237.615) | 12.521 (12.521–12.523) | 26.844 (26.842–26.845) | 55217.09 | 55642 |
| 3968 | B1 | 16.684 (16.683–16.685) | 237.838 (237.818–237.846) | 14.379 (14.376–14.380) | 25.516 (25.515–25.519) | 55217.09 | 55642 |
| 3968 | B2 | 16.678 (16.677–16.679) | 237.921 (237.910–237.927) | 14.405 (14.404–14.407) | 25.494 (25.493–25.495) | 55217.09 | 55642 |
| 3968 | A2 | 16.695 (16.694–16.705) | 237.681 (237.535–237.690) | 12.601 (12.600–12.601) | 26.773 (26.773–26.784) | 55217.09 | 55642 |

The 4,088 + 8 boundary gained 13.38% and 14.08% in decode. All four decode ranges separated. Both inputs cleared the [registered gates](https://github.com/n1024829/vllm-mi250/issues/280) of higher median decode, at most 5% TTFT regression, at most 4 MiB extra peak, no elapsed regression on the longer generation and at most 1% on the boundary. Neither peak allocation nor reservation increased.

Roll back by removing the scoped pair and recreating the graph. The A2 process independently restored the control. This comparison excludes grouped expert repair, concurrent execution and speculative decoding. It does not qualify a serving default.
