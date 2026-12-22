# Nano optimisation screen on one MI210 · 20 December 2026

**Select graph replay plus prefill for 4K qualification.** The combined build decoded at 13.039–13.061 tokens/s on the two 64-output prompts across both launch orders, 4.52–4.80× the paired eager medians. The 62- and 63-token prompts reached first token in 0.765–0.790 seconds, a 65.7–67.0% reduction. These are short-input results. This session did not exercise the optimisations at 4,096 tokens or over HTTP.

## Reproduction and scope

The [integration plan](2026-12-20-nano-screen-integration.md) records the exact checksums and branches under test. The `screen-all` campaign used the integrated wheel at `03a6a15`, one AMD Instinct MI210, stock vLLM 0.35.0, ROCm 10.1, Triton 3.8.0, BF16 TP1, two request slots, a 4,096-token limit and 512 scheduled tokens per step. The vLLM host was eager with prefix caching and speculation off. The plugin enabled `VLLM_CDNA2_NANO_4K=1`. In order, the two bits below set `VLLM_CDNA2_NANO_GRAPH_4K` and `VLLM_CDNA2_NANO_PREFILL_4K`.

Each of eight fresh engines passed 40 short decisions, the same 320 extended decisions across five prompts and two eight-token continuations from longer prefixes. All eight extended token, log-probability and stop digests were identical. Maximum absolute extended log-probability difference from CPU was 0.000284106 nats against a 0.10 limit. Independent replay of the checks on the saved receipts confirmed all 96 timing trials, both orders, model identity and expected per-trial dispatch. Each graph-enabled engine made 420 body replays during timing. Each prefill-enabled engine recorded 240 optimised calls. Disabled paths had zero deltas. No timed capture, rejection, repair or Mini fallback occurred.

## Session cost and memory

Verification took 277.9 seconds. The entire measured queue took 80.2 minutes, including 41.3 minutes loading eight engines. Each restart provided a fresh comparison. The host retained the pinned image and both target checkpoints. The separate Mini draft was unnecessary. The run clock started at 17:14:23 UTC. The controller exited successfully by 18:39:10 UTC. After retrieval and a graceful provider stop, WiLine showed Stopped by 18:42 UTC, about 88 minutes into the 120-minute window. Raw evidence remains outside Git.

| Launch | Flags | Worker (s) | Load (s) | Host capture (s) | PyTorch peak (GiB) | Free at end (GiB) |
|---|---|---:|---:|---:|---:|---:|
| eager-1 | 00 | 740.3 | 350.8 | 0 | 54.16 | 5.12 |
| graph-1 | 10 | 448.1 | 302.4 | 0.571 | 54.24 | 4.91 |
| prefill-1 | 01 | 721.9 | 342.5 | 0 | 54.16 | 5.11 |
| combined-1 | 11 | 431.8 | 299.0 | 0.524 | 54.24 | 4.91 |
| combined-2 | 11 | 420.5 | 286.4 | 0.526 | 54.24 | 4.91 |
| prefill-2 | 01 | 655.5 | 296.6 | 0 | 54.16 | 5.11 |
| graph-2 | 10 | 445.0 | 300.4 | 0.521 | 54.24 | 4.91 |
| eager-2 | 00 | 670.0 | 299.6 | 0 | 54.16 | 5.12 |

## Interpretation and next gate

- Graph alone improved decode by about 4.5–4.8× on the 64-output trials. Adding prefill kept decode within 0.3% of graph alone on those prompts.
- Prefill alone cut time to first token by 47–51% on the extended inputs. On the short prompts its first launch lost 11–12% in decode relative to eager. That loss did not repeat. Those short prompts bypass the prefill kernels. The run cannot establish the cause of that variation.
- Compare each candidate against eager with the same order suffix. Graph-only first-token differences on the extended prompts varied from 0.4% to 16.3% even though graph replay targets decode. Avoid attributing every first-token change to a specific kernel.
- Run `qualify-combined` next under separate approval. Allow 120 minutes including startup and shutdown. Require two clean passes on each direct engine, 4,088 + 8 equality alone and with a peer, HTTP, rejection of 4,097 input tokens, cancellation, recovery and stable memory. The [previous 4K result](2026-12-20-nano-4k-mi210.md) used eager execution. No extrapolation of the short timings establishes 4K latency.
- Keep both optimisations opt-in and production on Mini. Verify realistic long-prompt quality, load limits and deployment rollback before promotion. Clear both flags and the Nano profile and verify Mini health on rollback. MTP remains deferred.

## Per-launch measurements

Each value is the median of three trials with minimum–maximum in parentheses. English and code use 6 and 7 input tokens respectively with 64 output tokens. Extended English and code use 62 and 63 input tokens with 8 output tokens. Warm decode excludes the first token. Effective prompt rate divides input length by time to first token and includes scheduling. Total time covers the request with the engine already loaded.

### English

| Launch | Decode (tokens/s) | First token (s) | Effective prompt (tokens/s) | Total (s) |
|---|---:|---:|---:|---:|
| eager-1 | 2.720 (2.666–2.881) | 2.061 (1.886–2.153) | 2.911 (2.787–3.181) | 25.052 (23.926–25.787) |
| graph-1 | 13.048 (13.030–13.049) | 1.626 (1.596–1.637) | 3.689 (3.665–3.759) | 6.455 (6.431–6.465) |
| prefill-1 | 2.407 (2.377–2.649) | 2.276 (2.111–2.277) | 2.636 (2.635–2.843) | 28.455 (25.895–28.782) |
| combined-1 | 13.061 (13.059–13.069) | 1.668 (1.644–1.670) | 3.598 (3.593–3.649) | 6.488 (6.469–6.493) |
| combined-2 | 13.039 (13.037–13.063) | 1.635 (1.633–1.667) | 3.669 (3.599–3.675) | 6.468 (6.455–6.499) |
| prefill-2 | 2.796 (2.783–2.807) | 1.965 (1.932–1.978) | 3.054 (3.034–3.106) | 24.511 (24.376–24.601) |
| graph-2 | 13.076 (13.024–13.081) | 1.825 (1.626–1.830) | 3.287 (3.278–3.689) | 6.647 (6.445–6.663) |
| eager-2 | 2.736 (2.732–2.755) | 1.992 (1.984–2.021) | 3.012 (2.968–3.025) | 25.048 (24.853–25.049) |

### Code

| Launch | Decode (tokens/s) | First token (s) | Effective prompt (tokens/s) | Total (s) |
|---|---:|---:|---:|---:|
| eager-1 | 2.889 (2.844–2.898) | 2.122 (2.117–2.145) | 3.300 (3.264–3.307) | 23.925 (23.853–24.293) |
| graph-1 | 13.047 (13.010–13.072) | 2.096 (1.854–2.163) | 3.340 (3.237–3.775) | 6.938 (6.674–6.991) |
| prefill-1 | 2.538 (2.401–2.778) | 2.494 (2.289–2.580) | 2.806 (2.714–3.058) | 27.407 (24.966–28.739) |
| combined-1 | 13.060 (13.053–13.067) | 1.909 (1.873–1.929) | 3.667 (3.628–3.737) | 6.733 (6.700–6.751) |
| combined-2 | 13.058 (13.054–13.067) | 1.906 (1.886–1.924) | 3.673 (3.638–3.712) | 6.732 (6.708–6.749) |
| prefill-2 | 2.747 (2.613–2.790) | 2.233 (2.205–2.248) | 3.135 (3.115–3.175) | 25.135 (24.816–26.355) |
| graph-2 | 13.040 (13.039–13.058) | 1.875 (1.874–1.882) | 3.733 (3.719–3.734) | 6.707 (6.706–6.707) |
| eager-2 | 2.740 (2.726–2.742) | 2.232 (2.229–2.258) | 3.136 (3.100–3.141) | 25.248 (25.205–25.336) |

### Extended English

| Launch | Decode (tokens/s) | First token (s) | Effective prompt (tokens/s) | Total (s) |
|---|---:|---:|---:|---:|
| eager-1 | 3.309 (3.277–3.326) | 2.244 (2.239–2.256) | 27.626 (27.484–27.697) | 4.360 (4.343–4.392) |
| graph-1 | 13.115 (13.115–13.117) | 2.235 (2.217–2.327) | 27.740 (26.646–27.966) | 2.769 (2.751–2.861) |
| prefill-1 | 3.061 (3.032–3.070) | 1.138 (1.130–1.140) | 54.489 (54.372–54.869) | 3.427 (3.410–3.447) |
| combined-1 | 13.144 (13.135–13.158) | 0.765 (0.765–0.767) | 81.027 (80.847–81.048) | 1.298 (1.298–1.299) |
| combined-2 | 13.120 (13.069–13.161) | 0.768 (0.765–0.777) | 80.772 (79.839–81.047) | 1.300 (1.299–1.312) |
| prefill-2 | 2.934 (2.925–2.961) | 1.162 (1.117–1.163) | 53.371 (53.307–55.487) | 3.548 (3.482–3.556) |
| graph-2 | 13.194 (13.175–13.226) | 1.948 (1.946–1.954) | 31.832 (31.737–31.859) | 2.478 (2.475–2.485) |
| eager-2 | 3.099 (3.089–3.160) | 2.327 (2.307–2.347) | 26.642 (26.419–26.872) | 4.566 (4.543–4.613) |

### Extended code

| Launch | Decode (tokens/s) | First token (s) | Effective prompt (tokens/s) | Total (s) |
|---|---:|---:|---:|---:|
| eager-1 | 3.267 (3.228–3.313) | 2.294 (2.271–2.309) | 27.466 (27.287–27.735) | 4.414 (4.407–4.478) |
| graph-1 | 13.098 (13.083–13.098) | 1.995 (1.994–2.118) | 31.575 (29.740–31.600) | 2.530 (2.528–2.653) |
| prefill-1 | 2.777 (2.720–3.201) | 1.210 (1.144–1.222) | 52.083 (51.537–55.069) | 3.731 (3.331–3.796) |
| combined-1 | 13.157 (13.154–13.164) | 0.787 (0.786–0.788) | 80.087 (79.981–80.174) | 1.319 (1.318–1.320) |
| combined-2 | 13.112 (13.108–13.158) | 0.790 (0.788–0.802) | 79.716 (78.509–79.912) | 1.324 (1.320–1.337) |
| prefill-2 | 3.072 (3.034–3.156) | 1.151 (1.144–1.181) | 54.752 (53.358–55.060) | 3.423 (3.369–3.488) |
| graph-2 | 13.178 (13.154–13.179) | 1.990 (1.987–1.997) | 31.661 (31.550–31.700) | 2.521 (2.519–2.529) |
| eager-2 | 3.214 (3.118–3.228) | 2.364 (2.317–2.410) | 26.648 (26.143–27.190) | 4.542 (4.485–4.655) |
