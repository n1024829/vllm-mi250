# Flash prefill components on one MI210

## Scope and controls

On 31 December 2026 job 13271 exercised the eight-row bucket on code (7 + 1) and French (1 + 5 + 1), including one decode row each. The two slots have independent recurrent state and sixteen cache positions each. Inputs are post-convolution layer-zero GDP for five heads, layer-five attention for 32 heads and teacher-forced MTP routes for rank-zero W1. These components consume independently prepared inputs. Their event times exclude projections upstream, scheduling, tokenization and target decoding. Serving remains disabled.

Against the chronological CPU path all five launches matched GDP output, FP8 cache, grouped slots and W1 exactly. The inactive slot stayed unchanged. Maximum relative L2 was 1.749e-7 or less for recurrent state and 1.271e-5 or less for attention. Peak allocated and reserved bytes were 377,784,320 and 404,750,336. This covers the component fixture only.

## Diagnostic timings

Twenty event pairs per component on seven live rows. Cells give median microseconds with minimum and maximum. The second sweep reverses the order. Recurrent state and cache reset outside the event pair.

| Component | Forward | Reverse |
| --- | ---: | ---: |
| GDP | 103.04 (88.80–111.20) | 105.04 (81.60–111.20) |
| Attention | 233.12 (211.84–262.72) | 235.44 (207.52–266.88) |
| Grouping | 226.24 (217.12–347.68) | 224.56 (218.72–229.92) |
| W1 | 79.84 (78.88–92.96) | 80.32 (79.36–91.36) |

## Reproduction

Run the Flash `check_prefill` module with two `--history` groups in the order below. Use the CPU `State` for rollback. Job 13271 used `ef386b251005245e6ad63f94098cb4e7022ba26b`, wheel SHA256 `fafe41dc4adb756ef57340c50247170b6780320f517ffb8e06301b1e14c85bf0`, runtime SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and checkpoint `418b84aa0a1f4c912fe220f544f515a44b259389`.

| Fixture | Manifest SHA256 | Layer input SHA256 |
| --- | --- | --- |
| Code | `b629e468971f7171375f76e028626a54a6d9f5247825f9976969085b6ae8c620` | `dc13ebe1b4c45916af36491e1a2843ebd4b1d157f2a73ccd5927e9eb60582ff8` |
| French | `d681a8a5b310bfea9822d500682ac52314a9f494b2df0b1dbc32fb96d802757f` | `b8ab9d3c0263e4c75e4b691c6408e95e3fd1cd401629db682e76e19d4ffe4fad` |

## Private pools and combined replay · 1 January 2027

Job 13275 repeated all five checks with identical errors at `efc69a268344d40e597fe0ef7fc0f67f9c06b402` using wheel SHA256 `7a82a82360a87d3136ed3979de299e47a81c2b976d826f0a4edc8bae535d05d0`. Image, device, inputs and memory peaks stayed the same. The four captures in dependency order took 595.36 µs (589.28–608.00) and 594.80 µs (586.88–608.48) when measured last and first respectively. These exclude input copies and reset.

| Private graph pool | Allocated bytes | Reserved bytes |
| --- | ---: | ---: |
| GDP | 5,120 | 23,068,672 |
| Attention | 131,072 | 2,097,152 |
| Grouping | 6,144 | 2,097,152 |
| W1 | 0 | 0 |

The allocator snapshots cover private segments after replay. W1 uses preallocated buffers. Its weights and output remain part of overall memory.

## Rejected stable packing · 1 January 2027

Job 13279 compared the original grouping with a stable sort and segment gather at `8d68128c9d96786bebe76c5eae15fa84ae4abe18`, same device, inputs and runtime, wheel SHA256 `e88c207552af4768bd2199ed94ec46167fe07365404f42d2f263d4548495c376`. The hypothesis was that avoiding the 80 by 80 sort would reduce combined replay time. The four fresh processes ran in the order shown. Every numerical check and both overall memory peaks matched 13271. Each entry gives median µs (min–max) over 20 replays.

| Process | Grouping forward | Grouping reverse | Combined forward | Combined reverse |
| --- | ---: | ---: | ---: | ---: |
| Original 1 | 223.52 (214.72–244.16) | 223.36 (212.48–237.28) | 586.48 (578.72–596.48) | 588.88 (577.28–595.68) |
| Stable 1 | 217.36 (174.40–283.52) | 206.16 (172.48–289.76) | 636.40 (607.36–644.48) | 635.52 (623.36–647.20) |
| Stable 2 | 226.24 (177.44–329.28) | 209.92 (171.52–286.08) | 637.92 (611.52–650.88) | 635.52 (629.28–641.12) |
| Original 2 | 224.08 (215.68–248.00) | 222.08 (213.28–243.52) | 590.40 (583.36–606.40) | 592.48 (585.76–600.48) |

Isolated grouping was variable. Combined replay slowed in both orders. Removed the experiment and restored the exact source and tests from 13275. Long contexts, held-out workloads and integrated time to first token remain open.
