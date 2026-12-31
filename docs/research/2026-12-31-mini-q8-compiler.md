# Mini Q8 with the stock MI210 compiler · 31 December 2026

**Advance Q8 with compile-time V strides (Q8v) on the stock compiler.
Keep full scratch clearing available.** Q8v eliminated the two scalar
register spills and matched Q16 bitwise. With full clearing it passed
the 5% component screen in all 17 compact cases and 16 of 21 cases with
a long reservation. The five misses all had at most 4,096 live positions.
For one and two readers, keep the original split count. Doubling it
never cleared the screen against the same Q8v with either clearing method.

The [plan for job 13046](https://github.com/n1024829/vllm-mi250/issues/316#issuecomment-8227663026)
specified the [isolated probe](../../scripts/mini_reader_q8.py) on one MI210.
These are synthetic full-attention timings with BF16 operands and FP32
accumulation. No model was loaded. The two compiler modes ran in separate
processes. All comparisons below are paired **within** a mode.

Near 256K, stock Q8v with selective clearing cut median total component
time against Q16 by 32.9% for one reader, 29.8% for two, 39.1% for four
with private pages and 49.7% for four with a shared prefix. All 24 pairs
favoured Q8v in each case. The four-reader comparison includes a change
to grid ordering. The clearing comparisons below hold that order fixed.

## What to do about clearing

Both kernels write live partials. Ordinary clearing first zeroes the
whole partial buffer. Selective clearing zeroes only the suffix that each
row will leave unwritten. Both initialise all log masses. At 4,088 past
tokens and eight new queries, each live row fills 64 tiles. The compact
table reserves 64 tiles, while the long table reserves 4,109. Selective
clearing therefore still visits 4,045 tiles per row on the long table.

| History and reservation | Stock Q8v full → selective, ms | Paired time change |
|---|---:|---:|
| One reader, 4,088 past, 128 pages | 0.0625 → 0.0558 | −10.8% |
| One reader, 4,088 past, 8,217 pages | 0.4864 → 0.6120 | +26.0% |
| Two readers, 4,088 past, 8,217 pages | 0.8476 → 1.4481 | +70.3% |
| Four readers, 4,088 past, 8,217 pages | 1.7689 → 3.1119 | +75.8% |
| Four readers, 8,192 shared pages and private tails | 8.1234 → 6.9599 | −14.3% |

Times and percentages here use the direct full versus selective pair.
At four readers with 4,088 past tokens the reader alone stayed near
0.142 ms across both reservations. The large regression appears when
scratch preparation is included. No cache or bandwidth counters were measured.

- On the compact table the first tested passing dense histories were
  2,048 past tokens for one and two readers and 3,072 for four.
- On the long table selective clearing first passed at 131,072 and 196,608
  past tokens for one and two dense readers respectively. Both dense
  four-reader endpoints near 256K passed. At 8/1 live queries in two
  slots the saving was just 1.2% even near 256K.
- Selective clearing passed against ordinary clearing on 11 of 17 compact
  and 12 of 21 long reservations. Keep ordinary clearing on short histories
  with long reservations.
  Reject an unconditional switch or a threshold based on past tokens alone.
  The observed points do not establish a production policy.

## Compiler and correctness

Only the three V strides became compile-time arguments. Q8 already
specialized the matching K strides. The interleaved page, token and head
strides are 65,536, 256 and 8,192 elements. The score calculation, casts,
softmax, merge, masks and data are unchanged. Offline, simplifying the
single-tile index instead raised the scalar spill count to three. A trial
to specialize token count conflicted with the existing no-specialization
annotation and was dropped before device work.

Each pass began with the five reduced fixtures, both head slices, original,
changed and restored pages, instrumentation checks and the independent
FP64 comparison from [the first study](2026-12-29-mini-reader-mi210.md).
The original stock Q8 was an untimed control. All 240 reduced comparisons
and 856 full-size slice records across 152 case runs had empty differences.
All 33 logical Q16 output digests matched across processes, including eight
retained from job 12895. Five histories also matched across reservations.
The checks covered partials, masses, merged output, LSE, gated BF16,
poison, remapping, leakage, stale replay, shrink and reference restoration.
The [earlier exact failures](2026-12-29-mini-reader-mi210.md#what-diverged) stand.

All 39 distinct saved code objects passed digest checks and repeated within their
mode. The uninstrumented readers used 48 static BF16 MFMA instructions
(32×32×8 on Q16 and 16×16×16 on Q8), four wave64s per workgroup, one
stage, score layout [4,1], PV [2,2], 16 KiB LDS, no vector spills and
zero fixed private scratch. Buffer and global columns give static dwordx4
loads / stores. The mixed lowering appeared on burst, padded, late and
both long four-reader cases. Hashes identify actual dispatch, with the
adjacent grid second where applicable.

| Mode and reader | VGPR / SGPR / scalar spills | Buffer | Global | HSACO SHA-256 prefixes |
|---|---:|---:|---:|---|
| Stock Q16, buffer | 221 / 100 / 71 | 12 / 8 | 0 / 0 | ff0614d03843 |
| Stock Q8, reduced control | 173 / 100 / 2 | 10 / 4 | 0 / 0 | eb97dbea6378 |
| Stock Q8v, buffer | 171 / 100 / 0 | 10 / 4 | 0 / 0 | 08d728026ed3, 3cb164297198 |
| Stock Q16, mixed | 242 / 100 / 92 | 4 / 8 | 8 / 0 | 417c29a3c821 |
| Stock Q8v, mixed | 152 / 92 / 0 | 2 / 4 | 8 / 0 | a3522394a096, 3bb419b45154 |
| Global Q16 | 205 / 100 / 23 | 0 / 0 | 12 / 8 | 08192644d23e |
| Global Q8 | 126 / 86 / 0 | 0 / 0 | 10 / 4 | 817f8816ec64, 6d3f50ea3dbc |
| Global Q8v | 144 / 82 / 0 | 0 / 0 | 10 / 4 | 450e908369ef, cb3a77e5d493 |

**Keep the original Q8 for the opt-in global-load build.** It already had
zero spills. Q8v increased VGPR use from 126 to 144. With selective clearing
the direct Q8v comparison cost 18.0% on solo, 16.1% on burst and 10.3% on
shared4. It passed only on compact-short2 across the 76 matched full and
selective comparisons. The stock results cannot establish a speedup over
the spilling stock Q8 because that control was never timed.

## Diagnostic timings

Fresh processes ran stock forward, global forward, global reverse, then
stock reverse. Every pair alternated AB and BA for 12 synchronised sets of
five warmed graph replays per pass. Times and ratios are medians of the four
pass-by-order medians. Ratios divide candidate by baseline for each pair
before reduction. A ✓ requires at least nine wins per pass, all four median
ratios at most 0.95 and separated order medians in favour of the candidate.
Results use unrounded data.

The [six gate cases](../../tests/helpers/mini_reader_gate.py) retain their
original lengths. C1/C2/C4 identify reader count. The number after that
is past tokens per reader, each followed by eight queries. Compact cases
reserve 128 pages and others 8,217. Private4 and shared4 repeat burst twice.
C4 always uses two four-KV-head slices and 128 splits, even at 4K. Q8
places C4 requests adjacently. C1/C2 use 26/13 splits unless doubled.

<details>
<summary>All 38 stock cases, original split count for C1/C2 and adjacent C4</summary>

Cells give reader / total ms. Total includes preparation, merge and gate.
Q16 times come from the full-clear pair. Each Q8v time comes from its own
pair against Q16. The last column independently compares selective with
full clearing and spans the four order medians.

| Case | Q16 | Q8v full | Q8v selective | Full / Q16 | Selective / Q16 | Selective / full |
|---|---:|---:|---:|---:|---:|---:|
| compact-short1 | 0.0242 / 0.0381 | 0.0181 / 0.0311 | 0.0181 / 0.0308 | 0.8127 ✓ | 0.8143 ✓ | 0.9921 (0.9857–0.9946) |
| compact-short2 | 0.0496 / 0.0691 | 0.0356 / 0.0551 | 0.0356 / 0.0543 | 0.7968 ✓ | 0.7886 ✓ | 0.9848 (0.9566–1.0104) |
| compact-c1-512 | 0.0246 / 0.0390 | 0.0185 / 0.0320 | 0.0184 / 0.0312 | 0.8283 ✓ | 0.8009 ✓ | 0.9740 (0.9700–0.9805) |
| compact-c2-512 | 0.0263 / 0.0457 | 0.0195 / 0.0393 | 0.0194 / 0.0404 | 0.8679 ✓ | 0.8862 ✓ | 1.0292 (1.0114–1.0428) |
| compact-c4-512 | 0.0801 / 0.1356 | 0.0415 / 0.0975 | 0.0415 / 0.0979 | 0.7217 ✓ | 0.7221 ✓ | 1.0052 (0.9926–1.0182) |
| compact-c1-2048 | 0.0423 / 0.0564 | 0.0321 / 0.0474 | 0.0320 / 0.0438 | 0.8356 ✓ | 0.7807 ✓ | 0.9188 (0.9151–0.9214) ✓ |
| compact-c2-2048 | 0.0606 / 0.0834 | 0.0442 / 0.0687 | 0.0442 / 0.0643 | 0.8194 ✓ | 0.7690 ✓ | 0.9351 (0.9190–0.9473) ✓ |
| compact-c4-2048 | 0.1384 / 0.2016 | 0.0881 / 0.1507 | 0.0882 / 0.1445 | 0.7437 ✓ | 0.7165 ✓ | 0.9546 (0.9419–0.9569) |
| compact-c1-3072 | 0.0448 / 0.0606 | 0.0339 / 0.0512 | 0.0340 / 0.0462 | 0.8462 ✓ | 0.7618 ✓ | 0.8936 (0.8930–0.8977) ✓ |
| compact-c2-3072 | 0.0784 / 0.1049 | 0.0563 / 0.0836 | 0.0564 / 0.0781 | 0.7957 ✓ | 0.7498 ✓ | 0.9302 (0.9257–0.9351) ✓ |
| compact-c4-3072 | 0.1789 / 0.2501 | 0.1157 / 0.1865 | 0.1157 / 0.1735 | 0.7440 ✓ | 0.6943 ✓ | 0.9306 (0.9206–0.9384) ✓ |
| compact-c1-3584 | 0.0599 / 0.0766 | 0.0443 / 0.0624 | 0.0444 / 0.0568 | 0.8110 ✓ | 0.7406 ✓ | 0.9028 (0.8926–0.9108) ✓ |
| compact-c2-3584 | 0.0916 / 0.1198 | 0.0664 / 0.0954 | 0.0663 / 0.0873 | 0.7956 ✓ | 0.7302 ✓ | 0.9112 (0.9006–0.9238) ✓ |
| compact-c4-3584 | 0.1984 / 0.2722 | 0.1289 / 0.2014 | 0.1288 / 0.1870 | 0.7391 ✓ | 0.6867 ✓ | 0.9266 (0.9210–0.9343) ✓ |
| compact-c1-4088 | 0.0602 / 0.0774 | 0.0444 / 0.0629 | 0.0442 / 0.0565 | 0.8143 ✓ | 0.7321 ✓ | 0.8919 (0.8902–0.8999) ✓ |
| compact-c2-4088 | 0.0926 / 0.1217 | 0.0679 / 0.0979 | 0.0679 / 0.0874 | 0.8006 ✓ | 0.7178 ✓ | 0.8916 (0.8805–0.9014) ✓ |
| compact-c4-4088 | 0.2127 / 0.2883 | 0.1424 / 0.2161 | 0.1423 / 0.2017 | 0.7497 ✓ | 0.6984 ✓ | 0.9297 (0.9196–0.9371) ✓ |
| short1 | 0.0243 / 0.4547 | 0.0183 / 0.4491 | 0.0181 / 0.5828 | 0.9884 | 1.2788 | 1.3013 (1.2957–1.3071) |
| short2 | 0.0497 / 0.8229 | 0.0358 / 0.8102 | 0.0358 / 1.4201 | 0.9812 | 1.7305 | 1.7575 (1.7417–1.7707) |
| c1-4088 | 0.0605 / 0.5020 | 0.0443 / 0.4867 | 0.0444 / 0.6133 | 0.9696 | 1.2207 | 1.2599 (1.2565–1.2614) |
| c2-4088 | 0.0930 / 0.8810 | 0.0679 / 0.8461 | 0.0678 / 1.4457 | 0.9635 | 1.6526 | 1.7031 (1.6837–1.7146) |
| c1-65536 | 0.6180 / 1.0963 | 0.4371 / 0.9170 | 0.4380 / 0.9427 | 0.8363 ✓ | 0.8601 ✓ | 1.0295 (1.0279–1.0312) |
| c2-65536 | 1.2021 / 2.0870 | 0.8520 / 1.7299 | 0.8526 / 2.0448 | 0.8308 ✓ | 0.9815 | 1.1808 (1.1798–1.1839) |
| c1-131072 | 1.2019 / 1.7205 | 0.8520 / 1.3703 | 0.8523 / 1.2903 | 0.7968 ✓ | 0.7502 ✓ | 0.9417 (0.9393–0.9425) ✓ |
| c2-131072 | 2.3864 / 3.3787 | 1.6886 / 2.6829 | 1.6893 / 2.6926 | 0.7941 ✓ | 0.7960 ✓ | 1.0025 (1.0010–1.0036) |
| c1-196608 | 1.7999 / 2.3596 | 1.2732 / 1.8352 | 1.2725 / 1.6491 | 0.7779 ✓ | 0.6984 ✓ | 0.8983 (0.8968–0.8996) ✓ |
| c2-196608 | 3.5696 / 4.6737 | 2.5276 / 3.6315 | 2.5286 / 3.3397 | 0.7770 ✓ | 0.7145 ✓ | 0.9205 (0.9199–0.9208) ✓ |
| c1-229376 | 2.0871 / 2.6687 | 1.4806 / 2.0617 | 1.4814 / 1.8226 | 0.7726 ✓ | 0.6833 ✓ | 0.8839 (0.8837–0.8843) ✓ |
| c2-229376 | 4.1588 / 5.3195 | 2.9458 / 4.1097 | 2.9473 / 3.6654 | 0.7727 ✓ | 0.6888 ✓ | 0.8919 (0.8912–0.8937) ✓ |
| c1-245760 | 2.2363 / 2.8293 | 1.5862 / 2.1776 | 1.5867 / 1.9168 | 0.7703 ✓ | 0.6768 ✓ | 0.8778 (0.8767–0.8794) ✓ |
| c2-245760 | 4.4541 / 5.6466 | 3.1560 / 4.3498 | 3.1573 / 3.8318 | 0.7701 ✓ | 0.6782 ✓ | 0.8797 (0.8793–0.8825) ✓ |
| c4-4088 | 0.2126 / 1.8423 | 0.1424 / 1.7696 | 0.1423 / 3.1144 | 0.9600 | 1.6902 | 1.7582 (1.7564–1.7606) |
| solo | 2.3860 / 2.9916 | 1.6928 / 2.2965 | 1.6925 / 2.0090 | 0.7682 ✓ | 0.6712 ✓ | 0.8745 (0.8729–0.8747) ✓ |
| burst | 5.2822 / 6.5024 | 3.9315 / 5.1559 | 3.9357 / 4.5659 | 0.7928 ✓ | 0.7020 ✓ | 0.8870 (0.8852–0.8880) ✓ |
| padded | 5.1313 / 6.1812 | 3.6911 / 4.7442 | 3.6901 / 4.6920 | 0.7677 ✓ | 0.7589 ✓ | 0.9885 (0.9881–0.9888) |
| late | 5.2937 / 6.5114 | 3.9407 / 5.1635 | 3.9395 / 4.5763 | 0.7932 ✓ | 0.7031 ✓ | 0.8869 (0.8851–0.8876) ✓ |
| private4 | 11.3625 / 13.8450 | 7.1196 / 9.5985 | 7.1197 / 8.4353 | 0.6932 ✓ | 0.6093 ✓ | 0.8784 (0.8784–0.8792) ✓ |
| shared4 | 11.3613 / 13.8444 | 5.6490 / 8.1226 | 5.6495 / 6.9615 | 0.5868 ✓ | 0.5028 ✓ | 0.8570 (0.8569–0.8570) ✓ |

</details>

<details>
<summary>Launch order and noise at the boundaries and long endpoints</summary>

The candidate is Q8v selective. Each pass gives baseline-first / candidate-first
total ratios. Range covers all 24 ratios. Wins are per pass. At short lengths
launch order and pass matter. For example, compact-short2 selective / full
order medians span 0.9566–1.0104.

| Case | Pair | Forward | Reverse | Range | Wins | Pass |
|---|---|---:|---:|---:|---:|---|
| compact-short1 | Q16 to selective | 0.8399 / 0.8317 | 0.7968 / 0.7911 | 0.7412–0.8490 | 12 / 12 | yes |
| compact-short1 | full to selective | 0.9857 / 0.9946 | 0.9932 / 0.9911 | 0.9711–1.0387 | 11 / 9 | no |
| compact-c1-4088 | Q16 to selective | 0.7481 / 0.7258 | 0.7383 / 0.7078 | 0.7031–0.7660 | 12 / 12 | yes |
| compact-c1-4088 | full to selective | 0.8926 / 0.8999 | 0.8912 / 0.8902 | 0.8568–0.9284 | 12 / 12 | yes |
| compact-c2-4088 | Q16 to selective | 0.7398 / 0.7158 | 0.7199 / 0.7032 | 0.6949–0.7427 | 12 / 12 | yes |
| compact-c2-4088 | full to selective | 0.9014 / 0.8998 | 0.8834 / 0.8805 | 0.8740–0.9227 | 12 / 12 | yes |
| compact-c4-4088 | Q16 to selective | 0.6950 / 0.6852 | 0.7159 / 0.7019 | 0.6768–0.7184 | 12 / 12 | yes |
| compact-c4-4088 | full to selective | 0.9196 / 0.9234 | 0.9361 / 0.9371 | 0.9166–0.9425 | 12 / 12 | yes |
| short1 | Q16 to selective | 1.2768 / 1.2754 | 1.2863 / 1.2809 | 1.2693–1.2958 | 0 / 0 | no |
| short1 | full to selective | 1.2963 / 1.2957 | 1.3071 / 1.3063 | 1.2884–1.3156 | 0 / 0 | no |
| short2 | Q16 to selective | 1.7360 / 1.7277 | 1.7333 / 1.7170 | 1.6584–1.7879 | 0 / 0 | no |
| short2 | full to selective | 1.7417 / 1.7560 | 1.7707 / 1.7590 | 1.7155–1.8163 | 0 / 0 | no |
| c1-4088 | Q16 to selective | 1.2231 / 1.2183 | 1.2238 / 1.2153 | 1.2140–1.2287 | 0 / 0 | no |
| c1-4088 | full to selective | 1.2565 / 1.2614 | 1.2604 / 1.2594 | 1.2536–1.2700 | 0 / 0 | no |
| c2-4088 | Q16 to selective | 1.6509 / 1.6542 | 1.6586 / 1.6246 | 1.6085–1.6740 | 0 / 0 | no |
| c2-4088 | full to selective | 1.6837 / 1.7146 | 1.7082 / 1.6979 | 1.6555–1.7413 | 0 / 0 | no |
| c4-4088 | Q16 to selective | 1.6980 / 1.6941 | 1.6827 / 1.6862 | 1.6772–1.7038 | 0 / 0 | no |
| c4-4088 | full to selective | 1.7579 / 1.7585 | 1.7564 / 1.7606 | 1.7426–1.7739 | 0 / 0 | no |
| c1-131072 | Q16 to selective | 0.7503 / 0.7500 | 0.7528 / 0.7501 | 0.7474–0.7550 | 12 / 12 | yes |
| c1-131072 | full to selective | 0.9413 / 0.9393 | 0.9421 / 0.9425 | 0.9352–0.9473 | 12 / 12 | yes |
| c2-131072 | Q16 to selective | 0.7949 / 0.7986 | 0.7967 / 0.7953 | 0.7913–0.8007 | 12 / 12 | yes |
| c2-131072 | full to selective | 1.0022 / 1.0010 | 1.0028 / 1.0036 | 0.9970–1.0100 | 5 / 2 | no |
| c2-196608 | Q16 to selective | 0.7142 / 0.7153 | 0.7148 / 0.7138 | 0.7098–0.7169 | 12 / 12 | yes |
| c2-196608 | full to selective | 0.9208 / 0.9199 | 0.9205 / 0.9206 | 0.9163–0.9242 | 12 / 12 | yes |
| solo | Q16 to selective | 0.6710 / 0.6708 | 0.6734 / 0.6714 | 0.6694–0.6742 | 12 / 12 | yes |
| solo | full to selective | 0.8745 / 0.8729 | 0.8745 / 0.8747 | 0.8694–0.8775 | 12 / 12 | yes |
| burst | Q16 to selective | 0.7013 / 0.7030 | 0.7020 / 0.7020 | 0.6997–0.7058 | 12 / 12 | yes |
| burst | full to selective | 0.8874 / 0.8880 | 0.8852 / 0.8866 | 0.8815–0.8899 | 12 / 12 | yes |
| padded | Q16 to selective | 0.7584 / 0.7591 | 0.7587 / 0.7591 | 0.7554–0.7609 | 12 / 12 | yes |
| padded | full to selective | 0.9888 / 0.9885 | 0.9884 / 0.9881 | 0.9859–0.9920 | 12 / 12 | no |
| private4 | Q16 to selective | 0.6097 / 0.6095 | 0.6090 / 0.6087 | 0.6080–0.6103 | 12 / 12 | yes |
| private4 | full to selective | 0.8784 / 0.8784 | 0.8792 / 0.8784 | 0.8773–0.8806 | 12 / 12 | yes |
| shared4 | Q16 to selective | 0.5031 / 0.5031 | 0.5024 / 0.5025 | 0.5020–0.5037 | 12 / 12 | yes |
| shared4 | full to selective | 0.8570 / 0.8569 | 0.8570 / 0.8570 | 0.8552–0.8585 | 12 / 12 | yes |

</details>

<details>
<summary>Stock grid changes and global-load controls across all 38 cases</summary>

The first two columns compare doubled to original splits for Q8v using
the same clearing method. The remaining columns hold doubled splits for
C1/C2 and adjacency for C4. S/F compares selective to full clearing.
V/Q compares Q8v to the original Q8 at the same grid and clearing method.
All entries are direct total ratios. No doubled C4 grid was tested.

| Case | Stock double full | Stock double selective | Stock Q8v S/F | Global Q8v S/F | Global Q8 S/F | Global V/Q full | Global V/Q selective |
|---|---:|---:|---:|---:|---:|---:|---:|
| compact-short1 | 0.9888 | 1.0042 | 1.0038 | 1.0159 | 1.0086 | 0.9389 | 0.9273 |
| compact-short2 | 1.0149 | 1.0147 | 0.9926 | 0.9766 | 0.9877 | 0.9456 | 0.9339 ✓ |
| compact-c1-512 | 0.9885 | 0.9985 | 0.9864 | 0.9989 | 1.0136 | 0.9305 | 0.9261 |
| compact-c2-512 | 1.0152 | 1.0233 | 1.0385 | 1.0205 | 1.0271 | 0.9564 | 0.9543 |
| compact-c4-512 | — | — | 1.0052 | 1.0120 | 1.0336 | 1.0309 | 1.0183 |
| compact-c1-2048 | 0.9745 | 0.9805 | 0.9249 ✓ | 0.9501 | 0.9701 | 0.9393 | 0.9221 |
| compact-c2-2048 | 1.0871 | 1.0994 | 0.9427 | 0.9348 ✓ | 0.9411 | 1.0115 | 1.0068 |
| compact-c4-2048 | — | — | 0.9546 | 0.9541 | 0.9675 | 1.0418 | 1.0264 |
| compact-c1-3072 | 1.0662 | 1.0830 | 0.9103 ✓ | 0.9346 ✓ | 0.9487 | 1.1002 | 1.0818 |
| compact-c2-3072 | 1.0301 | 1.0333 | 0.9340 ✓ | 0.9119 ✓ | 0.9293 ✓ | 1.1137 | 1.0976 |
| compact-c4-3072 | — | — | 0.9306 ✓ | 0.9359 ✓ | 0.9341 | 1.0414 | 1.0419 |
| compact-c1-3584 | 1.0431 | 1.0458 | 0.9025 ✓ | 0.9337 ✓ | 0.9295 ✓ | 0.9521 | 0.9533 |
| compact-c2-3584 | 1.0524 | 1.0583 | 0.9276 ✓ | 0.9187 ✓ | 0.9147 ✓ | 1.0363 | 1.0487 |
| compact-c4-3584 | — | — | 0.9266 ✓ | 0.9298 ✓ | 0.9366 | 1.0397 | 1.0323 |
| compact-c1-4088 | 1.0636 | 1.0663 | 0.8989 ✓ | 0.9190 ✓ | 0.9149 ✓ | 0.9681 | 0.9674 |
| compact-c2-4088 | 1.0974 | 1.1315 | 0.9225 ✓ | 0.9059 ✓ | 0.8873 ✓ | 1.0973 | 1.1283 |
| compact-c4-4088 | — | — | 0.9297 ✓ | 0.9312 ✓ | 0.9199 ✓ | 1.0463 | 1.0591 |
| short1 | 1.0018 | 1.0043 | 1.3031 | 1.2931 | 1.2909 | 0.9969 | 0.9974 |
| short2 | 1.0277 | 1.0107 | 1.7411 | 1.7412 | 1.7506 | 1.0132 | 1.0078 |
| c1-4088 | 1.0066 | 1.0046 | 1.2602 | 1.2520 | 1.2503 | 0.9986 | 0.9997 |
| c2-4088 | 1.0357 | 1.0196 | 1.6771 | 1.6739 | 1.6927 | 1.0307 | 1.0170 |
| c1-65536 | 1.0294 | 1.0284 | 1.0297 | 1.0240 | 1.0295 | 1.1210 | 1.1182 |
| c2-65536 | 1.0035 | 1.0037 | 1.1788 | 1.1707 | 1.1850 | 1.0950 | 1.0780 |
| c1-131072 | 1.0372 | 1.0387 | 0.9439 ✓ | 0.9456 ✓ | 0.9383 ✓ | 1.1225 | 1.1312 |
| c2-131072 | 1.0055 | 1.0057 | 1.0035 | 1.0031 | 1.0045 | 1.1218 | 1.1194 |
| c1-196608 | 1.0419 | 1.0474 | 0.9025 ✓ | 0.9047 ✓ | 0.8917 ✓ | 1.1449 | 1.1608 |
| c2-196608 | 1.0063 | 1.0066 | 0.9190 ✓ | 0.9242 ✓ | 0.9126 ✓ | 1.1368 | 1.1470 |
| c1-229376 | 1.0431 | 1.0493 | 0.8898 ✓ | 0.8921 ✓ | 0.8753 ✓ | 1.1515 | 1.1730 |
| c2-229376 | 1.0072 | 1.0075 | 0.8922 ✓ | 0.8973 ✓ | 0.8857 ✓ | 1.1397 | 1.1584 |
| c1-245760 | 1.0440 | 1.0497 | 0.8847 ✓ | 0.8862 ✓ | 0.8699 ✓ | 1.1569 | 1.1770 |
| c2-245760 | 1.0070 | 1.0069 | 0.8828 ✓ | 0.8874 ✓ | 0.8761 ✓ | 1.1413 | 1.1583 |
| c4-4088 | — | — | 1.7582 | 1.7613 | 1.7649 | 1.0023 | 1.0012 |
| solo | 1.0434 | 1.0503 | 0.8792 ✓ | 0.8825 ✓ | 0.8655 ✓ | 1.1563 | 1.1803 |
| burst | 0.9725 | 0.9685 | 0.8835 ✓ | 0.8800 ✓ | 0.8667 ✓ | 1.1434 | 1.1613 |
| padded | 0.9637 | 0.9645 | 0.9886 | 0.9880 | 0.9861 | 1.1522 | 1.1545 |
| late | 0.9717 | 0.9692 | 0.8834 ✓ | 0.8802 ✓ | 0.8665 ✓ | 1.1432 | 1.1630 |
| private4 | — | — | 0.8784 ✓ | 0.8759 ✓ | 0.8782 ✓ | 0.9711 | 0.9687 |
| shared4 | — | — | 0.8570 ✓ | 0.8564 ✓ | 0.8492 ✓ | 1.0933 | 1.1028 |

</details>

Stock per-pass merge medians spanned 10.2–20.0 µs per compact slice and
137.5–623.3 µs per long-table slice. The C4 gate took 14.6–18.1 µs.
A scalar-fill replay took 8.0–17.7 µs with no subtraction. Across both
modes, peak timing allocation was 92,057,088 bytes compact and 5,123,503,616
bytes with a long table. Peak reserved was 5,941,231,616 bytes, peak
validation allocation 7,350,672,896 and maximum reused scratch 814,173,696.
This does not measure model capacity.

## Reproduce

Slurm job 13046 completed with exit 0 on 30 December in 764 seconds on
one MI210, gfx90a, 104 CUs, 68,702,699,520 bytes. The three reader studies
used 2,071 GPU seconds in total including the failed first job. ROCm warned
twice per process that queue interception used a system-memory ring. Every
reader dispatched its expected binary. The timing runs had no tensor tracing.

- Tested commit [d0bf490fb2055f01b3d7fcca1fc24b1100725a72](https://github.com/n1024829/vllm-mi250/tree/d0bf490fb2055f01b3d7fcca1fc24b1100725a72)
- Image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`
- SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256 `1890536abf651a6e5c538a0c8565c43600a118242cb16905c9bd9120fbb643cc`
- Installed site `c8ba7fa4210c72d2c8674bb79b42d7b7863569bb279eb6d6f70734ddafb5e795`
- HIP 7.16.26385, torch 2.13.0+rocm10.1.0, Triton 3.8.0+git669b31ac.rocm10.1.0, vLLM 0.35.0+rocm101

From a full clone stage the archived kernel under a private INPUTS directory.
The probe checks the digest and compares the kernel syntax with the wheel.

~~~bash
git show 9aefc3d0e7c9b8ec497bd8c2406138d0fb639452:plugin/profiles/mini_parity/ops/attention.py > "$INPUTS/attention.py"
~~~

Use `sbatch --partition=MI210 --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1`
with a private batch script. Inside the pinned container run the following
from a clean extraction of the tested commit with a fresh writable OUT,
read-only INPUTS and private caches. Use absolute paths for both variables.

~~~bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
export VLLM_CDNA2_ENABLE=0 VLLM_CDNA2_PROFILE=default VLLM_NO_USAGE_STATS=1
export VLLM_USE_RUST_FRONTEND=0 VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$OUT/cache" VLLM_CACHE_ROOT="$OUT/vllm" HF_HOME="$OUT/hf"
export PIP_NO_INDEX=1 SOURCE_DATE_EPOCH=1798416000 PYTHONDONTWRITEBYTECODE=1
python -m pip wheel --no-deps --no-build-isolation --no-cache-dir -q -w "$OUT/dist" .
sha256sum "$OUT"/dist/*.whl src/vllm_cdna2/data/{runtime,models}.lock.json
python -m pip install --no-deps --target "$OUT/site" -q "$OUT"/dist/*.whl
export PYTHONPATH="$OUT/site:$PWD"
run_probe() {
    local label=$1
    shift
    TRITON_CACHE_DIR="$OUT/triton-$label" TORCHINDUCTOR_CACHE_DIR="$OUT/inductor-$label" \
        python -u -m scripts.mini_reader_q8 "$INPUTS" "$OUT/code-$label" "$@" \
        > "$OUT/$label.jsonl" 2> "$OUT/$label.err"
}
unset AMDGCN_USE_BUFFER_OPS
run_probe stock1 --compiler stock
export AMDGCN_USE_BUFFER_OPS=0
run_probe global1 --compiler global --reference "$OUT/stock1.jsonl"
run_probe global2 --compiler global --reverse --reference "$OUT/stock1.jsonl"
unset AMDGCN_USE_BUFFER_OPS
run_probe stock2 --compiler stock --reverse --reference "$OUT/stock1.jsonl"
~~~

<details>
<summary>Recompute the 648 stock and 760 global paired summaries on CPU</summary>

Check the final control digests and recorded code identities first. The
columns after each key are the two times in ms, median ratio, four order
medians, minimum and maximum ratios, two win counts and the screen result.

~~~bash
for mode in stock global; do
    python - "$OUT/$mode"{1,2}.jsonl > "$OUT/$mode.txt" <<'PY'
import json
import math
import sys
from statistics import median

def reduce_runs(paths):
    results = {}
    for i, path in enumerate(paths):
        seen = set()
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.startswith("{")]
        assert rows[-1]["kind"] == "complete"
        assert rows[-1]["cases"] == 38 and not any(row.get("diff") for row in rows)
        for row in rows:
            if row["kind"] != "timing":
                continue
            a, b = row["a"], row["b"]
            key = row["case"], row["phase"], a, b
            pairs = row["pairs"]
            assert key not in seen and len(pairs) == 12
            seen.add(key)
            for j, p in enumerate(pairs):
                assert list(p) == ([b, a] if j % 2 else [a, b])
                assert all(math.isfinite(x) and x > 0 for x in p.values())
            assert row["ratios"] == [p[b] / p[a] for p in pairs]
            results.setdefault(key, []).append(pairs)
        assert seen and seen == results.keys()
    for key, passes in results.items():
        assert len(passes) == 2
        a, b = key[-2:]
        orders = [run[j::2] for run in passes for j in (0, 1)]
        x, y = ([median(p[k] for p in g) for g in orders] for k in (a, b))
        ratios = [median(p[b] / p[a] for p in g) for g in orders]
        all_ratios = [p[b] / p[a] for run in passes for p in run]
        wins = [sum(p[b] < p[a] for p in run) for run in passes]
        passed = max(ratios) <= .95 and min(wins) >= 9 and max(y) < min(x)
        yield key, x, y, ratios, all_ratios, wins, passed

if __name__ == "__main__":
    for key, x, y, r, all_r, wins, ok in reduce_runs(sys.argv[1:]):
        print(*key, median(x), median(y), median(r), *r, min(all_r), max(all_r), *wins, ok)
PY
done
~~~

</details>

## Next decision

Carry stock Q8v into a separate rank-local component check before model
qualification. A four-head view into an eight-KV-head allocation still has
a 65,536-element page stride. Mini TP2 uses four KV heads per rank and a
32,768-element stride. That may change the generated loads and the value
of specializing the strides. A two-pass subset with 12 query heads, one
compact case and short and dense histories on the long table should cost
roughly 3–6 GPU minutes on one MI210. Check dispatch, exactness and spills
before comparing Q16 with Q8v using both clears. The expected benefit is
lower reader time. Its magnitude on the rank-local layout is unknown.

No TP2, speculative decoding, model throughput or teacher-forced quality
was measured. Mini's strict teacher gap below 0.02 nat remains untested.
Serving is unchanged. For rollback discard the private graphs, KV, caches
and scratch, then replay Q16 as in the post-timing check.
