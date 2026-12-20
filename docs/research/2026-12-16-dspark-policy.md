# Mini DSpark on longer CPU trajectories

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**15 December 2026.** Benchmark [Intuit and the bundled draft](INTUIT-DSPARK.md) at seven proposals first. Intuit needed **237 verification rounds versus 282**, a 16.0% reduction on these CPU responses. It took fewer rounds on nine of the ten prompts. The weather tool request went from 27 to 29. This is a target-preserving simulation from real CPU logits. MI210 timing remains open.

## 1. Longer responses

Mini generated 884 tokens, of which 874 followed the first token of a response. Seven responses stopped naturally and three hit their output caps. Both drafts saw all 874 prefixes. Each policy then followed its own sequence of verification rounds through those same responses.

| Selection | Original | Intuit |
|---|---:|---:|
| Correct first choice across all offsets | 689 / 874 (78.8%) | 717 / 874 (82.0%) |
| Correct first choice in the early slice | 93 / 103 (90.3%) | 96 / 103 (93.2%) |
| Correct first choice at later offsets | 596 / 771 (77.3%) | 621 / 771 (80.5%) |
| First choice on the seven-proposal walk | 203 / 282 (72.0%) | 184 / 237 (77.6%) |
| Either of the top two on that walk | 82.6% | 86.5% |
| First-token confidence AUC across all offsets | 0.895 | 0.889 |
| Matched proposals on the seven-proposal walk | 600 / 1974 (30.4%) | 646 / 1659 (38.9%) |
| Emitted tokens per round after the first token | 3.099 | 3.688 |

The early slice uses the same offsets as the [initial screen](INTUIT-DSPARK.md#cpu-checks) on newly generated responses. First-choice accuracy dropped by 13.0 percentage points for the original and 12.7 points for Intuit from the early slice to later offsets. Across the 814 overlapping windows with seven known future tokens, consecutive matches totalled 2,068 for the original and 2,529 for Intuit. Overlapping windows count some tokens repeatedly. The walk gives the relevant round counts.

| Next token type | Original top 1 | Intuit top 1 |
|---|---:|---:|
| Reasoning | 514 / 684 (75.1%) | 546 / 684 (79.8%) |
| Answer | 96 / 110 (87.3%) | 97 / 110 (88.2%) |
| Tool | 30 / 30 (100.0%) | 27 / 30 (90.0%) |
| Control | 49 / 50 (98.0%) | 47 / 50 (94.0%) |

Reasoning accounts for 684 of 874 offsets. Intuit got 32 more of these next tokens right. The tool comparison covers just two calls. The three largest round savings came on the race, square and discount prompts, accounting for 33 of the 45 rounds saved.

## 2. Branching at the first proposal

At original baseline anchors, a second choice could cover 30 of 79 first-token misses. For Intuit it could cover 21 of 53. These counts are opportunities. Recovering a token changes the next anchor, so the actual round saving can be smaller or even negative.

| Policy | Original rounds | Original rows | Intuit rounds | Intuit rows |
|---|---:|---:|---:|---:|
| Seven | 282 | 2256 | 237 | 1896 |
| Trim to four | 309 | 1545 | 278 | 1390 |
| 6+1 | 274 | 2192 | 241 | 1928 |
| 5+2 | 277 | 2216 | 250 | 2000 |
| 4+3 | 289 | 2312 | 260 | 2080 |
| 7+1 | 271 | 2439 | 232 | 2088 |
| 7+7 | 258 | 3870 | 219 | 3285 |
| Conditional 6+1 | 271 | 2168 | 235 | 1880 |
| Selective 5+2 | 267 | 2136 | 240 | 1920 |
| Adaptive at 25% | 293 | 1361 | 244 | 1441 |

The selective 5+2 rule switched from seven primary proposals when the runner-up probability cleared a threshold. Each threshold was chosen on the other nine prompts to minimise rounds. The original saved 15 rounds across 148 forks. Its additional cost per fork must average less than 10.1% of a full round to break even. Intuit used three more rounds. The conditional 6+1 rule saved Intuit just two rounds across 121 forks, leaving 1.7% overhead per fork. The full 7+7 tree reduced rounds the most but increased logical target rows by 71.5% and 73.3% respectively.

**Decision.** Keep the linear Intuit chain for the first device run. A selective 5+2 tree is a secondary experiment for the original. It requires separate tree-aware verification, masking and cache handling.

## 3. Confidence and adaptive length

At first-token confidence of at least 80%, the top choice matched 550 of 575 times for the original and 547 of 573 for Intuit. Confidence AUC measures how often a correct choice receives higher confidence than a miss, counting ties as half. There is useful ranking information even though probabilities can be miscalibrated.

The table shows estimated cost changes relative to each draft's seven-proposal baseline. Negative values mean less estimated work. At each assumed row share, policies select thresholds or a fixed length separately on the nine training prompts of each fold. The choices can differ across folds. The four-or-seven policy uses only two verification sizes.

| Row share | Original fixed | Original adaptive | Original 4 or 7 | Intuit fixed | Intuit adaptive | Intuit 4 or 7 |
|---|---:|---:|---:|---:|---:|---:|
| 10.0% | +0.0% | -1.3% | -2.0% | +0.0% | +0.6% | -0.7% |
| 25.0% | -2.4% | -7.0% | -3.5% | +1.0% | -3.8% | -1.4% |
| 50.0% | -11.0% | -19.5% | -13.5% | -3.6% | -12.6% | -8.8% |

At 25% row share, trimming to 1–7 proposals raised the original's acceptance to 55.1% and Intuit's to 53.4%. The original used 11 extra rounds and Intuit used seven extra rounds. Each verified fewer proposals. The row counts fell by 39.7% and 24.0% respectively. With those choices held fixed, the row-dependent share must exceed 9.0% and 11.0% respectively to offset the added rounds before scheduling costs.

**Decision.** Measure the cost of a shortened verifier on the MI210 using the existing seven-proposal draft and the four-proposal trim. Compare actual graph replay sizes. If the backend always executes eight rows, trimming alone cannot realise these savings. A four-or-seven policy offers a smaller first implementation if the reduced row count saves time. Direct four-position drafting changes the network input and needs its own validation.

## Results by prompt

| Prompt | Tokens | Finish | Original rounds | Original accepted | Intuit rounds | Intuit accepted |
|---|---:|---:|---:|---:|---:|---:|
| boxes | 185 | stop | 59 | 30.5% | 58 | 31.3% |
| discount | 85 | stop | 23 | 38.5% | 15 | 66.7% |
| edit | 48 | length | 17 | 26.1% | 13 | 38.5% |
| lake | 64 | length | 25 | 21.7% | 23 | 25.5% |
| product | 54 | stop | 13 | 45.1% | 11 | 55.8% |
| race | 137 | stop | 51 | 24.1% | 37 | 38.6% |
| sql | 80 | length | 21 | 39.5% | 17 | 52.1% |
| square | 83 | stop | 26 | 31.3% | 15 | 64.8% |
| temperature | 81 | stop | 27 | 28.6% | 29 | 25.6% |
| time | 67 | stop | 20 | 33.6% | 19 | 36.1% |

The ten corresponding prompts in the prior MI210 export gave the original 622 accepted proposals out of 2,170 (28.7%) after removing repeated runs. The published 27.7% covers all twelve. Six CPU output lengths differed from the prior MI210 run. This comparison cannot establish a hardware speedup or identical device outputs.

## Checks and limits

- Nine responses matched the entire archived CPU prefix. The edit response matched the first 12 of 17 tokens. The earlier screen used full-context arithmetic. The cached run also uses a different summation order for expert projections. The cause of the first divergence has not been isolated.
- The AVX2 helper matched all 18,432 sampled real projection outputs. A separate synthetic check found four rounding differences in 10,854 values, all within the test tolerance of 1% relative plus 0.001 absolute.
- All seven IDs of both chains matched single-anchor execution at all 60 checked anchors across both models. A separate replay agreed on the counts for 26 policies per model, including all four cost scenarios. The ten prompts are a small development sample and the 874 offsets are correlated.
- The device comparison still uses the [original pinned benchmark package](INTUIT-DSPARK.md#mi210-handoff). The CPU experiment leaves serving behaviour unchanged.

## How to read the results

Both checkpoints receive the same greedy Mini token history, visit features, tokenizer, seven-position draft network and output cap for each of the ten development prompts. The [workload manifest](configs/dspark-workloads.json) reserves two further prompts for device testing. Private IDs and residuals stay in the ignored run directory. No reasoning text is decoded.

[Target generation](scripts/dspark_trajectories.py) uses the pinned Mini weights with the Transformers CPU reference, per-response KV and convolution caches, BF16 activations and the repository's activation rounding. The optional [AVX2 code](scripts/dspark_projection.c) accelerates only packed expert dot products. It uses FP32 accumulation and the same reference outer scaling. Numerical differences with other accumulation orders or cached execution can change greedy paths.

[Candidate scoring](scripts/dspark_candidates.py) runs the verified Mini parity draft on CPU. For each anchor it copies just the preceding context into that anchor's attention pages. Both alternatives share the draft backbone and first recurrent state. The second branch starts at the runner-up and recomputes the six remaining recurrent decisions with its own previous tokens. Each branch must match consecutive target IDs. A check at the start, middle and end of each response repeats both chains with single-anchor execution.

[Replay](scripts/dspark_policy.py) starts with the first Mini output as anchor and follows the offsets reached by each policy. A step consumes consecutive matches and one target correction or bonus if there is room. It stops at EOS or the manifest cap. Terminal matches are clipped to known outputs. Scheduled positions include the anchor and every proposal, even for late steps. The earlier MI210 report counted acceptances before terminal trimming. There is no claim of exact counter parity.

- **First-choice coverage** uses every prefix with a known next token. The windows overlap. The phase label describes the next target token. Control tokens include role, type, tool-name and stop markers.
- **Baseline acceptance** uses only positions the seven-proposal walk reaches. It divides total matched proposals by seven times the number of verification rounds.
- **Forks** use two chains starting from distinct first choices. For example, 5+2 spends five proposals on the top choice and two on the alternative. Only one chain can match. A conditional 6+1 fork replaces the seventh primary node when the second token probability exceeds the product of all seven primary probabilities.
- **Adaptive lengths** trim the seven-position network's proposals at the first cumulative probability below a threshold, retaining at least one. The four-or-seven option uses the cumulative probability through position five. Directly running a smaller draft network would be a separate experiment. Each threshold is selected on the other nine prompts, then tested on the excluded development prompt. Width choices use only draft probabilities.
- **Work estimates** count rounds and logical target positions. In each cost scenario a width-eight round costs one unit. A fraction of its cost scales linearly with the number of positions and the rest stays fixed. This estimates the sensitivity to kernel and graph costs. Actual GPU padding, launch costs, tree masking, alternate recurrence, memory movement and multi-client scheduling need device measurements. Pooled counts give longer responses more influence. The prompt breakdown shows where choices differ.

## Reproduce

Use an offline CPU PyTorch environment with the same Transformers reference as the [earlier CPU screen](INTUIT-DSPARK.md#cpu-checks). Set `target`, `early`, `inputs`, `original`, `intuit` and `site` to the staged Mini checkpoint, short-prefix directory, locked inputs, two verified [draft directories](INTUIT-DSPARK.md#prepare-the-drafts) and verified Mini parity plugin site. Use a private directory for `run`. The CPU study requires no provider access.

On x86-64 Windows with AVX2 and FMA, the study used Zig 0.13.0 to compile the optional native library. Run the following with the compiler on the path.

~~~powershell
zig cc -c -O3 -mavx2 -mfma scripts/dspark_projection.c -o "$run/projection.obj"
zig lld-link /dll /noentry /nodefaultlib "/out:$run/projection.dll" "$run/projection.obj"
~~~

From the repository root, run these commands with your own local paths. Omit `--library` for the slower PyTorch projection. The generation and scoring stages can resume completed cases with matching input and build metadata.

~~~bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python -m scripts.dspark_trajectories --checkpoint "$target" --early "$early" \
  --native "$inputs" --output "$run/target" --library "$run/projection.dll" --threads 7
python -m scripts.dspark_candidates --checkpoint "$target" --native "$inputs" \
  --target "$run/target" --original "$original" --intuit "$intuit" --site "$site" \
  --batch 16 --threads 6 --output "$run/scored"
python -m scripts.dspark_policy --native "$inputs" --target "$run/target" \
  --scored "$run/scored" --output "$run/report.json"
~~~
