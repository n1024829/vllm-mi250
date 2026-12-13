# Inkling 2 Small on eight physical MI250s

Start with **four simultaneous users**, two on each of two independent TP8 replicas. Test six and eight after measuring long-prompt latency and memory on the actual hosts. No throughput optimum has been measured. Each request gets **262,144 input tokens including chat formatting plus 8,192 generation tokens**. This makes the engine limit 270,336. Reasoning tokens count toward generation.

Each TP8 group uses both dies of four MI250 packages on the same host. Check that the eight packages really expose 16 gfx90a devices and that each group has good fabric connectivity. The plugin divides both query and KV heads evenly across ranks. [Native Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) has eight KV heads, ruling out TP16 for this backend. Use native quantisation with 40 NVFP4 and eight MXFP8 expert layers and BF16 KV. Retain the publisher's activation rules and scales. The current attention code accepts auto or BF16 cache precision.

## What the CPU established

- The [random Small fixture](https://huggingface.co/tiny-random/inkling-2/tree/0a57c72e4e5b68aafe1d983dbb62980344a5fcd7) is a useful companion to Mini. Its [model card](https://huggingface.co/yujiepan/inkling-2-tiny-random) describes the non-looped Small architecture. The pinned main tensor file is 162,239,128 bytes. We verified all nine local files against the [lock](cdna2/data/small.lock.json). No draft or remote Python code was loaded.
- All 12 tiny layers executed using the local Transformers CPU reference with custom packed experts. Six layers use each expert format. The stock loader reconstructed 420 slices across TP1, TP2 and TP4. The four KV heads prevent a TP8 model test. The tiny model also differs in width, expert count and position scaling. Random weights cannot measure answer quality.
- Two implementations of the packed projections gave identical logits on two short prompts. Solo, paired, reversed and duplicate controls matched. For 4, 6 and 8 sequences, two cached decode positions after nine input tokens matched uncached individual runs exactly. These are CPU batches, with no vLLM scheduling or GPU execution.
- The 24 real shard headers account for 1,770 tensors. Main shard files total 390,056,654,720 bytes. The repository's older storage total includes 3,423,429,800 bytes of separate draft weights. Header inspection does not authenticate the payload. The available real samples covered 126 projection rows from Small layers 0 and 40. The stock TP8 loader passed 2,176 synthetic expert slices and 1,408 replicated copies.
- Triton 3.9 compiled 75 cases offline targeting gfx90a. The CPU interpreter ran the stock local and full split attention kernels with synthetic FP32 data, scrambled pages and lengths 270,336 and 1,025 together. Maximum absolute differences versus a separate reference were 1.79e-7 and 3.58e-7. Masked empty splits produced a log2(0) warning. All combined outputs were finite. This only checks selected attention rows and indexing. BF16 device numerics and performance remain untested.
- Twelve cache simulations covered three client counts, two chunk sizes, and synchronous or depth-two asynchronous scheduling. Each finished 270,336 positions per user, recycled blocks and rejected admission one block below the allowance. A separate mock client test parsed 72 streams across two lengths, three loads and two modes. No model generated those responses.

### Per-die planning numbers

Estimated text weights are **45.48 GiB per die**, including replicated parameters and QKVR padding, assuming vision is skipped. Eight full layers retain the context, 40 sliding layers retain a 1,024-token window and 48 convolutions retain four-token windows. The model assumes layer-major hybrid cache groups with eight layers per group, 256-token attention blocks and 4-token convolution blocks. One shared pool block is 1 MiB.

| Simultaneous users | Per replica | Usable blocks at sync 512 | Cache at sync 512 | Weights + cache | Cache at async 512, depth 2 |
|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 3,742 | 3.65 GiB | 49.13 GiB | 5.17 GiB |
| 6 | 3 | 5,613 | 5.48 GiB | 50.96 GiB | 7.76 GiB |
| 8 | 4 | 7,484 | 7.31 GiB | 52.79 GiB | 10.35 GiB |

Add one 1 MiB null block. These estimates omit runtime allocations, temporary weight copies, communication buffers, workspaces and fragmentation. vLLM can use remaining memory for cache. At a 92% budget on a nominal 64 GiB die, eight users leave about 6.1 GiB within the budget for these costs with synchronous 512-token chunks. Confirm the actual block pool and peak memory on **both** replicas. Try synchronous 256 before changing weight precision if memory is tight. That lowers the modeled eight-user cache allowance to 5.79 GiB. Warm prefix reuse is excluded.

## Reproduce on CPU

From the repository root, use fresh output paths. The commands assume the pinned vLLM source under `staging/vllm-0.35.0`, a Python environment with the test and draft dependencies in [pyproject.toml](pyproject.toml), and the offline build dependencies. Use `PYTHONPATH=.` for the scripts. On this machine the controller is in `.venv`, Torch CPU and Transformers 5.25.1 in `staging/dflash-cpu`, and offline Triton in Ubuntu WSL. The downloaded tiny snapshot is at `staging/tiny-inkling-2-0a57c72`. Existing evidence is under `runs/small-256k-prep`. Staging and run artifacts are ignored by git.

```bash
export PYTHONPATH=.
python -m pytest --tier cpu -q
python -m pytest --tier draft_cpu -q
python -m cdna2.stage --offline --profile stock --output staging/small-recheck
python -m cdna2.compat staging/vllm-0.35.0 --site staging/small-recheck/site
python -m cdna2.small_weights --headers runs/small-256k-prep/headers
python -m cdna2.small_weights --tiny staging/tiny-inkling-2-0a57c72
HF_HUB_OFFLINE=1 python -m cdna2.tiny_inkling staging/tiny-inkling-2-0a57c72 runs/recheck/tiny.json
python -m cdna2.small_cache runs/recheck/cache.json
python scripts/small-fixtures.py runs/recheck/fixtures --assets staging/mini-fcd43a4
python -m cdna2.small_bench runs/recheck/fixtures runs/recheck/mock.json --users 8 --length 262144 --pressure
python -m cdna2.small_service example > runs/recheck/example.json
python -m cdna2.small_service plan runs/recheck/example.json runs/recheck/plan --users 4
```

For a new checkout, the following optional commands require the network. The header fetch caps response data at 1 MiB and rejects imprecise HTTP ranges. The fixture generator also accepts a directory containing the four pinned Small tokenizer and template assets. The local Mini copy of those four assets passed the Small hashes.

```bash
python -m cdna2.small_weights --fetch-headers runs/recheck/headers
hf download tiny-random/inkling-2 --revision 0a57c72e4e5b68aafe1d983dbb62980344a5fcd7 --local-dir staging/tiny-inkling-2-0a57c72 --include model.safetensors config.json hf_quant_config.json chat_template.jinja processor_config.json special_tokens_map.json tiktoken/tokenizer.model tokenizer.json tokenizer_config.json
```

Run the compiler and interpreter on Linux with the offline Triton environment. The reports contain code hashes and numerical observations. The generated ELF files are compiler checks, with no implied runtime cache hit.

```bash
export PYTHONPATH=.
uv run --offline --no-project --with triton --with numpy python scripts/small-compile.py staging/small-recheck/site runs/recheck/gfx90a.json
TRITON_INTERPRET=1 uv run --offline --no-project --with triton --with numpy python scripts/small-interpret.py staging/small-recheck/site runs/recheck/attention.json
```

## Hardware handoff

1. Capture the hostnames, ROCr IDs, PCI BDFs, device names, package pairings and fabric links using the host's inventory and ROCm tools. Fill a new inventory following `small_service example`. Set `synthetic` to false only for real records. The planner validates uniqueness and grouping of the supplied records. It cannot establish physical pairing, visibility or link speed by itself. One or two hosts are supported with one TP8 group confined to each host if there are two. Have the pinned ROCm image available locally. Launch uses Docker host networking, loopback-only endpoints, read-only mounts for the site and snapshot, and no image pull.
2. Stage a self-contained Small snapshot on storage with enough space. Use the revision and 34 files in the Small lock. Keep the draft separate. The launch command hashes all files on each startup. Run the existing [4K Small TP8 gate](tests/tiers/small_model/test_small_checkpoint.py) on each group before moving to the long-context engine. The 4K gate does not have room for a 4,096-token input plus a reply.
3. Use a fresh output directory per server. Run the launch commands in separate terminals on their respective hosts. Replace the example paths with real paths. The first comparison uses eager mode, a 512-token chunk budget, synchronous scheduling, no prefix caching, no draft, text only and 92% GPU memory utilisation. Check load logs and sample peak device memory externally through startup and inference. The per-rank reservation files are snapshots at cache initialisation.

```bash
python -m cdna2.small_service plan inventory.json runs/live/plan --users 4
python -m cdna2.small_service launch inventory.json runs/live/a --users 4 --replica 0 --site staging/small-tp8-ready/site --checkpoint /models/small
python -m cdna2.small_service launch inventory.json runs/live/b --users 4 --replica 1 --site staging/small-tp8-ready/site --checkpoint /models/small
python -m cdna2.small_service assess runs/live/a
python -m cdna2.small_service assess runs/live/b
```

4. Check both health endpoints on ports 18180 and 18181. For separate hosts, forward the remote loopback port and make both live evidence directories readable by the client. Keep both servers idle between test waves. The client assigns odd and even users directly to the two replicas and reads log slices for each wave. The generated HAProxy configuration on port 18179 is optional for a later routing test. Check it with `haproxy -c -f runs/live/plan/haproxy.cfg` before use. HAProxy and the containers have not been run here.
5. Run a short control, then the long prompts serially and concurrently. The fixtures use the same question with distinct nine-digit answers at different positions. Server-rendered prompt IDs must match exactly. A wrong answer alone cannot establish cross-user leakage. The separate pressure run forces the full generation budget and skips answer scoring. It requires all streams to overlap and all clients per replica to share a scheduler step. Expect a potentially long run.

```bash
fixtures=runs/small-256k-prep/fixtures
python -m cdna2.small_bench "$fixtures" runs/live/short.json --live runs/live/a runs/live/b
python -m cdna2.small_bench "$fixtures" runs/live/solo.json --live runs/live/a runs/live/b --length 262144 --serial
python -m cdna2.small_bench "$fixtures" runs/live/mixed.json --live runs/live/a runs/live/b --length 262144
python -m cdna2.small_bench "$fixtures" runs/live/pressure.json --live runs/live/a runs/live/b --length 262144 --pressure
```

Repeat with fresh servers and directories at `--users 6` and `--users 8` on both launches and all client commands. Compare solo and mixed output digests, retrieval accuracy, per-client time to first generated token, decode rates, gaps, aggregate throughput including prefill, scheduler overlap and device peaks. The client requests token IDs for auditing, so timings include that overhead. Scheduling checks require the synchronous, prefix-off baseline. Only increase the service cap when repeated runs preserve correctness, avoid preemptions and meet the users' latency target. Also test real application prompts before deployment.
