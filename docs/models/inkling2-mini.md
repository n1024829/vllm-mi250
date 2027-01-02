# Inkling 2 Mini

On one 64 GiB MI210, two independent histories each reused 262,144 cached tokens. The warm turns reached 49.95 tokens/s combined. The separate 4K fused study reached 83.60–83.85 single-user decode tokens/s with a first-token penalty. Fusion stays experimental. MI250 scaling is unmeasured.

[Study](../research/2026-12-19-mi210-results.md) · [Roadmap](../../ROADMAP.md)

## Experimental one-image chat at 4K

The opt-in [image profile](../../configs/mini-image-4k.yaml) was tested
on one MI210 with one still image per request, TP1, BF16 KV,
512-token prefill chunks and decode graphs. The target-only comparison
below keeps speculation and prefix caching off. See the [DSpark checks](#one-image-with-the-bundled-dspark)
for the optional speculative server. The 4K and 256K text profiles still accept zero images.

Each side must be at most 640 pixels. Count one marker plus
`ceil(width / 40) × ceil(height / 40)` visual positions in the 4,096-token
budget, alongside the rendered chat text and the requested output.
A 480×320 image costs 97 positions and a 640×640 image costs 257.
The processor pads incomplete tiles. Resize oversized inputs before sending.

### Vision comparison on 1 January 2027

MI210 job 13306 at `079d0ce` verified all 422 locked BF16 visual tensors,
including the fused Q/K/V slices, and ran 23 non-causal
`flash_attn_varlen_func` calls per image. The
[independent reference](../../tests/helpers/mini_image_reference.py) used
dense attention and separate projections. Normalized patches matched exactly.
The merge preserved fixed normalized text and marker rows and placed all
projected rows exactly. The table gives worst per-row relative L2 errors
against the reference, with a predeclared limit of 0.05.

| Input (height × width) | Visual positions | Encoder | Projection | Merged input |
|---|---:|---:|---:|---:|
| 41 × 81 | 6 | 0.02208 | 0.02161 | 0.02161 |
| 640 × 640 | 256 | 0.00920 | 0.00797 | 0.00797 |

Peak PyTorch allocation in this component test was 2,670,123,520 bytes.

### Chat results on 1 January 2027

MI210 job 13320 used the same `079d0ce` build as the vision comparison.
Two fresh image servers each answered all eight synthetic 480×320 PNGs
correctly. Each pair kept the question and rendered prompt IDs fixed.
Only the pixels changed. The worker encoded 96 BF16 rows for each graded
image. Each prompt had one marker followed by 96 image positions.

| Question | First answer | Second answer |
|---|---|---|
| Square colour | red | Blue |
| Printed word | MINT | PLUM |
| Dashboard status | READY | BUSY |
| Taller bar | A | B |

All eight answers stopped naturally within 64 tokens and repeated with
identical output IDs. Scoring ignored case and surrounding whitespace.
The request set `reasoning_effort="none"`. The rendered effort was zero,
but both profiles still returned a separate reasoning field. Budget for
those tokens as well as the visible answer.

Corrupt data, two images, a 641-pixel side and excess context each returned
HTTP 400. Text requests after each rejection and between images answered
`5` with the same 51 output IDs and stop as the original text server.
On both passes the scheduler aborted an interrupted stream, the worker
released slot 0 and the next request reused it. Repeating blue then red
reproduced both answers and IDs. A fresh text server loaded no encoder,
rejected the image and repeated the control.

Device memory sampled every 100 ms peaked at 59.45 GiB with images and
59.23 GiB on the text control. PyTorch reported 58.35 GiB allocated and
58.60 GiB reserved at peak with images.

### Full context on 1 January 2027

MI210 job 13323 repeated the chat suite on the same build. Both fresh
image servers matched all graded answers, token IDs and stops from 13320.
Each then encoded a 640×640 PNG into 256 BF16 rows. The marker and 256
visual positions left 3,838 positions for rendered text with one output
token reserved.

| Rendered prompt including image | Requested output | Result on both servers |
|---:|---:|---|
| 4,095 | 1 | One token, length limit reached |
| 4,096 | 1 | HTTP 400 |
| 4,095 | 1 | Identical prompt and output IDs on retry |

The forced token checks capacity only. Peak sampled device memory rose
to 60.04 GiB on both passes. PyTorch peaks were 58.71 GiB allocated and
59.19 GiB reserved. After the last response and slot release on the first
server, EngineCore logged a cancelled worker wait during SIGTERM shutdown.
The scheduler had zero running or waiting requests. The second server and
text rollback completed successfully. These sequential, instrumented runs
do not establish throughput, concurrency or graph replay. See the
[qualification log](https://github.com/n1024829/vllm-mi250/pull/453)
for build identities and fixture hashes.

### Reproduce the colour comparison

Use the [MI210 quick start](../guides/hpc-quickstart.md) with a build of
this branch and the locked Mini checkpoint. In the isolated compute job,
select `mini-image-4k.yaml` in the server command and pass
`--env VLLM_MAX_IMAGE_PIXELS=409600` to Apptainer before the SIF name.
Once healthy, run this Python client with Pillow in the same job, passing
the server URL and served model name as arguments. For example, save it as
`colour.py` and run `python colour.py "$url" "$model"` in the health-check
branch before the server exits.

~~~python
import base64
import io
import json
import sys
import urllib.request

from PIL import Image, ImageDraw

url, model = sys.argv[1:]
question = "What color is the square? Answer with one color word."
for colour in ("red", "blue"):
    image = Image.new("RGB", (480, 320), "white")
    ImageDraw.Draw(image).rectangle((115, 35, 364, 284), fill=colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    parts = [
        {"type": "image_url", "image_url": {"url": data}},
        {"type": "text", "text": question},
    ]
    body = dict(
        model=model, messages=[dict(role="user", content=parts)],
        temperature=0, seed=447, reasoning_effort="none",
        max_tokens=64, return_token_ids=True,
    )
    request = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        choice, = json.load(response)["choices"]
    answer = choice["message"]["content"]
    print(colour, answer, choice["finish_reason"])
    assert answer.strip().casefold() == colour and choice["finish_reason"] == "stop"
~~~

To roll back, stop the test server, remove the pixel override and restart
with [mini-4k.yaml](../../configs/mini-4k.yaml). Verify the encoder is absent,
the image request returns HTTP 400 and the greedy text control repeats its
original token IDs and stop. The control asks “What is 2 + 3? Reply with
only the digit.” with the same generation settings.

### One image with the bundled DSpark

Use the colour example above with a fresh server on one MI210. Use the TP1,
BF16 KV and 512-token chunk settings in `mini-image-4k.yaml`. Leave prefix
caching off. Set `VLLM_USE_RUST_FRONTEND=0` in the container for
request validation. Use only the seven-token DSpark bundled with the locked
Mini checkpoint. For temperature zero, append these arguments to the image
server command.

~~~sh
--mm-processor-cache-gb 0 \
  --speculative-config '{"method":"dspark","draft_sample_method":"greedy"}'
~~~

Both DSpark modes require the processor cache disabled. In job 13334,
a rejected request populated sender metadata without delivering the
pixels to the engine. The next valid request for that image failed with
HTTP 500. Disabling this cache keeps the pixels available on retry.
Use the same cache setting for the matched image target.

For probabilistic verification, restart with the following arguments.

~~~sh
--mm-processor-cache-gb 0 \
  --speculative-config '{"method":"dspark","draft_sample_method":"probabilistic"}'
~~~

Use seed 447 and leave penalties, token filters and custom logits processors
off. To reproduce the sampled prompt that crosses the chunk boundary, add
these lines after constructing `body` in the client.

~~~python
parts.insert(0, dict(type="text", text="Ignore this filler:" + " word" * 448 + "\n"))
body.update(max_tokens=128, temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0)
~~~

The temperature must match the server mode for all requests, including
text. A mismatched temperature or a nonzero presence penalty returned
HTTP 400 in both modes. Keep these profiles experimental. DSpark evidence
covers serial 480×320 PNGs with prompts up to 581 tokens. The full-context
and 640×640 checks above apply only to the target. Concurrent image
requests, tools, multiple images and longer contexts remain unqualified.

#### MI210 correctness on 1 January 2027

At `44204faf`, [jobs 13339 and 13366](https://github.com/n1024829/vllm-mi250/pull/530#issuecomment-8292618976)
ran the greedy servers in both orders. Each matched all 23 responses from
job 13320, including every prompt and output ID through the natural stop.
Each scored 8/8 on the visual tasks. Both recovered after interruption,
reusing the released slot for blue and then answering red correctly.

[Job 13342](https://github.com/n1024829/vllm-mi250/pull/530#issuecomment-8287756778)
split the image positions 469–564 across token 512. The 96 projected rows
reached the target unchanged. All 48 target attention cache checks matched
across servers on both chunks. Four target feature taps matched the draft
inputs. All three draft KV checks and the last valid recurrent anchor
matched recomputation with the same operators. The first chunk requested
zero proposals. All 32 seven-step calls replayed decode graphs.
The verifier accepted 91 of 182 proposals before stop trimming, excluding
three retired blocks.

[Jobs 13357 and 13363](https://github.com/n1024829/vllm-mi250/pull/530#issuecomment-8292201508)
repeated the boundary test at temperature one in both orders. Both servers
answered red, blue, red and agreed on the first distribution and token
`200001`. Output lengths through the natural stop were 49/45/49 on the
target and 43/49/43 with DSpark. Each reproduced its own IDs. Over five
common rows per request through divergence, the largest observed-token
log probability gap was 0.000004451 nat (limit 0.02) and the largest total
variation was 0.000001710 (limit 0.01).

Each pass reproduced 184 target and 357 proposal probabilities within
relative error 1e-10 and all 139 decisions including retired work. Four
frozen one-step distribution checks passed with 8,192 draws each. Across
42 live blocks, 39 included a rejection and 93 of 294 proposals were
accepted before trimming. Peak sampled device memory reached 64,399,536,128
bytes with DSpark. The [run log](https://github.com/n1024829/vllm-mi250/pull/530)
records build hashes, the incomplete shutdown in 13345 and the failed
probability readback in 13348. The later runs changed how the observer
measured probabilities and retained the original bounds.

#### Serial image timing on 1–2 January 2027

At `44204faf`, DSpark returned the first ID later in both orders, then
finished the request sooner. These diagnostic measurements cover the eight
480×320 fixtures with greedy sampling, one request at a time. Each server
warmed up once per fixture and then ran two groups of eight. Each matched
all 24 reference responses and stops. The 16 measured requests produced
754 IDs per server. DSpark accepted 536 of 1,568 verified proposals in
224 steps per order. Neither server saw preemption or cache hits.

Times are in milliseconds. Decode counts IDs after the first through the
final token event, including the stop. Values show the median and range
over 16 requests. Inclusive engine prefill uses the two group means.

| First server and job | Metric | Target | DSpark |
| --- | --- | --- | --- |
| [Target, 13369](https://github.com/n1024829/vllm-mi250/pull/530#issuecomment-8293371759) | First ID | 168.55 (157.95–170.96) | 182.98 (164.02–190.57) |
| Target, 13369 | Decode IDs/s | 36.00 (35.99–36.02) | 65.99 (61.37–76.75) |
| Target, 13369 | Full request | 1414.21 (1223.79–1671.59) | 881.57 (711.44–1030.41) |
| Target, 13369 | Inclusive prefill | 143.95 (143.82–144.08) | 139.27 (137.98–140.55) |
| Target, 13369 | Sampled peak HBM, bytes | 63,720,718,336 | 63,847,006,208 |
| [DSpark, 13382](https://github.com/n1024829/vllm-mi250/pull/530#issuecomment-8294283745) | First ID | 166.33 (157.49–170.20) | 189.92 (176.07–193.47) |
| DSpark, 13382 | Decode IDs/s | 36.27 (36.20–36.42) | 65.94 (61.36–76.79) |
| DSpark, 13382 | Full request | 1402.33 (1213.22–1655.95) | 888.54 (723.10–1034.60) |
| DSpark, 13382 | Inclusive prefill | 141.12 (141.06–141.18) | 145.59 (145.55–145.63) |
| DSpark, 13382 | Sampled peak HBM, bytes | 63,720,710,144 | 63,847,010,304 |

The paired DSpark to target decode rate ratio was
1.833 (1.704–2.131) with the target first and
1.817 (1.692–2.118) with DSpark first. These short serial tests
do not establish production throughput.

#### Image preprocessing, vision and decoder prefill on 2 January 2027

Separate runs at `44204faf` used the same serial workload and synchronized
the device around each vision and target decoder call. Each request
produced 96 BF16 patches and 96 projected rows before the decoder processed
all 123–125 prompt positions. The decoder measurement includes feature
taps when enabled. Every stream matched the reference through its stop.

The table shows wall time in milliseconds, median and range over 16
requests per server after eight warmups. These stages exclude media
loading, input merge, logits, draft execution and sampling. Synchronization
changes the workload, so keep these times separate from first-token latency.

| First server and job | Stage | Target | DSpark |
| --- | --- | --- | --- |
| [Target, 13385](https://github.com/n1024829/vllm-mi250/pull/530#issuecomment-8294663962) | CPU preprocessing | 7.25 (1.82–7.85) | 7.20 (2.32–7.86) |
| Target, 13385 | Vision through projection | 14.03 (13.81–14.29) | 12.82 (12.72–13.04) |
| Target, 13385 | Target decoder forward | 119.13 (118.19–122.12) | 116.67 (115.39–118.96) |
| [DSpark, 13388](https://github.com/n1024829/vllm-mi250/pull/530#issuecomment-8295024420) | CPU preprocessing | 6.97 (1.92–7.80) | 6.88 (2.36–7.51) |
| DSpark, 13388 | Vision through projection | 13.87 (13.59–14.22) | 14.91 (14.21–15.24) |
| DSpark, 13388 | Target decoder forward | 121.73 (120.77–127.18) | 121.70 (120.69–124.61) |

#### Rollback

To restore image target-only serving, restart without `--speculative-config`,
keep the processor cache disabled and repeat the greedy colour comparison.
For text-only rollback also remove `--mm-processor-cache-gb` and the pixel
override, then restart with `mini-4k.yaml`. In both launch orders the fresh
text server rejected the image with HTTP 400 and returned `5` with the same
51 token IDs and stop.

## Experimental two-image chat at 4K

Use [mini-two-images-4k.yaml](../../configs/mini-two-images-4k.yaml)
on one MI210 with TP1 and the locked Mini target. Keep speculation,
prefix caching and the processor cache off. Use the same
`VLLM_MAX_IMAGE_PIXELS=409600` override as for one image. The override
applies to each image. Each side must also fit within 640 pixels.

Count the marker and padded visual positions for each image separately.
Two 480×320 stills use 194 positions. Two 640×640 stills use 514
positions and 819,200 pixels, leaving 3,582 positions for rendered text,
chat framing and output combined. Keep the 512-token chunk size and
four-slot limit. The encoder runs eagerly.

### Vision comparison on 2 January 2027

MI210 job 13394 failed the exact repeated-image check before reaching
the largest repeated pair. Diagnostic job 13397 traced the difference
to BF16 linear calls on packed rows. The two-image profile now runs
these projections separately for each image while keeping attention
packed. The one-image profile retains its original path.

Job 13410 at `5fce190f` verified all 422 locked BF16 tensors. Each
single encode made 95 linear calls and each pair made 190, with 23
non-causal `flash_attn_varlen_func` calls in either case. All ten
projected spans across five pairs matched separate encodes exactly.
The pairs were AB, BA, AA, AC and DD. A was 41×81 pixels, B and C
were different 121×39 inputs and D was 640×640 (height × width).
Reversing the pair preserved placement. Changing only the second
image changed its projection and left the first unchanged. Both
repeated pairs matched exactly, including two 640×640 inputs.

Against the [dense reference](../../tests/helpers/mini_image_reference.py),
worst per-row relative L2 was 0.019233 for encoder output and 0.016421
for projection, within 0.05. Normalized patches and merged positions
matched exactly. Peak allocation for this component check was
2,686,544,896 bytes.

### Ordered answers and capacity on 2 January 2027

MI210 jobs 13410 and 13413 used commit
`5fce190f35d5b30441107cda8a3fe73468b16d98`, Mini revision
`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, vLLM
`0.35.0+rocm101` and BF16 KV. The SIF SHA256 was
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and the installed wheel SHA256 was
`e563b65d85d419afff5032b28cb8f7c06ac9125c3e2401a9591caf0666c797bb`.

Job 13413 started two fresh servers with the two-image profile.
The example below produced the same 245 prompt IDs for all four pairs.
Each serial encode used two separate sequences of length 385 and
returned 192 BF16 rows. Both servers returned identical greedy IDs
and natural stops for each pair.

| First square | Second square | Answer | Output tokens |
|---|---|---|---:|
| Red | Blue | `red blue` | 48 |
| Blue | Red | `blue red` | 48 |
| Red | Red | `red red` | 42 |
| Blue | Blue | `blue blue` | 42 |

On each server, two reversed pairs and a text request overlapped on
three distinct slots. All three matched their serial controls. One
server encoded both pairs in one 384-row batch. After a stream was
cancelled at its first token, the scheduler removed the request and
the worker released the slot. The next request reused it and returned
`blue red` with the original IDs. A third image returned HTTP 400 and
the next valid pair also matched exactly.

Two 640×640 images fit in a 4,095-token prompt with one output token.
A 4,096-token prompt requesting one more token returned HTTP 400.
The next 4,095-token request repeated the original IDs and length stop.
This checks capacity only. Both servers recorded zero preemptions and
graceful worker exits.

| Two-image server | Peak HBM sampled every 100 ms (bytes) | Peak allocated (bytes) | Peak reserved (bytes) |
|---|---:|---:|---:|
| First | 64,497,082,368 | 63,041,494,528 | 63,579,357,184 |
| Second | 64,283,201,536 | 63,041,898,496 | 63,365,447,680 |

The one-image restart rejected a pair and reproduced the single-image
IDs and stops for blue and red. Both text-only runs rejected images and
returned `5` with the same 51 output IDs and stop as job 13320. All
servers completed API shutdown. The initial text and single-image runs
each logged a shared-memory cleanup warning. Sampled HBM returned to
the initial level before the next model loaded. Sampling ended during
final text teardown. Only the two-image workers explicitly logged
graceful exit. These checks cover target-only correctness at 4K.
Graph replay, speed, DSpark with two images and longer contexts remain
unverified for this profile.

### Send two interleaved images

Start the server as in the [colour comparison](#reproduce-the-colour-comparison)
using the two-image configuration. Keep the imports and `url, model`
line from that client and replace the rest with the following code.

~~~python
def square(colour):
    image = Image.new("RGB", (480, 320), "white")
    ImageDraw.Draw(image).rectangle((115, 35, 364, 284), fill=colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": data}}


question = (
    "What color is each square? Reply with only the two color words "
    "in image order, separated by a space."
)
for first, second in (("red", "blue"), ("blue", "red"), ("red", "red"), ("blue", "blue")):
    parts = [
        {"type": "text", "text": "First image:"},
        square(first),
        {"type": "text", "text": "Second image:"},
        square(second),
        {"type": "text", "text": question},
    ]
    body = dict(
        model=model, messages=[dict(role="user", content=parts)],
        temperature=0, seed=447, reasoning_effort="none",
        max_tokens=256, return_token_ids=True,
    )
    request = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        choice, = json.load(response)["choices"]
    answer = choice["message"]["content"]
    print(first, second, answer, choice["finish_reason"])
    assert choice["finish_reason"] == "stop"
    assert answer.strip().casefold() == first + " " + second
~~~

For one-image rollback, restart with `mini-image-4k.yaml` and the
same per-image pixel override. Check that the pair returns HTTP 400
and that the one-image client still answers both colours. For text
rollback, remove the override, restart with `mini-4k.yaml` and verify
image rejection and the original greedy text IDs and stop.

## Mooncake offload contract and MI210 qualification

Off default. [The shared Mooncake contract](../guides/mooncake-offload-contract.md)
adds explicit opt-in `CDNA2MooncakeStoreConnector` admission for Mini's hybrid
conv/attention cache and DSpark draft state using the shared #118 interface,
and extends the #175 direct `MooncakeConnector` P/D and combined
`MultiConnector` (`MooncakeConnector` first, project Store wrapper second)
contract and guarded admission to the same official Mini profiles in #176.
It preserves the existing Mini `kv_transfer_config` rejection and reference
path when `VLLM_CDNA2_MOONCAKE` is disabled, and reads the official DSpark
configuration and publisher precision without changing either. The admitted
Mini profiles are the official 4K profile (target-only or DSpark) and packed
256K DSpark profiles; unsupported geometry, draft state, DSpark
context-KV/lookahead interface, layout, precision or speculation/length
combinations fail closed. The layout uses vLLM 0.35's default LBNHC packing
(preserved by the Mini-only P/D layout preference override), 13 groups with
DSpark (12 target-only), 8-token request hashes, layout-bound namespaces and
separate draft state signatures/keys. Direct P/D and combined P/D+Store use
the same role, child-order, engine-id, timeout, lease, lookup-breaker and
first-child-load/both-children-save semantics as Nano; P and D must use the
same Mini profile and, for DSpark profiles, the same official DSpark
configuration because the pinned connector requires matching draft context KV
on both endpoints. CPU contract tests cover hashes, namespaces, metrics,
rollback, direct/combined admission and failure paths using only CPU
stand-ins. #176 records no device P/D or combined-offload claim for Mini;
device qualification remains #179, and 256K probabilistic DSpark profiles
remain contract-admitted without device qualification.

Real device qualification on MI210 is recorded in the
[Mini Mooncake qualification report](../research/2026-12-28-mini-mooncake-mi210.md).
One MI210 node offloaded a 256-token hybrid conv/attention/DSpark prefix to a
Mooncake Store host-DRAM owner over RDMA (`mlx5_0`) with the official 4K
DSpark greedy profile, preserving publisher BF16/NVFP4 precision: 68 contract
keys (66,060,288 bytes) were stored and the fresh restarted consumer loaded
62 keys (59,768,832 bytes), reporting 256 cached tokens, 256 external
prefix-cache hits and zero local prefix-cache hits. Two MI210 nodes shared
one **575,374,622,720-byte (535.86 GiB)** host-DRAM pool over InfiniBand RDMA
(395,975,852,032 bytes from node A and 179,398,770,688 bytes from node B) with
the same budget policy as the Nano qualification; in both directions a fresh
consumer on the opposite node loaded the producer's 62-key prefix
(59,768,832 bytes) with 256 cached tokens, 256 external prefix-cache hits and
zero local hits. Teacher reference checks (16 and 64 decisions), exact output
parity and flag-off rollback passed. Model-specific limits: the official 4K
profile requires local prefix caching disabled, so local prefix-cache hits
are zero by configuration and the offload is observed through external hits,
`cached_tokens` and Store bytes; the 256K probabilistic DSpark profiles are
contract-admitted but not device-qualified here. The pinned Mooncake ROCm
wheel/image comes from #117; Nano single-node (#120), Nano two-node (#121) and
Mini single/two-node (#122) MI210 offload are qualified. Nano
pool lifecycle/failure coverage is recorded in the
[Nano lifecycle qualification](../research/2026-12-28-nano-mooncake-lifecycle-mi210.md);
Mini-specific lifecycle/failure coverage remains deferred, and performance
claims remain outstanding. Mini remains experimental and Mooncake offload is
opt-in and off by default. The
[Milestone 7 evidence audit](../research/2026-12-28-mooncake-milestone-7-audit.md)
records tested profiles, transport, limits, non-results and explicit non-claims.

The [combined P/D plus Store MI210 qualification](../research/2026-12-31-mini-combined-pd-store-mi210.md)
passed on two exclusive MI210 nodes using the project-admitted pinned
`MultiConnector` with ordered children `[MooncakeConnector, CDNA2MooncakeStoreConnector]`
and a shared host-DRAM Mooncake Store pool, with the official Mini 4K greedy
DSpark profile, hybrid conv/attention and draft-state contract (13 groups, 99
layers) and unchanged publisher precision. On the TP1 run over InfiniBand RDMA
(`mlx5_0`, protocol `rdma`), the prefill worker transferred **72,744,960 bytes**
directly to decode in one transfer (99 descriptors covering every contracted
state layer) and wrote **59,768,832 bytes** across **62 Store contract keys**;
the decode worker used the direct child (`p2p=257`, zero Store GET bytes) and
matched the non-disaggregated reference exactly. After stopping prefill and the
proxy, a fresh decode worker loaded the aligned 256-token prefix from the Store
(62 keys / 59,768,832 GET bytes, `cached_tokens=256`, `external_unspecified=256`,
`p2p=0`, `local_compute=1`, zero local prefix hits) with exact parity. All
workers passed the strict Mini 16- and 64-decision teacher-forced reference
checks (largest gap below 0.02 nat). P/D-only, offload-only and Mooncake-off
reference rollbacks, observed host-DRAM pool budget, bounded memory, clean
shutdown and artifact cleanup all passed. Mini 256K/probabilistic profiles,
TP2/heterogeneous-TP Mini, failure/capacity matrices, GPU-direct, TCP and
performance claims remain outside this qualification.
