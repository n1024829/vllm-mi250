# Inkling 2 Mini

On one 64 GiB MI210, two independent histories each reused 262,144 cached tokens. The warm turns reached 49.95 tokens/s combined. The separate 4K fused study reached 83.60–83.85 single-user decode tokens/s with a first-token penalty. Fusion stays experimental. MI250 scaling is unmeasured.

[Study](../research/2026-12-19-mi210-results.md) · [Roadmap](../../ROADMAP.md)

## Experimental one-image chat at 4K

The opt-in [image profile](../../configs/mini-image-4k.yaml) was tested
on one MI210 with one still image per request, TP1, BF16 KV,
512-token prefill chunks and decode graphs. Keep speculation and prefix
caching off. The 4K and 256K text profiles still accept zero images.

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
