# Stock Mini vision timing protocol, 2 January 2027

The question for #460 is whether stock non-causal attention consumes
enough of the visual tower latency to justify testing a different kernel.
No kernel has changed. No timing is available yet.

Use the #447 MI210 component environment with the locked Mini checkpoint,
one TP1 worker and no speculation. Run each direction in a fresh process.
The initial screen uses 41 × 81 and 640 × 640 inputs from #447. Only after
#458 qualification, add `--large` to **both** commands to include the
1280 × 720, 1920 × 1080, 1081 × 1921 and 2048 × 2048 cases.

```sh
python -m tests.helpers.mini_vision_cost
python -m tests.helpers.mini_vision_cost --reverse
```

Each launch first runs the independent #447 reference gate on every
selected size. The inputs are regenerated from seed 447 in the same order
before reversal. A failed gate stops timing. Every measured and warm-up
call must reproduce the stock BF16 projection exactly. Reject any changed
patches, shape, scaling, dtype, causal mode, boundary, or call count.
Preserve any failures.

Report three warm-ups and eleven samples per size and direction. Keep
the median, range and individual measurements. CPU preprocessing starts
from a decoded image. GPU events cover the stock visual tower with
preloaded pixels. A second measurement wraps patch projection, QKV and
output projections, 23 attention calls, 23 MLP calls and the final two
projector linears. Timings for these modules exclude other work such as
normalisation, residuals, rotary encoding and the final GELU. Compare
instrumented and plain totals for overhead. Do not sum medians or infer
end-to-end prefill from these values.

Record allocator bytes before the plain call, peak during the call, the
increment and returned output bytes. The increment includes the output
and any live temporaries. It cannot isolate kernel scratch or quantify
whole-server HBM. Keep backend name, exact revision, runtime and hardware
with every receipt.

For the first latency decision, investigate an attention alternative
only if attention reaches 25% of the instrumented tower median in **both**
orders at the qualified largest size and instrumentation changes median
time by at most 10% relative to the plain tower. Otherwise keep stock
and investigate the measured bottleneck or measurement overhead. Check
capacity pressure separately. Still require serving traces separating
decoder prefill and decode, matched drawing answers, changed pixels,
numerical coverage, real workspace and HBM, repeated runs and text
rollback before a performance conclusion. Roll back by omitting the
measurement command. No deployment configuration changes.
