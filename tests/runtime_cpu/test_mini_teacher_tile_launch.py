"""Trace the Mini launch without a device and compile the actual tiles for gfx90a."""

from types import SimpleNamespace


def test_unsplit_teacher_geometry(monkeypatch, tmp_path):
    import importlib

    import torch
    import triton
    import vllm.triton_utils as triton_utils
    import vllm.triton_utils.importing as triton_importing
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    # The CPU runtime image ships vLLM's Triton placeholder. Force the real
    # module before importing the JIT kernels needed for offline compilation.
    triton_importing.HAS_TRITON = True
    importlib.reload(triton_utils)

    from vllm_cdna2.kernels.common.attention import untuned as ops
    from vllm_cdna2.models.inkling2_mini import probe_detail

    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "untuned")
    for key in ("UNSPLIT", "LAYER", "TEACHER_TILE"):
        monkeypatch.setenv(f"VLLM_CDNA2_{key}_DIAGNOSTIC", "1")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName="gfx90a")
    )
    from vllm_cdna2.models.inkling2.backend import attention, sconv

    real = ops._rel_attention_kernel
    grids = []

    class Capture:
        def __getitem__(self, grid):
            def capture(*args, **opts):
                n = len(args[0])
                assert n in (1, 144)
                assert args[8].tolist() == [0, n]
                assert args[7].tolist() == [133 if n == 1 else 144]
                warps = opts.pop("num_warps")
                stages = opts.pop("num_stages")
                grids.append((n, grid, opts["BLOCK_Q"] * opts["BLOCK_H"], warps))
                assert len(args) == 26 and real.arg_names[len(args) :] == list(opts)
                sig = dict(
                    zip(
                        real.arg_names, ["*bf16"] * 4 + ["*fp32"] * 2 + ["*i32"] * 3 + ["fp32"] + ["i32"] * 16
                    )
                )
                attrs = {(i,): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for i in range(9)}
                src = ASTSource(fn=real, signature=sig, constexprs=opts, attrs=attrs)
                obj = triton.compile(
                    src,
                    target=GPUTarget("hip", "gfx90a", 64),
                    options=dict(num_warps=warps, num_stages=stages),
                )
                assert obj.asm["hsaco"]
                assert not opts["SPLIT"]
                args[4].zero_()
                args[5].zero_()

            return capture

    monkeypatch.setattr(ops, "_rel_attention_kernel", Capture())
    monkeypatch.setattr(ops, "gate_sink", lambda *a: None)

    def idx(xs):
        return torch.tensor(xs, dtype=torch.int32)

    def bf(*s):
        return torch.zeros(s, dtype=torch.bfloat16)

    def call(fn, n):
        x = bf(n, 24, 128)
        kv = bf(3, 64, 8, 128)
        fn(
            x,
            kv,
            kv,
            bf(n + 128, 24, 1280),
            bf(n, 3072),
            bf(n, 24),
            bf(n, 3072),
            block_table=idx([[0, 1, 2]]),
            cache_seqlens=idx([133 if n == 1 else 144]),
            cu_seqlens_q=idx([0, n]),
            max_seqlen_q=n,
            num_actual_tokens=n,
            softmax_scale=128**-0.5,
            window=-1,
        )

    call(ops.gated_rel_attention, 1)
    seen = []

    def observe(stage, tensor, **kwargs):
        if stage == "query_bound":
            seen.append(tensor.flatten().tolist())

    current = {"layer": 5, "positions": idx([132])}
    # Restore every worker-only hook after this test.
    for module, key in (
        (ops, "_launch"),
        (attention, "gated_rel_attention"),
        (attention, "rel_decode_attention"),
        (sconv, "short_conv"),
    ):
        monkeypatch.setattr(module, key, getattr(module, key))
    probe_detail.install(current, observe, tmp_path)
    call(attention.gated_rel_attention, 1)
    current["positions"] = idx(list(range(144)))
    call(attention.gated_rel_attention, 144)
    assert seen == [[144], [144] * 144]
    assert grids == [(1, (1, 8, 1), 128, 8), (1, (5, 8, 1), 128, 8), (144, (5, 8, 1), 128, 8)]
