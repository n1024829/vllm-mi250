"""No devices. Exercise the installed runtime and compile the longest ordered kernels."""

import pytest


def test_real_nano_bindings():
    from vllm_cdna2.models.mistral5_nano import integration, layout
    from vllm_cdna2.models.mistral5_nano.nano_study import check_triton
    from vllm_cdna2.models.mistral5_nano.qualification_worker import sampling

    check_triton()
    cfg = integration.NanoConfig(**layout.hf_config())
    assert cfg.model_type == "cdna2_nano"
    assert integration.draft_config(cfg).architectures == [layout.DRAFT]
    assert sampling(64).max_tokens == 64
    assert sampling(8, ignore_eos=True).ignore_eos


@pytest.mark.parametrize("width", [128, 2048])
def test_compile_ordered_attention(width):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix, _score

    for fn, signature in [
        (_score, dict(Q="*bf16", Rows="*fp32", S="*fp32")),
        (_mix, dict(A="*fp32", Rows="*fp32", Y="*bf16")),
    ]:
        compiled = triton.compile(
            ASTSource(fn=fn, signature={**signature, "Lengths": "*i32"}, constexprs={"N": width}),
            target=GPUTarget("hip", "gfx90a", 64),
            options={"num_warps": 1, "num_stages": 1, "enable_fp_fusion": False},
        )
        assert compiled.asm["hsaco"]


def test_nano_profile_matches_loader(tmp_path):
    from pathlib import Path

    from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    from vllm_cdna2.models.mistral5_nano.qualification import settings

    profile = Path(__file__).resolve().parents[2] / "configs/nano-4k.yaml"
    parsed = make_arg_parser(FlexibleArgumentParser()).parse_args([str(tmp_path), "--config", str(profile)])
    validate_parsed_serve_args(parsed)
    for key, value in settings(tmp_path, 0).items():
        if key != "model":
            assert getattr(parsed, key) == value, key


@pytest.mark.parametrize("helper", ["nano_prefill.py", "nano_sparse_query.py"])
def test_multirow_kernel_interpreter(helper):
    import os
    import subprocess
    import sys
    from pathlib import Path

    path = Path(__file__).parents[1] / "helpers" / helper
    subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, timeout=120, check=True
    )


def test_ordered_attention_checks_bound_limit_before_page_write():
    from types import SimpleNamespace as NS

    import torch

    from vllm_cdna2.models.mistral5_nano.candidate import Ordered

    # Exercise the instance limit without allocating any cache or starting a kernel.
    pages = NS(draft=False, write=lambda *args: pytest.fail("Wrote past context limit"))
    q = torch.empty(1, 16, 256)
    for limit in (4096, 8192, 65536, 262144):
        batch = NS(maximum=limit + 1, slots=[0])
        with pytest.raises(ValueError, match=f"within {limit} positions"):
            Ordered.attend(NS(context_limit=limit), pages, batch, q, None, None, None, None)
