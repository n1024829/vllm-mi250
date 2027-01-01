"""Offline selector and removed-kernel checks for the M2.62 vocabulary head."""

import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

KERNEL_MODULE = "vllm_cdna2.models.mistral5_nano.vocab_head_kernel"


def test_removed_kernel_module_is_absent():
    assert importlib.util.find_spec(KERNEL_MODULE) is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(KERNEL_MODULE)
    assert KERNEL_MODULE not in sys.modules


@pytest.mark.parametrize("mode", ["tiled_bf16", "tiled"])
def test_selector_rejects_removed_tiled_value_before_imports(mode):
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys\n"
        "from vllm_cdna2.models.mistral5_nano import vocab_head\n"
        "try:\n"
        "    vocab_head.options()\n"
        "except ValueError as exc:\n"
        "    assert vocab_head.FLAG in str(exc)\n"
        "else:\n"
        "    raise AssertionError('removed tiled mode accepted')\n"
        "assert not hasattr(vocab_head, 'TILED_BF16')\n"
        "assert not {'torch', 'triton', 'vllm',\n"
        "    'vllm_cdna2.models.mistral5_nano.vocab_head_kernel'}.intersection(sys.modules)\n"
    )
    env = {**os.environ, "VLLM_CDNA2_NANO_VOCAB_HEAD": mode}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    subprocess.run([sys.executable, "-c", code], env=env, timeout=60, check=True)


def test_selector_and_off_path_do_not_import_torch_or_kernel():
    code = (
        "import sys\n"
        "from vllm_cdna2.models.mistral5_nano import vocab_head\n"
        "assert vocab_head.options() == 'off'\n"
        "assert vocab_head.MODES == ('off', 'cached_fp32', 'mtp_cached_fp32')\n"
        "assert vocab_head.check_mode('cached_fp32') == 'cached_fp32'\n"
        "assert vocab_head.prepare(object(), 'off') is None\n"
        "assert not {'torch', 'triton', 'vllm',\n"
        "    'vllm_cdna2.models.mistral5_nano.vocab_head_kernel'}.intersection(sys.modules)\n"
    )
    env = {**os.environ}
    env.pop("VLLM_CDNA2_NANO_VOCAB_HEAD", None)
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    subprocess.run([sys.executable, "-c", code], env=env, timeout=60, check=True)
