"""Optional CPU replay of vLLM's thinking kernels on synthetic Mini streams.

Run in an isolated process with PYTHONPATH=. TRITON_INTERPRET=1 and the path
to the pinned vLLM source root. Only storage and host transfers are simulated.
"""

import ast
import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import triton
import triton.language as tl

from tests.helpers.dspark_interpret import Buffer
from vllm_cdna2.io import sha
from vllm_cdna2.models.inkling2_mini.mini_frames import END, EOS, MODEL, TEXT, THINK


class Tensor(Buffer):
    def __init__(self, data):
        super().__init__(data)
        self.shape = data.shape

    def stride(self, axis=None):
        return super().stride() if axis is None else self.a.strides[axis] // self.a.itemsize

    def index_fill_(self, axis, index, value):
        assert axis == 0
        self.a[index] = value


class Uva:
    def __init__(self, count, dtype):
        self.np = np.zeros(count, dtype)
        self.gpu = Tensor(self.np)

    def copy_to_uva(self):
        pass  # Both views share host storage.


def load(root):
    """Load the pinned V2 interface and thinking implementation in this process only."""
    prefix = "vllm.v1.worker.gpu.sample."
    interface = root / "logits_processor/interface.py"
    source = root / "thinking_budget.py"
    assert sha(interface) == "a5f483282b3df1f818f466fed7fee70533437341187c9edf57394c311b80fa63"
    assert sha(source) == "89d4255450c1659c6d3f49dbfc0e8af5035904cdd98e3e8fc0a1bd21650203d0"
    spec = spec_from_file_location(prefix + "logits_processor", interface)
    v2 = module_from_spec(spec)
    sys.modules[spec.name] = v2
    spec.loader.exec_module(v2)

    storage = SimpleNamespace(
        int32=np.int32,
        int64=np.int64,
        Tensor=Tensor,
        tensor=lambda data, dtype, device: Tensor(np.array(data, dtype=dtype)),
        zeros=lambda shape, dtype, device: Tensor(np.zeros(shape, dtype=dtype)),
        full=lambda shape, value, dtype, device: Tensor(np.full(shape, value, dtype=dtype)),
    )
    tree = ast.parse(source.read_text())
    tree.body = [x for x in tree.body if isinstance(x, (ast.ClassDef, ast.FunctionDef, ast.Assign))]
    env = dict(
        __name__="thinking_only",
        triton=triton,
        tl=tl,
        torch=storage,
        np=np,
        UvaBackedTensor=Uva,
        RequestState=object,
        SamplingParams=object,
        LogitsContext=v2.LogitsContext,
        async_tensor_h2d=lambda data, dtype, device: np.array(data, dtype),
    )
    exec(compile(tree, str(source), "exec"), env)
    sys.modules[prefix + "thinking_budget"] = SimpleNamespace(ThinkingBudgetState=env["ThinkingBudgetState"])
    return v2


def replay(root):
    v2 = load(root / "vllm/v1/worker/gpu/sample")
    from vllm_cdna2.models.inkling2_mini.response_policy import MiniResponsePolicy

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="inkling2_loop")),
        reasoning_config=SimpleNamespace(
            reasoning_parser="inkling",
            reasoning_start_token_ids=[THINK],
            reasoning_end_token_ids=[END],
            natural_reasoning_end_token_ids=[END],
        ),
    )
    ids = np.zeros((3, 4096), np.int32)
    lengths = np.zeros(3, np.int32)
    req = v2.LogitsProcRequestState(
        "cpu",
        len(lengths),
        201000,
        SimpleNamespace(gpu=Tensor(ids)),
        None,
        None,
        SimpleNamespace(gpu=Tensor(lengths)),
    )
    policy = MiniResponsePolicy(cfg, req)

    def admit(slot, limit, **kwargs):
        sp = dict(
            max_tokens=limit,
            temperature=0,
            skip_special_tokens=False,
            ignore_eos=False,
            eos_token_id=EOS,
            min_tokens=0,
            stop=[],
            stop_token_ids=[],
            structured_outputs=None,
            allowed_token_ids=None,
            logit_bias=None,
            bad_words=None,
            thinking_token_budget=None,
            trace_decode_token_ids=None,
            prompt_logprobs=None,
        )
        sp.update(kwargs)
        params = SimpleNamespace(**sp)
        active = policy.add_request(slot, params)
        assert vars(params) == sp
        lengths[slot] = 0
        return active

    def buf(data):
        return Tensor(np.array(data, dtype=np.int32))

    def run(case, inputs, expected):
        owners, expanded, local, fed = [], [], [], []
        for slot, history, drafts in inputs:
            owners.append(slot)
            # Draft suffixes may be rejected. Committed prefixes must stay intact.
            assert ids[slot, : lengths[slot]].tolist() == history[: lengths[slot]]
            ids[slot, : len(history)] = history
            lengths[slot] = len(history)
            expanded.extend([slot] * (1 + len(drafts)))
            local.extend(range(1 + len(drafts)))
            fed.extend([history[-1]] + drafts)
        ctx = v2.LogitsContext(
            buf(expanded), buf(owners), np.array(owners, np.int32), buf(local), buf(fed), None, None
        )
        logits = Tensor(np.zeros((len(expanded), req.vocab_size), np.float32))
        assert policy.apply(logits, ctx) is logits
        changed = np.argwhere(logits.a != 0).tolist()
        assert changed == [[i, END] for i in expected], (case, changed)
        assert all(logits.a[i, END] > 0 for i in expected)
        print(case, "PASS", len(expanded), "rows")

    def think(n):
        return [MODEL, THINK] + [8] * n

    assert admit(0, 256) and admit(1, 128)
    assert not admit(2, 128, ignore_eos=True)
    policy.apply_staged_writes()
    run("unmodified prefixes", [(0, think(191), []), (1, think(63), []), (2, think(126), [])], [])
    run(
        "boundaries 194 and 66, reordered",
        [(1, think(64), []), (2, think(126), []), (0, think(192), [])],
        [0, 2],
    )
    run(
        "natural response after reasoning",
        [(1, think(64) + [END, MODEL, TEXT, 41], []), (0, think(192) + [END], [])],
        [],
    )
    assert admit(1, 128)
    policy.apply_staged_writes()
    run("reopen under allowance", [(1, think(64) + [END] + think(1), [])], [])
    run("reopen at allowance", [(1, think(64) + [END] + think(64), [])], [0])
    assert admit(1, 128)
    assert not admit(0, 256, thinking_token_budget=224)
    policy.apply_staged_writes()
    run(
        "width 8 and slot reuse", [(0, think(227), []), (1, think(62), [8, 8, END, MODEL, TEXT, 5, END])], [3]
    )
    run("rejected draft suffix", [(1, think(63), [END, MODEL, TEXT, 5, END, EOS, 10])], [])
    assert admit(0, 64)
    policy.apply_staged_writes()
    run("immediate close", [(0, think(0), [])], [0])
    run("natural closure", [(1, think(63) + [END, MODEL, TEXT, 4, END], [])], [])


if __name__ == "__main__":
    if not __debug__ or os.environ.get("TRITON_INTERPRET") != "1" or triton.__version__ != "3.9.0":
        raise RuntimeError("Require the Triton 3.9.0 CPU interpreter and enabled assertions")
    replay(Path(sys.argv[1]))
