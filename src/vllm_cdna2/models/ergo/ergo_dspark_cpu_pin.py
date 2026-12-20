"""Exercise selected source-pinned vLLM DSpark functions without importing the engine."""

import __future__

import ast
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F

from vllm_cdna2.cli.compat import check_release
from vllm_cdna2.runtime import runtime


def _read_function(path, name, **env):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    (node,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    tree.body = [node]
    node.decorator_list = []
    env.update(torch=torch)
    exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag), env)
    return env[name]


def pinned(source, config):
    check_release(source)
    root = source / "vllm"
    model = root / "model_executor/models/qwen3_dspark.py"
    backbone = root / "model_executor/models/qwen3_dflash.py"
    worker = root / "v1/worker/gpu"
    spec = worker / "spec_decode"
    chain = spec / "dspark/speculator.py"
    hf = NS(**config)
    policy = NS(draft_model_config=NS(hf_config=hf))
    capture = _read_function(spec / "eagle/eagle3_utils.py", "get_eagle3_aux_layers_from_config")(policy)
    anchor = _read_function(spec / "dspark/config.py", "sample_from_anchor")(NS(spec_config=policy))
    block = _read_function(spec / "dflash/config.py", "num_query_tokens")(
        NS(sample_from_anchor=anchor, num_speculative_tokens=hf.block_size)
    )
    sliding = dict(_SLIDING_ATTENTION="sliding_attention")
    causal = _read_function(backbone, "_dflash_layer_causal", **sliding)
    resolve = _read_function(backbone, "_resolve_layer_attention", _dflash_layer_causal=causal, **sliding)
    windows = [resolve(hf, layer) for layer in range(hf.num_hidden_layers)]
    if capture != (2, 17, 32, 47, 62) or not anchor or block != 8 or windows != [(32768, True)] * 5:
        raise ValueError("Review the Ergo draft against vLLM capture, anchor and attention semantics")

    greedy = _read_function(worker / "sample/greedy_argmax.py", "greedy_argmax")
    sample = _read_function(chain, "_sample_logits", greedy_argmax=greedy)
    advance = _read_function(chain, "_markov_step")
    run = _read_function(chain, "_sample_markov_chain")
    confidence = _read_function(chain, "_confidence")
    forward = _read_function(model, "forward")
    probability = _read_function(model, "compute_confidence")
    embed = _read_function(model, "embed")
    project = _read_function(model, "bias")
    remap = _read_function(model, "map_draft_to_target")

    def replay(hidden, base, previous, w1, w2, weight, bias):
        # Keep the vLLM sequential logic, confidence path and greedy sampler.
        # Replace the runtime embedding, linear layer and logits processor on CPU.
        b, n = base.shape[:2]
        if n != block:
            raise ValueError("Expected one full Ergo block")
        markov = NS(markov_w1=lambda x: F.embedding(x, w1), markov_w2=w2)
        head = NS(with_markov=True, proj=lambda x: F.linear(x, weight.float(), bias.float()))
        draft = NS(model=NS(confidence_head=lambda x, m: forward(head, x, m)), draft_id_to_target_id=None)
        draft.markov_embed = lambda prev: embed(markov, prev)
        draft.markov_bias = lambda m: project(markov, m, lambda w, x: F.linear(x, w))
        draft.compute_confidence = lambda x, m: probability(draft, x, m)
        draft.map_draft_to_target = lambda ids: remap(draft, ids)
        state = NS(
            model=draft,
            num_speculative_steps=n,
            _fuse_markov_bias=False,
            use_confidence_head=True,
            draft_logits=None,
            _step_cols=torch.arange(n),
            _maybe_predict_acceptance=lambda *args: None,
        )
        state._markov_step = lambda *args: advance(state, *args)
        state._sample_logits = lambda *args: sample(state, *args)
        state._confidence = lambda *args: confidence(state, *args)
        inputs = previous.new_full((b, n), hf.dflash_config["mask_token_id"])
        inputs[:, 0] = previous
        ids = torch.empty_like(inputs)
        probs = run(
            state,
            base,
            hidden.flatten(0, 1),
            inputs.flatten(),
            torch.arange(b)[:, None].expand(b, n),
            torch.arange(1, n + 1).expand(b, n),
            ids,
            prev_indices=torch.arange(0, b * n, n),
        )
        return ids, probs

    return dict(
        vllm_commit=runtime()["vllm_commit"],
        capture=capture,
        anchor_first=anchor,
        queries=block,
        window_causal=windows,
    ), replay
