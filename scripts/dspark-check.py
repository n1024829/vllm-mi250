"""Inspect real stock config classes and exercise selected method bodies on CPU."""

import argparse
import ast
import glob
import importlib.util
import json
import os
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn
from transformers import Qwen3Config

from cdna2 import dspark, ergo_dspark, plugin
from cdna2.compat import check_release
from cdna2.dspark_cpu import reference
from cdna2.dspark_emulate import CpuDraft, cap
from cdna2.io import read, save
from cdna2.models import DATA, MINI, models
from cdna2.runtime import verified_site


def function(file, name, **globals_):
    # Execute only a named method, without initializing vLLM's platform.
    import __future__

    tree = ast.parse(file.read_text(encoding="utf-8"))
    (node,) = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name]
    node.decorator_list = []
    tree.body = [node]
    exec(compile(tree, str(file), "exec", flags=__future__.annotations.compiler_flag), globals_)
    return globals_[name]


def loader_files(root):
    """Run stock local selection in isolation, with the remote hook disabled."""
    src = root / "model_executor/model_loader"
    utils = src / "weight_utils.py"
    index = function(utils, "get_safetensors_files_in_index", os=os, json=json)
    select = function(
        utils,
        "filter_duplicate_safetensors_files",
        os=os,
        SAFE_WEIGHTS_NAME="model.safetensors",
        get_safetensors_files_in_index=index,
    )
    index_name = "model.safetensors.index.json"
    prepare = function(
        src / "default_loader.py",
        "_prepare_weights",
        os=os,
        glob=glob,
        SAFE_WEIGHTS_INDEX_NAME=index_name,
        filter_duplicate_safetensors_files=select,
        maybe_download_from_modelscope=lambda *args: None,
    )
    target = "model-00001-of-00001.safetensors"
    loader = NS(load_config=NS(load_format="safetensors"))
    found = {}
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        save(folder / index_name, {"weight_map": {"embedding": target}})
        for name in (target, dspark.WEIGHT):
            (folder / name).touch()
        for label, patterns, name in (
            ("index", None, target),
            ("target", [target], target),
            ("draft", [dspark.WEIGHT], dspark.WEIGHT),
        ):
            _, paths, safe, _ = prepare(loader, directory, None, None, False, patterns)
            assert safe and paths == [str(folder / name)]
            found[label] = name
    return found


def captures(site, c):
    # Real AMD loop and partial-block cloning, one CPU marker per _run_layer.
    loop = site / "cdna2_inkling/loop.py"
    tree = ast.parse(loop.read_text(encoding="utf-8"))
    (model,) = [cls for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == "Inkling2LoopModel"]
    tree.body = [node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "forward"]
    env = dict(torch=torch, attn_res=lambda *args: None)
    exec(compile(tree, str(loop), "exec"), env)
    n = 0

    def step(i, pass_idx, stack, *args):
        nonlocal n
        n += 1
        stack[0].fill_(n)
        return 0, [torch.tensor([[777.0]])]

    obj = NS(
        loop_core=range(6, 18),
        config=NS(num_loop_passes=3, log_scaling_n_floor=None),
        _max_loop_blocks=lambda: 2,
        layers=[NS(attn_norm=None)] * 24,
        _run_layer=step,
        attn_res=NS(output_query=None, attn_queries=[None] * 24),
        norm=None,
        aux_hidden_state_layers=tuple(c["target_layer_ids"]),
    )
    final, tensors = env["forward"](obj, None, torch.zeros(1, 1))
    assert [int(x.item()) for x in tensors] == [5, 23, 41, 777] and tensors[-1] is final
    return [int(x.item()) for x in tensors]


@torch.inference_mode()
def tiny(site, name):
    c = dict(
        dspark.profile(name),
        hidden_size=16,
        head_dim=4,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        padded_vocab_size=32,
        vocab_size=29,
        markov_rank=8,
        sliding_window_size=5,
    )
    torch.manual_seed(904)
    w = {
        k: (torch.randn(shape) * 0.1 + (1 if "norm" in k else 0)).bfloat16()
        for k, shape in dspark.shapes(c).items()
    }

    class Embedding(nn.Embedding):
        def forward(self, ids):
            return self.embed_norm(super().forward(ids))

    embed = Embedding(32, 16).bfloat16()
    embed.embed_norm = nn.RMSNorm(16, eps=1e-6).bfloat16()
    embed.embed_norm.weight.copy_(torch.linspace(0.5, 1.5, 16))
    head = torch.randn(32, 16).bfloat16()
    model = CpuDraft(site, c, w, embed, head)
    assert model.draft.model.embed_norm is embed.embed_norm and model.draft.lm_head.weight is head
    w["fold_weight"] = (head.double() @ w["markov_head.hidden_out.weight"].double()).bfloat16()
    w["fold_bias"] = (head.double() @ w["markov_head.hidden_out.bias"].double()).bfloat16()
    taps = torch.randn(17, len(c["target_layer_ids"]), 16).bfloat16()
    ids, trace = model(taps, 7)
    expected, stages = reference(c, w, embed, head, taps, 7)
    assert ids == expected and len(ids) == 7 and max(ids) < 29
    for key, t in stages.items():
        torch.testing.assert_close(trace[key], t, rtol=0.02, atol=0.02, msg=lambda msg: f"{key} {msg}")
    # Exact order of all shards including QKV, context K/V and SwiGLU.
    for i, layer in enumerate(model.draft.model.layers):
        for prefix, merged, parts in (
            ("self_attn", layer.self_attn.qkv_proj, ["q_proj", "k_proj", "v_proj"]),
            ("self_attn", layer.self_attn.kv_proj_ctx, ["k_proj_ctx", "v_proj_ctx"]),
            ("mlp", layer.mlp.gate_up_proj, ["gate_proj", "up_proj"]),
        ):
            assert torch.equal(
                merged.weight, torch.cat([w[f"layers.{i}.{prefix}.{part}.weight"] for part in parts])
            )
    return ids


def main(source, site, output):
    if output.exists():
        raise ValueError("Choose a fresh output")
    check_release(source)
    result = dict(site=verified_site(site), models={})
    (ep,) = [
        e
        for d in metadata.distributions(path=[str(site)])
        for e in d.entry_points
        if e.group == "vllm.general_plugins"
    ]
    assert "cdna2" == ep.name and ep.load() is plugin.register
    assert Path(plugin.__file__).resolve().is_relative_to(site.resolve())
    if os.environ.get("CDNA2_INKLING"):
        raise ValueError("Run the offline entry point check with CDNA2_INKLING unset")
    ep.load()()  # inactive entry point, with no device imports
    root = source / "vllm"
    result["loader"] = loader_files(root)
    spec = importlib.util.spec_from_file_location("inkling_config_cpu", root / "models/inkling2/configs.py")
    cfg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cfg
    spec.loader.exec_module(cfg)
    override = function(root / "config/speculative.py", "hf_config_override")
    ergo = Qwen3Config.from_dict(read(DATA / "ergo-dspark.lock.json")["config"])
    result["ergo_architecture"] = override(ergo).architectures[0]
    assert result["ergo_architecture"] == ergo_dspark.configuration()["architecture"]
    quant = function(
        site / "cdna2/quant.py",
        "override_quantization_method",
        TARGETS=plugin.TARGETS,
        METHOD=plugin.METHOD,
    )
    argmax = function(
        site / "cdna2_inkling/ops/dspark.py",
        "dspark_argmax",
        torch=torch,
        add_softcap=cap,
        tensor_model_parallel_all_gather=lambda x: x,
    )
    base = torch.tensor([[1, 2, 1000], [3, 3, 1000]], dtype=torch.bfloat16)
    result["masked_argmax"] = argmax(base, torch.zeros_like(base), 30.0, 2).tolist()
    assert result["masked_argmax"] == [1, 0]
    aux = function(
        root / "v1/worker/gpu/spec_decode/eagle/eagle3_utils.py", "get_eagle3_aux_layers_from_config"
    )
    for name, cls in ((MINI, cfg.Inkling2LoopMMConfig), (dspark.SMALL, cfg.Inkling2MMConfig)):
        target = cls(**models()[name]["config"])
        with patch.dict(sys.modules, {"vllm.models.inkling2.configs": cfg}):
            draft = override(target)
        assert type(draft) is cfg.Inkling2DSparkConfig
        assert quant(None, {}, None, target) == plugin.METHOD and quant(None, {}, None, draft) is None
        c = dspark.profile(name)
        stub = NS(
            draft_model_config=NS(hf_config=draft, dtype=draft.dtype, quantization=None),
            target_model_config=NS(hf_config=target, quantization=plugin.METHOD),
            target_parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
            draft_tensor_parallel_size=1,
            num_speculative_tokens=draft.dspark_block_size,
            method="dspark",
            draft_sample_method="greedy",
            rejection_sample_method="standard",
            enable_adaptive_verification=False,
            prefill_context_kv_only=False,
            kv_cache_dtype="bfloat16",
            quantization=None,
        )
        assert aux(stub) == tuple(c["target_layer_ids"]) and draft.dspark_block_size == 7
        assert draft.architectures == [dspark.ARCH] and not getattr(draft, "quantization_config", None)
        assert draft.dtype == torch.bfloat16 and target.quantization_config["quant_method"] == "modelopt"
        if name == MINI:
            dspark.validate_spec(stub, aux(stub))
            result["loop_markers"] = captures(site, c)
        result["models"][name] = dict(
            capture=aux(stub), tensors=len(dspark.shapes(c)), synthetic=tiny(site, name)
        )
    print(result)
    save(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "site", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(2)
    main(**vars(p.parse_args()))
