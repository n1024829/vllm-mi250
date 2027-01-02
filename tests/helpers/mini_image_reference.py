"""One MI210, Mini target only. Compare the locked visual tower to eager PyTorch."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors import safe_open


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare(stage, actual, reference, limit):
    check(actual.shape == reference.shape and actual.dtype == reference.dtype, stage)
    delta = (actual.float() - reference.float()).flatten(1)
    scale = reference.float().flatten(1).norm(dim=1).clamp_min(1e-8)
    relative = (delta.norm(dim=1) / scale).max().item()
    peak = delta.abs().max().item()
    print(json.dumps(dict(stage=stage, max_abs=peak, worst_row_relative_l2=relative), allow_nan=False))
    check(relative <= limit and (limit or peak == 0), f"{stage} exceeds {limit}")


def native_patches(rgb):
    h, w, _ = rgb.shape
    padded = F.pad(rgb.float(), (0, 0, 0, -w % 40, 0, -h % 40), value=-1)
    mean = padded.new_tensor([0.48145466, 0.4578275, 0.40821073])
    processor_std = padded.new_tensor([0.26862954, 0.2613026, 0.2757771])
    std = padded.new_tensor([0.26862954, 0.26130258, 0.27577711])
    clip = ((padded / 255 - mean) / processor_std).bfloat16()
    pixels = (2 * (clip.float() * std + mean) - 1).bfloat16()
    rows, cols = (size // 20 for size in padded.shape[:2])
    return pixels.view(rows, 20, cols, 20, 3).transpose(1, 2).reshape(rows * cols, -1), rows, cols


def dense_attention(q, k, v, query_rows):
    """Bound score storage by splitting queries only. Every row still sees every key."""
    keys = k.transpose(1, 2)
    return torch.cat(
        [(((block @ keys) / 8).softmax(-1) @ v).bfloat16() for block in q.split(query_rows, dim=1)], dim=1
    )


def reference(weights, patches, rows, cols, *, query_rows=None):
    """Use separate Q/K/V tensors, dense non-causal attention and explicit 2D coordinates."""

    def linear(x, key):
        return F.linear(x, weights[key + ".weight"], weights.get(key + ".bias"))

    def norm(x, key):
        return F.layer_norm(x, (1024,), weights[key + ".weight"], weights[key + ".bias"], 1e-5)

    prefix = "backbone.embeddings."
    grid = weights[prefix + "position_embedding"].view(32, 32, -1)
    pos = F.interpolate(
        grid.permute(2, 0, 1)[None].float(), (rows, cols), mode="bilinear", align_corners=False
    )
    hidden = linear(patches, prefix + "patch_embedding") + pos[0].flatten(1).T.bfloat16()
    cls = weights[prefix + "class_embedding"] + weights[prefix + "cls_position_embedding"]
    hidden = norm(torch.cat((cls.reshape(1, -1), hidden)), "backbone.ln_pre")
    xy = [[0, 0]] + [[x + 1, y + 1] for y in range(rows) for x in range(cols)]
    freq = torch.tensor([10000 ** (-i / 64) for i in range(0, 64, 4)], device=hidden.device)
    angle = (torch.tensor(xy, device=hidden.device)[:, :, None] * freq).reshape(-1, 1, 32)
    rotation = torch.polar(torch.ones_like(angle), angle)

    def rotate(x):
        pairs = torch.view_as_complex(x.float().reshape(-1, 16, 32, 2))
        return torch.view_as_real(pairs * rotation).flatten(-2).bfloat16()

    for layer in range(23):
        key = f"backbone.layers.{layer}."
        x = norm(hidden, key + "ln_1")
        q, k, v = [linear(x, key + f"self_attn.{name}_proj").view(-1, 16, 64) for name in "qkv"]
        q, k = (rotate(t).transpose(0, 1).float() for t in (q, k))
        attn = dense_attention(q, k, v.transpose(0, 1).float(), query_rows or q.shape[1])
        update = linear(attn.transpose(0, 1).reshape(-1, 1024), key + "self_attn.out_proj")
        hidden = hidden + update * weights[key + "ls_1.gamma"]
        x = norm(hidden, key + "ln_2")
        update = linear(F.gelu(linear(x, key + "mlp.c_fc")), key + "mlp.c_proj")
        hidden = hidden + update * weights[key + "ls_2.gamma"]
    pooled = hidden[1:].reshape(rows // 2, 2, cols // 2, 2, 1024).transpose(1, 2).reshape(-1, 4096)
    return pooled, linear(F.gelu(linear(pooled, "proj_in")), "proj_out")


def check_weights(encoder, weights):
    params = dict(encoder.named_parameters())
    check(len(weights) == 422 and encoder.load_weights(weights.items()) == params.keys(), "visual coverage")
    for name, value in weights.items():
        for index, letter in enumerate("qkv"):
            shard = f".self_attn.{letter}_proj."
            if shard in name:
                actual = params[name.replace(shard, ".self_attn.qkv_proj.")].chunk(3)[index]
                break
        else:
            actual = params[name]
        check(actual.dtype == value.dtype == torch.bfloat16 and torch.equal(actual, value), name)
    print("Verified 422 BF16 visual tensors including separate Q/K/V slices")


def check_merge(actual, projected, table, scale, eps):
    """Isolate the production merge with fixed normalized checkpoint text rows."""
    from vllm.models.inkling2.processing import IMAGE_MARKER_ID, IMAGE_PAD_ID

    from vllm_cdna2.models.inkling2_mini.mini import Inkling2LoopForConditionalGeneration

    ids = torch.tensor([200000, IMAGE_MARKER_ID, *([IMAGE_PAD_ID] * len(actual)), 200010], device="cuda")
    mask = ids == IMAGE_PAD_ID
    text = F.rms_norm(table[ids].float(), (2304,), scale.float(), eps).bfloat16()
    decoder = SimpleNamespace(embed_input_ids=lambda _: text.clone())
    merged = Inkling2LoopForConditionalGeneration.embed_input_ids(
        SimpleNamespace(model=decoder), ids, (actual,), is_multimodal=mask
    )
    check(torch.equal(merged[~mask], text[~mask]), "overwritten text or image marker")
    check(torch.equal(merged[mask], actual), "misplaced visual embedding")
    compare("merged decoder input", merged, torch.cat([text[:2], projected, text[-1:]]), 0.05)


@torch.inference_mode()
def run(root, *, large=False, native=False):
    from PIL import Image
    from vllm.models.inkling2.processing import Inkling2ImageProcessor

    from scripts.mini_reader_device import identity
    from vllm_cdna2.catalog import MINI, checkpoint_check, models
    from vllm_cdna2.models.inkling2.backend import vision

    identity()
    check(not checkpoint_check(root, hash_weights=True), "Mini snapshot mismatch")
    config = models()[MINI]["config"]["vision_config"]
    encoder = vision.Inkling2VisionEncoder(config, 2304).eval().cuda()
    with safe_open(root / "model-00001-of-00001.safetensors", framework="pt", device="cpu") as source:
        table = source.get_tensor("model.llm.embed.weight").cuda()
        scale = source.get_tensor("model.llm.embed_norm.weight").cuda()
        weights = {
            k.removeprefix("model.visual."): source.get_tensor(k).cuda()
            for k in source.keys()
            if k.startswith("model.visual.")
        }
    check_weights(encoder, weights)
    flash = vision.flash_attn_varlen_func
    print("Testing", flash.__module__, flash.__name__)
    generator = torch.Generator().manual_seed(447)
    fixtures = [(41, 81), (640, 640)]
    if large:
        fixtures.extend([(720, 1280), (1080, 1920), (1921, 1081), (2048, 2048)])
    if native:
        fixtures.extend([(1440, 2560), (1440, 3440), (2160, 3840), (3840, 2160), (2161, 4095), (4096, 4096)])
    for h, w in fixtures:
        rgb = torch.randint(256, (h, w, 3), dtype=torch.uint8, generator=generator)
        data = Inkling2ImageProcessor().preprocess([Image.fromarray(rgb.numpy())])
        pixels = data["vision_pixels"].cuda()
        grid = data["vision_grid_thw"]
        patches, rows, cols = native_patches(rgb.cuda())
        check(grid.tolist() == [[1, rows // 2, cols // 2]], "patch grid")
        seen = {}

        def capture(name):
            def pre_hook(module, args):
                seen[name] = args[0].clone()

            return pre_hook

        first = encoder.backbone.embeddings.patch_embedding.register_forward_pre_hook(capture("patches"))
        last = encoder.proj_in.register_forward_pre_hook(capture("pooled"))
        with patch.object(vision, "flash_attn_varlen_func", wraps=flash) as calls:
            actual = encoder(pixels, grid)
            torch.cuda.synchronize()
            check(
                calls.call_count == 23 and all(c.kwargs["causal"] is False for c in calls.call_args_list),
                "expected 23 non-causal attention calls",
            )
        first.remove()
        last.remove()
        print("Fixture", h, w, "visual tokens", len(actual))
        compare("native patches", seen["patches"], patches, 0)
        pooled, projected = reference(weights, patches, rows, cols, query_rows=512 if native else None)
        compare("encoder", seen["pooled"], pooled, 0.05)
        compare("projection", actual, projected, 0.05)
        check_merge(actual, projected, table, scale, models()[MINI]["config"]["text_config"]["rms_norm_eps"])
    print("Vision gate passed, peak allocated bytes", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true", help="Include the opt-in 2048-pixel profile")
    parser.add_argument(
        "--native", action="store_true", help="Check native inputs up to 4096 with bounded query blocks"
    )
    args = parser.parse_args()
    run(Path("/model"), large=args.large, native=args.native)
