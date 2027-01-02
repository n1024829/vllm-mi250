# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 image preprocessing and placeholder expansion."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from vllm.config.multimodal import MultiModalConfig
from vllm.models.inkling2.processing import (
    IMAGE_MARKER_ID,
    IMAGE_PAD_ID,
    Inkling2DummyInputsBuilder,
    Inkling2ImageProcessor,
    Inkling2MultiModalProcessor,
    Inkling2ProcessingInfo,
)
from vllm.multimodal.media import MediaWithBytes
from vllm.multimodal.processing import (
    InputProcessingContext,
    ProcessorInputs,
    TimingContext,
)


def _raw(pixels) -> torch.Tensor:
    return torch.from_numpy(np.asarray(pixels, dtype=np.float32)).bfloat16()


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def processor() -> Inkling2MultiModalProcessor:
    mm_config = MultiModalConfig()
    model_config = SimpleNamespace(
        model="inkling2",
        multimodal_config=mm_config,
        get_multimodal_config=lambda: mm_config,
    )
    info = Inkling2ProcessingInfo(InputProcessingContext(model_config, None))
    return Inkling2MultiModalProcessor(info, Inkling2DummyInputsBuilder(info))


def test_grid_covers_image_without_extra_column():
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (39, 41, 3), dtype=np.uint8)
    out = Inkling2ImageProcessor().preprocess([Image.fromarray(pixels)])

    assert out["vision_grid_thw"].tolist() == [[1, 1, 2]]
    patches = out["vision_pixels"]
    assert patches.dtype == torch.bfloat16
    assert patches.shape == (2, 40, 40, 3)
    # Row-major cells of raw values; pixels beyond the image are -1.
    assert torch.equal(patches[0, :39], _raw(pixels[:, :40]))
    assert torch.equal(patches[1, :39, :1], _raw(pixels[:, 40:]))
    assert (patches[1, :, 1:] == -1).all()
    assert (patches[:, 39] == -1).all()


def test_transparency_composited_on_checkerboard():
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[0, 0] = (10, 20, 30, 255)
    image = Image.fromarray(rgba, "RGBA")
    expected = np.where((np.arange(16)[None, :] // 8 + np.arange(16)[:, None] // 8) % 2 == 0, 204, 153)
    expected = np.repeat(expected[:, :, None], 3, axis=2)
    expected[0, 0] = (10, 20, 30)

    flattened = MediaWithBytes(image.convert("RGB"), _png(image))
    processor = Inkling2ImageProcessor()
    for image_input in (image, _png(image), flattened):
        patches = processor.preprocess([image_input])["vision_pixels"]
        assert torch.equal(patches[0, :16, :16], _raw(expected))


def test_placeholder_expansion(processor):
    images = [Image.new("RGB", (100, 50)), Image.new("RGBA", (40, 40))]
    prompt = [200000, IMAGE_MARKER_ID, 200010, 200000, IMAGE_MARKER_ID, 200010]
    inputs = ProcessorInputs(prompt=prompt, mm_data_items=processor.info.parse_mm_data({"image": images}))
    out = processor.apply(inputs, TimingContext(enabled=False))

    assert out["prompt_token_ids"] == (
        [200000, IMAGE_MARKER_ID]
        + [IMAGE_PAD_ID] * 6
        + [200010, 200000, IMAGE_MARKER_ID, IMAGE_PAD_ID, 200010]
    )
    ranges = out["mm_placeholders"]["image"]
    assert [(r.offset, r.length) for r in ranges] == [(1, 7), (10, 2)]
    assert [int(r.is_embed.sum()) for r in ranges] == [6, 1]
    data = out["mm_kwargs"].get_data()
    assert data["vision_pixels"].shape == (7, 40, 40, 3)
    assert data["vision_grid_thw"].tolist() == [[1, 2, 3], [1, 1, 1]]


def test_mini_inline_image_limits_and_recovery():
    from vllm.exceptions import VLLMValidationError
    from vllm.multimodal.media.image import ImageMediaIO
    from vllm.v1.engine.input_processor import InputProcessor

    from vllm_cdna2.models.inkling2_mini.processing import MiniProcessingInfo

    config = MultiModalConfig(limit_per_prompt={"image": dict(count=1, width=640, height=640)})
    model = SimpleNamespace(
        model="inkling2",
        multimodal_config=config,
        get_multimodal_config=lambda: config,
        max_model_len=4096,
        runner_type="generate",
    )
    info = MiniProcessingInfo(InputProcessingContext(model, None))
    processor = Inkling2MultiModalProcessor(info, Inkling2DummyInputsBuilder(info))
    loader = ImageMediaIO()
    pixels = np.random.default_rng(447).integers(0, 256, (41, 81, 3), dtype=np.uint8)
    image = loader.load_bytes(_png(Image.fromarray(pixels)))
    with pytest.raises(ValueError, match="Failed to load image"):
        loader.load_bytes(b"corrupt")
    animation = io.BytesIO()
    Image.new("RGB", (8, 8)).save(
        animation, format="GIF", save_all=True, append_images=[Image.new("RGB", (8, 8), "red")]
    )
    for images in (
        [image, image],
        [Image.new("RGB", (641, 1))],
        [Image.new("RGB", (1, 641))],
        [loader.load_bytes(animation.getvalue())],
    ):
        with pytest.raises(VLLMValidationError):
            info.parse_mm_data({"image": images})

    maximum = loader.load_bytes(_png(Image.new("RGB", (640, 640))))
    inputs = ProcessorInputs(prompt=[IMAGE_MARKER_ID], mm_data_items=info.parse_mm_data({"image": [maximum]}))
    out = processor.apply(inputs, TimingContext(enabled=False))
    assert out["prompt_token_ids"] == [IMAGE_MARKER_ID] + [IMAGE_PAD_ID] * 256
    assert out["mm_kwargs"].get_data()["vision_grid_thw"].tolist() == [[1, 16, 16]]
    dummy = processor.get_dummy_inputs(4096, {"image": 1}, config.limit_per_prompt)
    assert dummy.mm_data_items["image"].get_image_size(0) == (640, 640)

    engine = SimpleNamespace(model_config=model, supports_mm_inputs=True, skip_prompt_length_check=False)
    for length in (4097, 4096, 4095):
        prompt = [200000, IMAGE_MARKER_ID] + [42] * (length - 8)
        inputs = ProcessorInputs(prompt=prompt, mm_data_items=info.parse_mm_data({"image": [image]}))
        out = processor.apply(inputs, TimingContext(enabled=False))
        ids = out["prompt_token_ids"]
        assert len(ids) == length
        assert ids == prompt[:2] + [IMAGE_PAD_ID] * 6 + prompt[2:]
        (span,) = out["mm_placeholders"]["image"]
        assert span.offset == 1 and span.is_embed.tolist() == [False] + [True] * 6
        if length >= 4096:
            with pytest.raises(VLLMValidationError):
                InputProcessor._validate_prompt_len(engine, len(ids), "decoder")
        else:
            InputProcessor._validate_prompt_len(engine, len(ids), "decoder")
        padded = torch.full((80, 120, 3), -1, dtype=torch.bfloat16)
        padded[:41, :81] = _raw(pixels)
        expected = torch.stack([padded[y : y + 40, x : x + 40] for y in (0, 40) for x in (0, 40, 80)])
        assert torch.equal(out["mm_kwargs"].get_data()["vision_pixels"], expected)


def _large_image_model(side=2048):
    mm = MultiModalConfig(
        limit_per_prompt={"image": dict(count=1, width=side, height=side)}, mm_processor_cache_gb=0
    )
    return SimpleNamespace(
        model="inkling2",
        multimodal_config=mm,
        get_multimodal_config=lambda: mm,
        max_model_len=16384 if side == 4096 else 4096,
        runner_type="generate",
    )


@pytest.mark.parametrize(
    "width,height",
    [
        (1280, 720),
        (1920, 1080),
        (1080, 1920),
        (1, 2048),
        (2048, 1),
        (2039, 41),
        (2040, 40),
        (2041, 39),
        (2047, 2047),
        (2048, 2048),
        (2560, 1440),
        (3440, 1440),
        (3840, 2160),
        (2160, 3840),
        (4095, 2161),
        (4096, 4096),
    ],
)
def test_large_image_pixels_and_prompt(width, height):
    from vllm_cdna2.models.inkling2_mini.processing import MiniProcessingInfo

    side = 4096 if max(width, height) > 2048 else 2048
    info = MiniProcessingInfo(InputProcessingContext(_large_image_model(side), None))
    processor = Inkling2MultiModalProcessor(info, Inkling2DummyInputsBuilder(info))
    image = Image.new("RGB", (width, height), (12, 34, 56))
    image.putpixel((width - 1, height - 1), (201, 202, 203))
    inputs = ProcessorInputs(
        prompt=[42, IMAGE_MARKER_ID, 43], mm_data_items=info.parse_mm_data({"image": [image]})
    )
    result = processor.apply(inputs, TimingContext(enabled=False))
    rows, cols = (height + 39) // 40, (width + 39) // 40
    positions = rows * cols
    assert result["prompt_token_ids"] == [42, IMAGE_MARKER_ID] + [IMAGE_PAD_ID] * positions + [43]
    data = result["mm_kwargs"].get_data()
    assert data["vision_grid_thw"].tolist() == [[1, rows, cols]]
    patches = data["vision_pixels"]
    assert patches.shape == (positions, 40, 40, 3)
    assert patches.dtype == torch.bfloat16
    assert patches[0, 0, 0].tolist() == [12, 34, 56]
    y, x = (height - 1) % 40, (width - 1) % 40
    assert patches[-1, y, x].tolist() == [201, 202, 203]
    assert (patches[-1, y + 1 :] == -1).all() and (patches[-1, :, x + 1 :] == -1).all()


@pytest.mark.parametrize(
    "side,grid,positions,encoder_rows,extra",
    [(2048, 52, 2704, 10817, 1390), (4096, 103, 10609, 42437, 5773)],
)
def test_large_image_profiling_and_recovery(side, grid, positions, encoder_rows, extra):
    from vllm.exceptions import VLLMValidationError
    from vllm.multimodal.encoder_budget import MultiModalBudget
    from vllm.v1.engine.input_processor import InputProcessor

    from vllm_cdna2.models.inkling2_mini.processing import MiniDummyInputsBuilder, MiniProcessingInfo

    model = _large_image_model(side)
    info = MiniProcessingInfo(InputProcessingContext(model, None))
    processor = Inkling2MultiModalProcessor(info, MiniDummyInputsBuilder(info))
    if side == 4096:
        # Keep the upstream under-profiling failure visible.
        options = model.multimodal_config.limit_per_prompt
        upstream = Inkling2DummyInputsBuilder(info).get_dummy_mm_data(16384, {"image": 1}, options)
        assert upstream["image"][0].size == (2048, 2048)
        for length, count in [(10609, 1), (16384, 2)]:
            with pytest.raises(ValueError, match="one full image"):
                processor.get_dummy_inputs(length, {"image": count}, options)
    for image in (
        Image.new("RGB", (side + 1, 1)),
        Image.new("RGB", (1, side + 1)),
        MediaWithBytes(Image.new("RGB", (8, 8)), _png(Image.new("RGB", (side + 1, 2)))),
    ):
        with pytest.raises(VLLMValidationError):
            info.parse_mm_data({"image": [image]})
    with pytest.raises(VLLMValidationError):
        info.parse_mm_data({"image": [Image.new("RGB", (1, 1))] * 2})
    dummy = processor.get_dummy_inputs(
        model.max_model_len, {"image": 1}, model.multimodal_config.limit_per_prompt
    )
    assert dummy.mm_data_items["image"].get_image_size(0) == (side, side)
    dummy.prompt = [IMAGE_MARKER_ID] + [42] * extra
    out = processor.apply(dummy, TimingContext(enabled=False))
    (span,) = out["mm_placeholders"]["image"]
    assert span.length == positions + 1 and int(span.is_embed.sum()) == positions
    assert 4 * int(span.is_embed.sum()) + 1 == encoder_rows
    sched = SimpleNamespace(
        disable_chunked_mm_input=False,
        enable_chunked_prefill=True,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        max_num_encoder_input_tokens=512,
        encoder_cache_size=None,
    )
    cfg = SimpleNamespace(model_config=model, scheduler_config=sched)
    registry = SimpleNamespace(create_processor=lambda model: processor)
    budget = MultiModalBudget(cfg, registry, enable_cache=False)
    assert budget.mm_max_toks_per_item == {"image": positions}
    assert budget.encoder_compute_budget == budget.encoder_cache_size == positions
    (profile,) = budget.get_dummy_encoder_profile_inputs()
    modality, item = profile
    assert modality == "image"
    assert item["vision_pixels"].data.shape == (positions, 40, 40, 3)
    assert item["vision_grid_thw"].data.flatten().tolist() == [1, grid, grid]
    sched.disable_chunked_mm_input = True
    with pytest.raises(ValueError, match="Chunked MM input disabled"):
        MultiModalBudget(cfg, registry, enable_cache=False)
    engine = SimpleNamespace(model_config=model, supports_mm_inputs=True, skip_prompt_length_check=False)
    assert len(out["prompt_token_ids"]) == model.max_model_len - 1
    with pytest.raises(VLLMValidationError):
        InputProcessor._validate_prompt_len(engine, model.max_model_len, "decoder")
    InputProcessor._validate_prompt_len(engine, len(out["prompt_token_ids"]), "decoder")


@pytest.mark.parametrize("side", [2048, 4096])
def test_large_image_profile_guards(monkeypatch, side):
    from vllm_cdna2.models.inkling2_mini.processing import validate_large_profile

    model = _large_image_model(side)
    sched = SimpleNamespace(
        max_num_seqs=1,
        max_num_batched_tokens=512,
        enable_chunked_prefill=True,
        disable_chunked_mm_input=False,
    )
    cfg = SimpleNamespace(
        model_config=model,
        scheduler_config=sched,
        speculative_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        ),
        compilation_config=SimpleNamespace(cudagraph_mm_encoder=False),
    )
    validate_large_profile(cfg)
    for obj, key, bad in (
        (cfg, "speculative_config", object()),
        (model, "max_model_len", 262928),
        (model.multimodal_config, "mm_processor_cache_gb", 1),
        (model.multimodal_config, "enable_mm_embeds", True),
        (cfg.parallel_config, "tensor_parallel_size", 2),
        (sched, "max_num_seqs", 2),
        (sched, "max_num_batched_tokens", 1024),
        (sched, "disable_chunked_mm_input", True),
        (sched, "enable_chunked_prefill", False),
        (cfg.cache_config, "enable_prefix_caching", True),
        (cfg.compilation_config, "cudagraph_mm_encoder", True),
    ):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match=f"Mini {side}"):
            patch.setattr(obj, key, bad)
            validate_large_profile(cfg)


def test_native_image_query_blocks_preserve_full_attention():
    from tests.helpers.mini_image_reference import dense_attention

    # A non-divisible tail and a distinctive final value catch causal or key tiling.
    generator = torch.Generator().manual_seed(462)
    q, k, v = torch.randn(3, 2, 37, 64, generator=generator).bfloat16().float()
    v[:, -1] = 128
    expected = (((q @ k.transpose(1, 2)) / 8).softmax(-1) @ v).bfloat16()
    assert torch.equal(dense_attention(q, k, v, 8), expected)
