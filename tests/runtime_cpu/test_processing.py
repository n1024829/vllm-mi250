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


def test_mini_two_stills_in_prompt_order():
    from vllm.exceptions import VLLMValidationError
    from vllm.v1.engine.input_processor import InputProcessor

    from vllm_cdna2.models.inkling2_mini.processing import MiniProcessingInfo

    def make_info(limit, length=4096, cache=0):
        config = MultiModalConfig(limit_per_prompt={"image": limit}, mm_processor_cache_gb=cache)
        model = SimpleNamespace(
            model="inkling2",
            multimodal_config=config,
            get_multimodal_config=lambda: config,
            max_model_len=length,
            runner_type="generate",
        )
        return MiniProcessingInfo(InputProcessingContext(model, None))

    limit = dict(count=2, width=640, height=640)
    for other in (make_info(2), make_info(limit, length=262928), make_info(limit, cache=1)):
        assert other.get_supported_mm_limits() == {"image": 1}
    info = make_info(limit)
    assert info.get_supported_mm_limits() == {"image": 2}
    processor = Inkling2MultiModalProcessor(info, Inkling2DummyInputsBuilder(info))
    model = info.ctx.model_config
    dummy = processor.get_dummy_inputs(4096, {"image": 2}, model.multimodal_config.limit_per_prompt)
    assert [dummy.mm_data_items["image"].get_image_size(i) for i in range(2)] == [(640, 640)] * 2
    engine = SimpleNamespace(model_config=model, supports_mm_inputs=True, skip_prompt_length_check=False)
    wide = Image.new("RGB", (81, 41), "red")
    tall = Image.new("RGB", (39, 121), "blue")
    maximum = Image.new("RGB", (640, 640), "green")
    for images in ([wide, tall, wide], [tall, Image.new("RGB", (641, 1))]):
        with pytest.raises(VLLMValidationError):
            info.parse_mm_data({"image": images})

    prompt = [200000, IMAGE_MARKER_ID, 200004, 42, IMAGE_MARKER_ID, 200010]
    for pair in ([wide, tall], [tall, wide], [wide, wide], [maximum, maximum]):
        separate = [Inkling2ImageProcessor().preprocess([image]) for image in pair]
        a, b = [len(item["vision_pixels"]) for item in separate]
        inputs = ProcessorInputs(prompt=prompt.copy(), mm_data_items=info.parse_mm_data({"image": pair}))
        out = processor.apply(inputs, TimingContext(enabled=False))
        assert out["prompt_token_ids"] == (
            prompt[:2] + [IMAGE_PAD_ID] * a + prompt[2:5] + [IMAGE_PAD_ID] * b + prompt[5:]
        )
        first, second = out["mm_placeholders"]["image"]
        assert (first.offset, second.offset) == (1, 4 + a)
        for span, size in ((first, a), (second, b)):
            assert span.is_embed.tolist() == [False] + [True] * size
        data = out["mm_kwargs"].get_data()
        for key in ("vision_pixels", "vision_grid_thw"):
            assert torch.equal(data[key], torch.cat([item[key] for item in separate]))

    assert (a, b) == (256, 256)
    for length in (4096, 4095):
        tokens = prompt + [42] * (length - len(prompt) - 512)
        inputs = ProcessorInputs(
            prompt=tokens, mm_data_items=info.parse_mm_data({"image": [maximum, maximum]})
        )
        ids = processor.apply(inputs, TimingContext(enabled=False))["prompt_token_ids"]
        assert len(ids) == length
        if length == 4096:
            with pytest.raises(VLLMValidationError):
                InputProcessor._validate_prompt_len(engine, len(ids), "decoder")
        else:
            InputProcessor._validate_prompt_len(engine, len(ids), "decoder")
