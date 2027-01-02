"""Probe the pinned renderer, Mini processor and scheduler without a GPU."""

import io
from types import SimpleNamespace as NS

import pytest
import torch
from PIL import Image
from vllm.config.multimodal import MultiModalConfig
from vllm.models.inkling2.processing import (
    IMAGE_MARKER_ID,
    Inkling2DummyInputsBuilder,
    Inkling2MultiModalProcessor,
)
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.media.image import ImageMediaIO
from vllm.multimodal.processing import InputProcessingContext, ProcessorInputs, TimingContext
from vllm.renderers.base import BaseRenderer
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

from vllm_cdna2.models.inkling2_mini.processing import MiniProcessingInfo


class Session:
    _validate_mm_uuids = BaseRenderer._validate_mm_uuids

    def __init__(self, *, processor_gb=0.0625, prefix=False, model="mini"):
        mm = MultiModalConfig(
            limit_per_prompt={"image": dict(count=1, width=640, height=640)},
            mm_processor_cache_gb=processor_gb,
        )
        self.model_config = NS(model=model, multimodal_config=mm, get_multimodal_config=lambda: mm)
        self.config = NS(cache_config=NS(enable_prefix_caching=prefix))
        info = MiniProcessingInfo(InputProcessingContext(self.model_config, None))
        self.processor = Inkling2MultiModalProcessor(info, Inkling2DummyInputsBuilder(info))
        self.cache = MultiModalProcessorOnlyCache(self.model_config) if processor_gb else None
        self.count = 0

    def render(self, image, question=42, uuid=None):
        data = io.BytesIO()
        image.save(data, format="PNG")
        mm = {"image": [ImageMediaIO().load_bytes(data.getvalue())]}
        items = self.processor.info.parse_mm_data(mm)
        self.count += 1
        uuids = BaseRenderer._process_mm_uuids(
            self, mm, items, {"image": [uuid]}, f"renderer0-mm-{self.count}"
        )
        inputs = ProcessorInputs([IMAGE_MARKER_ID, question], items, uuids, cache=self.cache)
        out = self.processor.apply(inputs, TimingContext(enabled=False))
        (key,) = out["mm_hashes"]["image"]
        assert out["prompt_token_ids"][-1] == question
        return key, out["mm_kwargs"].get_data()["vision_pixels"]


def request(owner, key, rows=96):
    return NS(request_id=owner, mm_features=[NS(identifier=key)], get_num_encoder_embeds=lambda _: rows)


@pytest.mark.parametrize("gb,prefix,reuses", [(0, False, False), (0.0625, False, True), (0, True, True)])
def test_different_questions_same_pixels(gb, prefix, reuses):
    session = Session(processor_gb=gb, prefix=prefix)
    manager = EncoderCacheManager(512)
    image = Image.new("RGB", (480, 320), "red")
    key, pixels = session.render(image)
    if session.cache is not None:
        assert session.cache.is_cached([key]) == [True]
    first = request("first", key)
    assert not manager.check_and_update_cache(first, 0)
    assert manager.can_allocate(first, 0, 512, 0)
    manager.allocate(first, 0)
    manager.free(first)
    other, repeat = session.render(image, 43)
    assert (key == other) is reuses
    assert torch.equal(pixels, repeat)
    if session.cache is not None:
        assert session.cache.make_stats().hits == 1
        session.cache.clear_cache()
        assert session.cache.is_cached([key]) == [False]
    second = request("second", other)
    assert manager.check_and_update_cache(second, 0) is reuses
    assert not EncoderCacheManager(512).check_and_update_cache(second, 0)
    manager.free(second)
    manager.reset()
    assert not manager.check_and_update_cache(second, 0)


def test_content_crop_and_model_scope():
    session = Session()
    image = Image.new("RGB", (480, 320), "red")
    red, pixels = session.render(image)
    image.putpixel((1, 1), (0, 0, 255))
    changed, other = session.render(image)
    crop, _ = session.render(image.crop((0, 0, 479, 320)))
    model, _ = Session(model="another-checkpoint").render(image)
    assert len({red, changed, crop, model}) == 4
    assert not torch.equal(pixels, other)
    # A new worker must start cold even when its content keys agree.
    assert Session().render(image)[0] == changed


def test_processor_settings_and_layout_are_key_inputs():
    session = Session()
    keys = set()
    for size in [(480, 320), (320, 480)]:
        image = Image.new("RGB", size, "red")
        items = session.processor.info.parse_mm_data({"image": [image]})
        for options in ({}, {"do_resize": False}):
            inputs = ProcessorInputs([IMAGE_MARKER_ID], items, hf_processor_mm_kwargs=options)
            (key,) = inputs.get_mm_hashes("mini", "blake3")["image"]
            keys.add(key)
    assert len(keys) == 4


def test_explicit_uuids_are_not_a_pixel_identity_check():
    session = Session(processor_gb=0)
    red, a = session.render(Image.new("RGB", (40, 40), "red"), uuid="same")
    blue, b = session.render(Image.new("RGB", (40, 40), "blue"), uuid="same")
    assert red == blue and not torch.equal(a, b)


def test_reference_lifetime_cancel_pressure_and_eviction():
    manager = EncoderCacheManager(512)
    first, shared = request("first", "red", 256), request("shared", "red", 256)
    second, third = request("second", "blue", 256), request("third", "green", 256)
    manager.allocate(first, 0)
    assert manager.check_and_update_cache(shared, 0)
    manager.free(first)
    manager.allocate(second, 0)
    assert not manager.can_allocate(third, 0, 512, 0)
    manager.free(second)
    assert manager.can_allocate(third, 0, 512, 0)
    manager.allocate(third, 0)
    assert manager.get_freed_mm_hashes() == ["blue"]
    assert not manager.check_and_update_cache(second, 0)
    assert manager.get_cached_input_ids(shared) == {0}
    manager.free(shared)
    manager.free(third)
    assert manager.num_freeable_slots == 512 and manager.num_free_slots == 0
    assert manager.can_allocate(second, 0, 512, 0)
    manager.allocate(second, 0)
    assert manager.get_freed_mm_hashes() == ["red"]
    manager.free(second)
    manager.reset()
    assert manager.num_free_slots == 512 and not manager.cached
