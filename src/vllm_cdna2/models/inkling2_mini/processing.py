"""Restrict the looped Mini image path before allocating padded patches."""

from io import BytesIO

from PIL import Image
from vllm.exceptions import VLLMValidationError
from vllm.models.inkling2.processing import Inkling2DummyInputsBuilder, Inkling2ProcessingInfo
from vllm.multimodal.media import MediaWithBytes
from vllm.multimodal.parse import ImageProcessorItems

MAX_SIDE = 640
LARGE_SIDE = 2048
IMAGE_CONTEXTS = {LARGE_SIDE: 4096, 4096: 16384}


def image_side(model):
    """Only the explicit square profiling budget raises the per-axis limit."""
    mm = model.multimodal_config
    image = mm.limit_per_prompt.get("image") if mm is not None else None
    if image is None or image.width not in IMAGE_CONTEXTS or image.height != image.width:
        return MAX_SIDE
    context = IMAGE_CONTEXTS[image.width]
    if (
        image.count != 1
        or model.max_model_len != context
        or mm.enable_mm_embeds
        or mm.mm_processor_cache_gb != 0
    ):
        raise ValueError(f"Mini {image.width} requires one uncached pixel input at {context} tokens")
    return image.width


def validate_large_profile(config):
    side = image_side(config.model_config)
    if side not in IMAGE_CONTEXTS:
        return
    sched = config.scheduler_config
    parallel = config.parallel_config
    if (
        config.speculative_config is not None
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or sched.max_num_seqs != 1
        or sched.max_num_batched_tokens != 512
        or not sched.enable_chunked_prefill
        or sched.disable_chunked_mm_input
        or config.cache_config.enable_prefix_caching
        or config.compilation_config.cudagraph_mm_encoder
    ):
        raise ValueError(f"Mini {side} requires a single TP1 target slot with chunked input and eager vision")


def _validate_still(side, width, height, animated):
    if animated or not (0 < width <= side and 0 < height <= side):
        raise VLLMValidationError(
            f"Mini requires a still image up to {side} by {side} pixels.",
            parameter="image",
        )


class MiniDummyInputsBuilder(Inkling2DummyInputsBuilder):
    """The pinned builder silently caps the requested warm-up at 2048."""

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        side = image_side(self.info.ctx.model_config)
        count = mm_counts.get("image", 0)
        if side != 4096 or count == 0:
            return super().get_dummy_mm_data(seq_len, mm_counts, mm_options)
        if count != 1 or seq_len < ((side + 39) // 40) ** 2 + 1:
            raise ValueError("Mini 4096 profiling requires room for one full image and marker")
        return {"image": self._get_dummy_images(width=side, height=side, num_images=1)}


class MiniProcessingInfo(Inkling2ProcessingInfo):
    def get_supported_mm_limits(self):
        return {"image": 1}

    def parse_mm_data(self, mm_data, *, validate=True):
        items = super().parse_mm_data(mm_data, validate=validate)
        images = items.get("image")
        if validate and isinstance(images, ImageProcessorItems):
            side = image_side(self.ctx.model_config)
            for i, image in enumerate(images.data):
                if image is None:  # Cached item without new pixels.
                    continue
                # The processor uses original bytes. RGB conversion in the media
                # loader can discard animation information from the PIL object.
                if isinstance(image, MediaWithBytes):
                    with Image.open(BytesIO(image.original_bytes)) as encoded:
                        _validate_still(side, *encoded.size, getattr(encoded, "is_animated", False))
                else:
                    _validate_still(side, *images.get_image_size(i), getattr(image, "is_animated", False))
        return items
