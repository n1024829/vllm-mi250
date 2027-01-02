"""Restrict the looped Mini image path before allocating padded patches."""

from io import BytesIO

from PIL import Image
from vllm.exceptions import VLLMValidationError
from vllm.models.inkling2.processing import Inkling2ProcessingInfo
from vllm.multimodal.media import MediaWithBytes
from vllm.multimodal.parse import ImageProcessorItems

MAX_SIDE = 640


def _validate_still(width, height, animated):
    if animated or not (0 < width <= MAX_SIDE and 0 < height <= MAX_SIDE):
        raise VLLMValidationError(
            f"Mini requires a still image up to {MAX_SIDE} by {MAX_SIDE} pixels.",
            parameter="image",
        )


class MiniProcessingInfo(Inkling2ProcessingInfo):
    def get_supported_mm_limits(self):
        # Keep the existing limit for defaults and for other context sizes.
        model = self.ctx.model_config
        mm = model.get_multimodal_config()
        image = mm.limit_per_prompt.get("image")
        if (
            image is not None
            and image.count == 2
            and (image.width, image.height) == (MAX_SIDE, MAX_SIDE)
            and model.max_model_len == 4096
            and not mm.enable_mm_embeds
            and mm.mm_processor_cache_gb == 0
        ):
            return {"image": 2}
        return {"image": 1}

    def parse_mm_data(self, mm_data, *, validate=True):
        items = super().parse_mm_data(mm_data, validate=validate)
        images = items.get("image")
        if validate and isinstance(images, ImageProcessorItems):
            for i, image in enumerate(images.data):
                if image is None:  # Cached item without new pixels.
                    continue
                # The processor uses original bytes. RGB conversion in the media
                # loader can discard animation information from the PIL object.
                if isinstance(image, MediaWithBytes):
                    with Image.open(BytesIO(image.original_bytes)) as encoded:
                        _validate_still(*encoded.size, getattr(encoded, "is_animated", False))
                else:
                    _validate_still(*images.get_image_size(i), getattr(image, "is_animated", False))
        return items
