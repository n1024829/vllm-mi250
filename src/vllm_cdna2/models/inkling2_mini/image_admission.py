"""Admission for the isolated Mini 256K one-image chat endpoint."""

from starlette.responses import JSONResponse
from vllm.exceptions import VLLMValidationError

from .mini_frames import MODEL
from .mini_long import validate_request_geometry
from .mini_profiles import PROFILES


def _reply_budget(request):
    if request.mm_processor_kwargs or request.media_io_kwargs:
        raise VLLMValidationError("Mini image chat requires the stock image processor")
    if request.truncate_prompt_tokens is not None:
        raise VLLMValidationError("Mini image chat does not allow prompt truncation")
    # Use the same parsed fields as OpenAIServingChat, before get_max_tokens
    # can clip the request to the remaining context.
    limits = [n for n in (request.max_tokens, request.max_completion_tokens) if n is not None]
    if len(limits) != 1 or limits[0] < 1:
        raise VLLMValidationError("Specify exactly one positive reply limit")
    limit = PROFILES["256k-chat"].reply_tokens
    if limits[0] > limit:
        raise VLLMValidationError(f"Mini image chat reply exceeds {limit} tokens")
    if request.n not in (None, 1) or request.use_beam_search:
        raise VLLMValidationError("Mini image chat requires one completion")
    return limits[0]


def _check_prompt(prompt, reply):
    spans = prompt.get("mm_placeholders", {}).get("image", [])
    keys = prompt.get("mm_hashes", {}).get("image", [])
    if len(spans) != 1 or len(keys) != 1 or not keys[0].startswith("content:"):
        raise VLLMValidationError("Mini image chat requires one content-hashed still")
    ids = prompt["prompt_token_ids"]
    span = spans[0]
    # The processor has checked the original dimensions. Charge its actual
    # expanded span. Inkling2 payload text cannot encode a model role token.
    end = span.offset + span.length
    if not (2 <= span.length <= 257 and 0 <= span.offset < end <= len(ids)):
        raise VLLMValidationError("Invalid Mini image span")
    try:
        history = ids.index(MODEL, end)
    except ValueError:
        history = len(ids)
    try:
        validate_request_geometry(
            "256k-chat",
            input_tokens=history,
            suffix_tokens=len(ids) - history,
            reply_tokens=reply,
            role="producer",
        )
    except ValueError as exc:
        raise VLLMValidationError(str(exc)) from exc


def _guard(render):
    async def checked(request, *args, **kwargs):
        reply = _reply_budget(request)
        result = await render(request, *args, **kwargs)
        if isinstance(result, tuple):  # Pass vLLM error responses through unchanged.
            _, inputs = result
            if len(inputs) != 1:
                raise VLLMValidationError("Expected one rendered Mini chat")
            _check_prompt(inputs[0], reply)
        return result

    return checked


class ImageChatAdmission:
    """Bind the check to this app's chat handler, never the global vLLM class."""

    def __init__(self, app):
        self.app = app
        self.handler = None

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST":
            if scope["path"] != "/v1/chat/completions":
                response = JSONResponse({"error": "Only Mini image chat is enabled"}, status_code=400)
                return await response(scope, receive, send)
            # The serving instance exists after startup. Install synchronously
            # before dispatch so concurrent streams share no request state.
            handler = scope["app"].state.openai_serving_chat
            if handler is not self.handler:
                handler.render_chat_request = _guard(handler.render_chat_request)
                self.handler = handler
        await self.app(scope, receive, send)
