"""One-row BF16 projection for the narrow TP1 target graph only."""

from vllm_cdna2.models.mistral5_nano import vocab_head

ROWS = 262144
WIDTH = 3072
BLOCK = 128
SLICE = 4096
CACHE = "packed_bf16_weight"


def verify(weight, packed):
    """Bound comparison scratch while checking every source word."""
    import torch

    for start in range(0, ROWS, SLICE):
        left = weight[start : start + SLICE].view(-1, BLOCK, WIDTH)
        right = packed[start // BLOCK : (start + SLICE) // BLOCK].transpose(1, 2)
        if not torch.equal(left.view(torch.int16), right.view(torch.int16)):
            raise RuntimeError("Packed Nano head differs from publisher weights")


class PackedHead:
    def __init__(self, head):
        import torch

        weight = head.weight
        vocab_head._check_weight(weight)
        if weight.shape != (ROWS, WIDTH) or hasattr(head, CACHE) or hasattr(head, vocab_head.CACHE_ATTR):
            raise ValueError("Expected an unprepared Nano vocabulary head")
        free = vocab_head.device_free_bytes(weight)
        if free is not None and free < weight.nbytes + SLICE * WIDTH:
            raise MemoryError("Insufficient space for the packed Nano head and verification")
        packed = weight.detach().view(-1, BLOCK, WIDTH).transpose(1, 2).contiguous()
        if packed.data_ptr() == weight.data_ptr():
            raise RuntimeError("Aliased packed Nano head")
        verify(weight, packed)
        head.register_buffer(CACHE, packed, persistent=False)
        self.source = vocab_head._source(weight, packed, torch)
        self.launches = self.captures = self.fallbacks = 0

    def checked(self, head):
        import torch

        packed = head._buffers.get(CACHE)
        if packed is None or self.source != vocab_head._source(head.weight, packed, torch):
            raise RuntimeError("Stale packed Nano head, restart the worker")
        return packed

    def logits(self, head, hidden):
        import torch

        packed = self.checked(head)
        vocab_head._check_hidden(hidden, head.weight)
        if hidden.shape[0] != 1 or hidden.dtype != torch.bfloat16 or hidden.data_ptr() % 16:
            self.fallbacks += 1
            return vocab_head.logits(hidden, head, vocab_head.OFF)
        from vllm_cdna2.models.mistral5_nano.packed_head_kernel import project

        result = project(hidden, packed)
        self.launches += 1
        self.captures += int(torch.cuda.is_current_stream_capturing())
        return result
