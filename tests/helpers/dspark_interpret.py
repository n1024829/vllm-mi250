

class Buffer:
    """Triton 3.9 interpreter storage protocol over contiguous CPU memory."""

    def __init__(self, a):
        assert a.flags.c_contiguous
        self.a = a
        self.dtype = a.dtype.name

    def data_ptr(self):
        return self.a.ctypes.data

    def cpu(self):
        return self

    def untyped_storage(self):
        return self

    def storage_offset(self):
        return 0

    def size(self):
        return self.a.shape

    def stride(self):
        return (1,)

    def new_empty(self, n, device):
        assert device == "cpu"
        return self

    def set_(self, storage, *args):
        assert storage.data_ptr() == self.data_ptr()

    def copy_(self, other):
        assert other.data_ptr() == self.data_ptr()
