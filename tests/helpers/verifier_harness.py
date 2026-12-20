from contextlib import contextmanager
from types import SimpleNamespace as NS


class Graph:
    active = None

    def __init__(self):
        self.operations = []

    @classmethod
    def submit(cls, operation):
        if cls.active is not None:
            cls.active.operations.append(operation)
        else:
            operation()

    def replay(self):
        assert self.operations
        for op in self.operations:
            op()


@contextmanager
def capture(graph):
    assert Graph.active is None
    Graph.active = graph
    try:
        yield
    finally:
        Graph.active = None


class Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            Graph.submit(lambda: self.fn(grid, *args, **kwargs))

        return launch


def host(fn):
    def invoke(*args, device, **kwargs):
        assert device == "cuda"
        return fn(*args, device="cpu", **kwargs)

    return invoke


def fake_event(**kwargs):
    return NS(record=lambda: None, synchronize=lambda: None, elapsed_time=lambda end: 1.0)


def cdiv(n, d):
    return (n + d - 1) // d


def dense(grid, x, w, out, t, n, k, bm, bn, split, **opts):
    assert grid == (cdiv(n, bn), 1, cdiv(k, 1024) if split else 1)
    assert x.shape == (t, k) and w.shape == (n, k)
    assert out.shape == ((cdiv(k, 1024), t, n) if split else (t, n))
    out.copy_(x[..., :1])


def add(grid, partial, y, mn, groups, block):
    assert grid == (cdiv(mn, block),) and y.numel() == mn and partial.numel() == groups * mn
    y.copy_(partial[0])


def grouped(grid, x, w, out, t, n, k, bm, bn, bk, **opts):
    assert grid == (len(x), 1, cdiv(n, bn)) and x.shape == (len(x), t, k)
    assert out.shape == (len(x), t, n) and w.shape == (len(x), n, k)
    out.copy_(x[..., :1])
