import asyncio
import time

import pytest

from server.batcher import Batcher


class RecordingModel:
    """Echo model that records the size of every batch it sees and can sleep."""

    def __init__(self, delay_s: float = 0.0):
        self.delay_s = delay_s
        self.calls: list[int] = []

    def predict(self, items):
        self.calls.append(len(items))
        time.sleep(self.delay_s)
        return [f"out:{x}" for x in items]


async def _with_batcher(model, max_batch_size, max_wait_ms, fn):
    b = Batcher(model.predict, max_batch_size, max_wait_ms)
    b.start()
    try:
        return await fn(b)
    finally:
        await b.stop()


async def test_results_routed_to_right_caller():
    model = RecordingModel(delay_s=0.01)

    async def go(b):
        # Submit in a shuffled-ish order with jitter so batches mix callers.
        async def call(i):
            await asyncio.sleep((i % 5) / 1000)
            return i, await b.submit(i)
        return await asyncio.gather(*(call(i) for i in range(200)))

    results = await _with_batcher(model, 16, 5, go)
    for i, out in results:
        assert out == f"out:{i}"
    assert sum(model.calls) == 200
    assert max(model.calls) > 1  # batching actually happened


async def test_batch_size_never_exceeds_cap():
    model = RecordingModel(delay_s=0.02)

    async def go(b):
        return await asyncio.gather(*(b.submit(i) for i in range(100)))

    await _with_batcher(model, 8, 50, go)
    assert max(model.calls) <= 8
    assert sum(model.calls) == 100
    # 100 requests arriving at once with cap 8 -> mostly full batches.
    assert model.calls.count(8) >= 12


async def test_full_batch_flushes_without_waiting():
    model = RecordingModel()

    async def go(b):
        start = time.perf_counter()
        await asyncio.gather(*(b.submit(i) for i in range(4)))
        return time.perf_counter() - start

    elapsed = await _with_batcher(model, 4, 1000, go)  # 1 s timeout should never be hit
    assert elapsed < 0.5
    assert model.calls == [4]


async def test_lone_request_flushes_after_max_wait():
    model = RecordingModel()

    async def go(b):
        start = time.perf_counter()
        out = await b.submit("x")
        return out, time.perf_counter() - start

    out, elapsed = await _with_batcher(model, 32, 50, go)
    assert out == "out:x"
    assert model.calls == [1]
    assert 0.045 <= elapsed < 0.3  # waited ~50 ms for company that never came


async def test_model_error_reaches_every_caller_and_batcher_survives():
    class Flaky:
        def __init__(self):
            self.n = 0

        def predict(self, items):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("boom")
            return items

    model = Flaky()

    async def go(b):
        first = await asyncio.gather(*(b.submit(i) for i in range(3)), return_exceptions=True)
        second = await b.submit("ok")
        return first, second

    first, second = await _with_batcher(model, 8, 5, go)
    assert all(isinstance(r, RuntimeError) for r in first)
    assert second == "ok"


async def test_batch_size_stats():
    model = RecordingModel()

    async def go(b):
        await asyncio.gather(*(b.submit(i) for i in range(10)))
        return b.batch_sizes

    sizes = await _with_batcher(model, 4, 20, go)
    assert sum(size * n for size, n in sizes.items()) == 10
    assert max(sizes) <= 4
