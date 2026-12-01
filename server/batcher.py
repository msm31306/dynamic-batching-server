"""Dynamic batcher.

Callers call `await batcher.submit(x)`. Each call puts (x, future) on a queue and
waits on its future. One background task pulls requests off the queue, groups them
into a batch, runs the model once on the whole batch, and puts each output into
the matching caller's future.

A batch is flushed when it holds max_batch_size requests, or max_wait_ms after
the batcher picked up its first request, whichever comes first.

Why the timer starts at pickup and not at arrival: while one batch runs on the model,
new requests pile up in the queue. If the timer started at arrival, those requests
would already be "expired" at pickup and get flushed immediately, often as a tiny batch
of 1 that then blocks the model while everyone else waits. We measured exactly that:
at 32 clients, batches alternated between sizes 31 and 1. Starting the timer at pickup
fixes it. MAX_WAIT_MS then means: the most extra delay batching adds on top of waiting
for the model to be free.
"""
import asyncio
import time
from collections import Counter
from typing import Any, Callable


class Batcher:
    def __init__(self, predict_fn: Callable[[list], list], max_batch_size: int = 32, max_wait_ms: float = 10):
        self.predict_fn = predict_fn
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_ms / 1000
        self.queue: asyncio.Queue = asyncio.Queue()
        self.batch_sizes: Counter = Counter()  # batch size -> how many batches had that size
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def submit(self, item: Any) -> Any:
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((item, future))
        return await future

    async def _run(self) -> None:
        while True:
            batch = await self._collect_batch()
            await self._run_batch(batch)

    async def _collect_batch(self) -> list:
        # Block until at least one request exists.
        batch = [await self.queue.get()]
        deadline = time.monotonic() + self.max_wait_s

        while len(batch) < self.max_batch_size:
            # Take anything already waiting, without sleeping.
            if not self.queue.empty():
                batch.append(self.queue.get_nowait())
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                async with asyncio.timeout(remaining):
                    batch.append(await self.queue.get())
            except TimeoutError:
                break
        return batch

    async def _run_batch(self, batch: list) -> None:
        inputs = [item for item, _ in batch]
        self.batch_sizes[len(batch)] += 1
        try:
            # Run the blocking model in a thread so the event loop keeps accepting requests.
            outputs = await asyncio.to_thread(self.predict_fn, inputs)
            if len(outputs) != len(inputs):
                raise RuntimeError(f"model returned {len(outputs)} outputs for {len(inputs)} inputs")
        except Exception as exc:
            # One failure fails the whole batch; every caller sees the error.
            for _, future in batch:
                if not future.done():
                    future.set_exception(exc)
            return
        # zip keeps order, so output i goes to the caller who sent input i.
        for (_, future), output in zip(batch, outputs):
            if not future.done():  # caller may have disconnected / been cancelled
                future.set_result(output)
