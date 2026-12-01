"""FastAPI server. MODE=baseline runs each request alone; MODE=batching uses the Batcher.

Run:  MODE=batching uvicorn server.app:app --port 8000
"""
import asyncio
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from server import config
from server.batcher import Batcher
from server.model import load_model

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model(config.MODEL)
    # Baseline: one model call at a time. A single CPU model cannot truly run N copies
    # in parallel, and the mock's time.sleep would otherwise let N threads "compute"
    # at once and flatter the baseline. The batcher is sequential by design (one batch at a time).
    state["lock"] = asyncio.Lock()
    state["baseline_sizes"] = Counter()
    if config.MODE == "batching":
        state["batcher"] = Batcher(state["model"].predict, config.MAX_BATCH_SIZE, config.MAX_WAIT_MS)
        state["batcher"].start()
    yield
    if "batcher" in state:
        await state["batcher"].stop()


app = FastAPI(lifespan=lifespan)


class PredictRequest(BaseModel):
    text: str


@app.post("/predict")
async def predict(req: PredictRequest):
    if config.MODE == "batching":
        result = await state["batcher"].submit(req.text)
    else:
        async with state["lock"]:
            result = (await asyncio.to_thread(state["model"].predict, [req.text]))[0]
            state["baseline_sizes"][1] += 1
    return {"result": result}


@app.get("/health")
async def health():
    return {"status": "ok", "mode": config.MODE, "model": config.MODEL}


def _sizes() -> Counter:
    return state["batcher"].batch_sizes if "batcher" in state else state["baseline_sizes"]


@app.get("/stats")
async def stats():
    """Batch size histogram since the last reset: {batch_size: number_of_batches}."""
    return {"batch_sizes": dict(sorted(_sizes().items()))}


@app.post("/stats/reset")
async def reset_stats():
    _sizes().clear()
    return {"ok": True}
