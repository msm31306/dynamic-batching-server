# Dynamic Batching Inference Server

**Dynamic batching increased DistilBERT CPU throughput 3.9x (48.6 to 187.6 req/s) at 32 concurrent clients, and cut p95 latency from 699 ms to 211 ms. The cost: +12 ms p95 when there is only 1 client.**

Measured on a 4-vCPU Intel Xeon 2.1 GHz cloud VM, load generator on the same machine, 10 s per load level after a 1 s warm-up, `MAX_BATCH_SIZE=32`, `MAX_WAIT_MS=10`.

![Throughput, DistilBERT](bench/results/distilbert_throughput.png)
![p95 latency, DistilBERT](bench/results/distilbert_p95.png)

## What it is

A FastAPI server that groups concurrent requests into one model call. Each request is put on an `asyncio.Queue` together with an `asyncio.Future`. A single background task takes requests off the queue until it has `MAX_BATCH_SIZE` of them or `MAX_WAIT_MS` has passed, runs the model once on the whole batch (in a thread via `asyncio.to_thread` so the event loop keeps accepting requests), and resolves each caller's future with its own output.

An async load tester (asyncio + httpx) runs the same workload against a no-batching baseline and reports throughput, p50/p95/p99 latency and the batch size distribution.

New to the idea? Read [docs/EXPLAINED.md](docs/EXPLAINED.md) (plain-language explanation plus interview questions).

## Results

### DistilBERT sentiment classifier on CPU

`distilbert/distilbert-base-uncased-finetuned-sst-2-english`, PyTorch, 4 threads. One forward pass costs about 12 ms for 1 text and 109 ms for 32 texts, so per-item cost drops from ~12 ms to ~3.4 ms when batched.

| Clients | Baseline req/s | Batching req/s | Speedup | Baseline p95 (ms) | Batching p95 (ms) | Mean batch |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44.8 | 34.3 | 0.8x | 29 | 41 | 1.0 |
| 2 | 50.2 | 54.1 | 1.1x | 50 | 51 | 2.0 |
| 4 | 44.2 | 93.6 | 2.1x | 115 | 54 | 4.0 |
| 8 | 41.4 | 146.0 | 3.5x | 250 | 67 | 8.0 |
| 16 | 43.0 | 181.1 | 4.2x | 481 | 110 | 15.7 |
| 32 | 48.6 | 187.6 | 3.9x | 699 | 211 | 23.9 |
| 64 | 45.6 | 183.9 | 4.0x | 1488 | 412 | 32.0 |

### Mock model (cost = 50 ms + 2 ms per item)

| Clients | Baseline req/s | Batching req/s | Speedup | Baseline p95 (ms) | Batching p95 (ms) | Mean batch |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18.1 | 15.2 | 0.8x | 56 | 67 | 1.0 |
| 2 | 18.8 | 28.9 | 1.5x | 106 | 71 | 2.0 |
| 4 | 18.8 | 53.1 | 2.8x | 213 | 77 | 4.0 |
| 8 | 18.7 | 93.5 | 5.0x | 428 | 87 | 7.9 |
| 16 | 18.5 | 151.0 | 8.1x | 851 | 111 | 15.7 |
| 32 | 18.3 | 175.6 | 9.6x | 1700 | 211 | 18.3 |
| 64 | 18.0 | 257.7 | 14.3x | 3398 | 244 | 31.8 |

The mock gains more than DistilBERT because its fixed cost (50 ms) dwarfs its per-item cost (2 ms). The bigger the share of fixed cost, the more batching helps.

![Throughput, mock](bench/results/mock_throughput.png)
![Batch sizes at 32 clients, DistilBERT](bench/results/distilbert_batch_sizes_c32.png)

Raw numbers: [bench/results/distilbert.csv](bench/results/distilbert.csv), [bench/results/mock.csv](bench/results/mock.csv).

### How to read these numbers

- **At 1 client batching loses.** Nobody else is coming, so every request waits the full `MAX_WAIT_MS` for nothing: about +10 ms on the mock and +12 ms on DistilBERT.
- **Under load batching wins on both throughput and latency.** The baseline's latency grows linearly with clients because requests queue up behind one another; with batching they share model calls.
- **DistilBERT throughput flattens at ~185 req/s.** The model at batch 32 could do ~290 req/s, but the load generator, the HTTP server and PyTorch's 4 threads all share the same 4 vCPUs. A separate client machine would show a higher ceiling.
- **Mean batch at 32 clients is below 32.** In a closed loop all 32 clients get answers together and send the next request together, but parsing 32 HTTP requests in Python takes longer than the 10 ms window, so a few stragglers spill into a smaller next batch.

## Making the baseline honest

The mock model is `time.sleep`, which releases the GIL. Without care, the baseline would run many sleeps in parallel threads and look like it handles 30 requests at once, which a single CPU model cannot do. So the baseline holds an `asyncio.Lock` around each model call: one model call at a time, exactly like the batcher, which runs one batch at a time. The only difference between the two modes is whether requests share a call.

## Two bugs the benchmark found

1. **The load generator was the bottleneck.** One shared `httpx.AsyncClient` with 64 connections spent its time in pool bookkeeping: ~190 req/s at 64 connections against an endpoint that does nothing, versus ~1,190 req/s with one client per worker. The tester now gives each worker its own client.
2. **Batch sizes alternated 31, 1, 31, 1.** The wait timer originally started when a request *arrived*. Requests that arrived while a batch was running were already "expired" at pickup and got flushed alone, blocking the model for a full call. The timer now starts when the batcher *picks up* the first request of a batch. See the comment at the top of [server/batcher.py](server/batcher.py).

## Run it

Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

./bench.sh              # tests + mock benchmark + charts (about 3 minutes)
./bench.sh distilbert   # same with the real model (downloads ~270 MB once)
./bench.sh all          # both
```

Serve it yourself:

```bash
MODE=batching MODEL=mock uvicorn server.app:app --port 8000
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"text": "great movie"}'
curl localhost:8000/stats     # batch size histogram
python -m loadtest.client --url http://localhost:8000 --concurrency 1 8 32 --duration 10
```

Settings (environment variables, see [server/config.py](server/config.py)): `MODE` (`batching` or `baseline`), `MODEL` (`mock` or `distilbert`), `MAX_BATCH_SIZE` (32), `MAX_WAIT_MS` (10), `MOCK_FIXED_MS` (50), `MOCK_PER_ITEM_MS` (2).

Docker:

```bash
docker build -t batching .
docker run --rm -p 8000:8000 -e MODEL=distilbert batching
docker run --rm -v "$PWD/bench/results:/app/bench/results" batching ./bench.sh all
```

Tests: `python -m pytest -q` (batcher routes each result to the right caller, never exceeds the batch cap, flushes a full batch immediately, flushes a lone request after `MAX_WAIT_MS`, propagates model errors to every caller and keeps running; percentile math).

## Layout

```
server/
  config.py     settings from environment variables
  model.py      MockModel and DistilBertModel, both predict(list[str]) -> list[dict]
  batcher.py    the dynamic batcher (queue + futures + one worker task)
  app.py        FastAPI app: /predict, /health, /stats, /stats/reset
loadtest/
  client.py     closed-loop async load generator
  metrics.py    percentiles, throughput, mean batch size
bench/
  run_bench.py  starts the server in each mode, runs every load level, writes CSV
  plot.py       CSV -> PNG charts
  results/      CSVs and charts from the runs above
tests/          pytest suite
docs/EXPLAINED.md
bench.sh        one-command benchmark
Dockerfile
```

## Limits

- Closed-loop load (each client waits for its answer before sending again). Real traffic is often open-loop (requests arrive at a rate regardless of answers), which punishes the baseline even harder once arrival rate exceeds its capacity.
- One server process, one model replica. Production servers (Triton, TorchServe, vLLM) add multiple replicas, padding-aware batching and, for LLMs, continuous batching at the token level.
- Client and server share one machine, which caps the DistilBERT numbers (see above).
