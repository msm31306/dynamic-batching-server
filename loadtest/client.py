"""Async closed-loop load tester.

`concurrency` workers each send a request, wait for the answer, and immediately send
the next one, until `duration_s` passes. So there are always `concurrency` requests
in flight. Latency is measured per request on the client side.

CLI:  python -m loadtest.client --url http://localhost:8000 --concurrency 1 4 16 --duration 10
"""
import argparse
import asyncio
import csv
import random
import sys
import time

import httpx

from loadtest.metrics import mean_batch_size, summarize

SAMPLE_TEXTS = [
    "I loved this movie, the acting was wonderful.",
    "Terrible service, I will never come back.",
    "The product works exactly as described.",
    "This was a complete waste of money and time.",
    "An absolutely delightful experience from start to finish.",
    "The battery died after two days, very disappointing.",
    "Not bad, but I expected more for the price.",
    "Best purchase I have made all year!",
]


async def _worker(base_url: str, stop_at: float, latencies: list, errors: list) -> None:
    # One client (one keep-alive connection) per worker. A single shared httpx client
    # with 64+ connections spends most of its time in pool bookkeeping and becomes the
    # bottleneck (we measured ~190 req/s shared vs ~1,190 req/s per-worker on /health).
    async with httpx.AsyncClient(base_url=base_url, timeout=60) as client:
        while time.perf_counter() < stop_at:
            text = random.choice(SAMPLE_TEXTS)
            start = time.perf_counter()
            try:
                resp = await client.post("/predict", json={"text": text})
                resp.raise_for_status()
                latencies.append((time.perf_counter() - start) * 1000)
            except httpx.HTTPError:
                errors.append(1)


async def run_level(base_url: str, concurrency: int, duration_s: float, warmup_s: float = 1.0) -> dict:
    """Run one concurrency level and return its summary plus the server's batch size histogram."""
    async with httpx.AsyncClient(base_url=base_url, timeout=60) as admin:
        # Warm-up: get the server into steady state, results discarded.
        warm_until = time.perf_counter() + warmup_s
        await asyncio.gather(*(_worker(base_url, warm_until, [], []) for _ in range(concurrency)))
        await admin.post("/stats/reset")

        latencies: list[float] = []
        errors: list[int] = []
        start = time.perf_counter()
        stop_at = start + duration_s
        await asyncio.gather(*(_worker(base_url, stop_at, latencies, errors) for _ in range(concurrency)))
        wall = time.perf_counter() - start

        sizes = (await admin.get("/stats")).json()["batch_sizes"]

    row = {"concurrency": concurrency, **summarize(latencies, wall, len(errors))}
    row["mean_batch_size"] = mean_batch_size(sizes)
    row["batch_sizes"] = sizes
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--duration", type=float, default=10)
    ap.add_argument("--csv", help="optional output CSV path")
    args = ap.parse_args()

    rows = []
    for c in args.concurrency:
        row = asyncio.run(run_level(args.url, c, args.duration))
        rows.append(row)
        print(f"c={c:>3}  {row['throughput_rps']:7.1f} req/s  p50={row['p50_ms']:7.1f}  "
              f"p95={row['p95_ms']:7.1f}  p99={row['p99_ms']:7.1f} ms  batch={row['mean_batch_size']:.1f}",
              file=sys.stderr)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "batch_sizes"])
            w.writeheader()
            for r in rows:
                w.writerow({k: v for k, v in r.items() if k != "batch_sizes"})


if __name__ == "__main__":
    main()
