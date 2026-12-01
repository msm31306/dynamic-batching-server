"""Benchmark baseline vs batching for one model.

For each mode it starts a fresh uvicorn server, runs every concurrency level,
stops the server, and writes everything to bench/results/<model>.csv.

Usage:  python -m bench.run_bench --model mock
        python -m bench.run_bench --model distilbert --duration 15
"""
import argparse
import asyncio
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from loadtest.client import run_level

RESULTS = Path(__file__).parent / "results"
PORT = 8765


def start_server(mode: str, model: str, max_batch: int, max_wait_ms: float) -> subprocess.Popen:
    env = {**os.environ, "MODE": mode, "MODEL": model,
           "MAX_BATCH_SIZE": str(max_batch), "MAX_WAIT_MS": str(max_wait_ms)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.app:app", "--port", str(PORT), "--log-level", "warning"],
        env=env,
    )
    # Wait for /health (the DistilBERT model can take a while to load).
    for _ in range(600):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        if proc.poll() is not None:
            raise RuntimeError("server exited during startup")
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("server did not become healthy")


def headline(rows: list[dict], at: int) -> str:
    base = next(r for r in rows if r["mode"] == "baseline" and r["concurrency"] == at)
    bat = next(r for r in rows if r["mode"] == "batching" and r["concurrency"] == at)
    speedup = bat["throughput_rps"] / base["throughput_rps"]
    dp95 = bat["p95_ms"] - base["p95_ms"]
    return (f"At concurrency {at}: throughput {base['throughput_rps']:.1f} -> {bat['throughput_rps']:.1f} req/s "
            f"({speedup:.1f}x), p95 {base['p95_ms']:.0f} -> {bat['p95_ms']:.0f} ms ({dp95:+.0f} ms)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mock", choices=["mock", "distilbert"])
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--duration", type=float, default=10, help="seconds measured per level")
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--max-wait-ms", type=float, default=10)
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    rows = []
    for mode in ["baseline", "batching"]:
        print(f"== {args.model} / {mode} ==", flush=True)
        proc = start_server(mode, args.model, args.max_batch, args.max_wait_ms)
        try:
            for c in args.concurrency:
                row = asyncio.run(run_level(f"http://127.0.0.1:{PORT}", c, args.duration))
                row = {"model": args.model, "mode": mode, **row}
                rows.append(row)
                print(f"  c={c:>3}  {row['throughput_rps']:7.1f} req/s  p50={row['p50_ms']:7.1f}  "
                      f"p95={row['p95_ms']:7.1f}  p99={row['p99_ms']:7.1f} ms  "
                      f"mean batch={row['mean_batch_size']:.1f}  errors={row['errors']}", flush=True)
        finally:
            proc.terminate()
            proc.wait()

    out = RESULTS / f"{args.model}.csv"
    with open(out, "w", newline="") as f:
        fields = [k for k in rows[0] if k != "batch_sizes"] + ["batch_sizes"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "batch_sizes": json.dumps(r["batch_sizes"])})
    print(f"wrote {out}")
    for c in (1, args.max_batch):
        if c in args.concurrency:
            print(headline(rows, c))


if __name__ == "__main__":
    main()
