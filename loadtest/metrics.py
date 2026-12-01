"""Latency and throughput math. Pure functions, no I/O, easy to test."""
import math


def percentile(values: list[float], p: float) -> float:
    """p-th percentile (0..100) with linear interpolation between closest ranks.

    Same definition as numpy.percentile's default ("linear").
    Example: percentile([10, 20, 30, 40], 50) == 25.0
    """
    if not values:
        raise ValueError("percentile of empty list")
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    xs = sorted(values)
    rank = (len(xs) - 1) * p / 100  # fractional index into the sorted list
    lo, hi = math.floor(rank), math.ceil(rank)
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)


def summarize(latencies_ms: list[float], wall_time_s: float, errors: int = 0) -> dict:
    """Summary for one load level: request count, throughput, latency percentiles."""
    n = len(latencies_ms)
    return {
        "requests": n,
        "errors": errors,
        "throughput_rps": n / wall_time_s if wall_time_s > 0 else 0.0,
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
        "p99_ms": percentile(latencies_ms, 99),
        "mean_ms": sum(latencies_ms) / n,
    }


def mean_batch_size(batch_sizes: dict) -> float:
    """batch_sizes maps size -> number of batches. Returns the average items per batch."""
    batches = sum(batch_sizes.values())
    items = sum(int(size) * count for size, count in batch_sizes.items())
    return items / batches if batches else 0.0
