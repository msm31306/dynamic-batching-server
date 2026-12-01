import pytest

from loadtest.metrics import mean_batch_size, percentile, summarize


def test_percentile_interpolates():
    assert percentile([10, 20, 30, 40], 50) == 25.0
    assert percentile([10, 20, 30, 40], 0) == 10
    assert percentile([10, 20, 30, 40], 100) == 40


def test_percentile_unsorted_input_and_single_value():
    assert percentile([40, 10, 30, 20], 50) == 25.0
    assert percentile([7], 99) == 7


def test_percentile_matches_numpy_linear():
    # Values computed by hand: rank = (n-1)*p/100 over 1..100.
    xs = list(range(1, 101))
    assert percentile(xs, 95) == pytest.approx(95.05)
    assert percentile(xs, 99) == pytest.approx(99.01)


def test_percentile_rejects_bad_input():
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1, 2], 101)


def test_summarize():
    s = summarize([10, 20, 30, 40], wall_time_s=2.0, errors=1)
    assert s["requests"] == 4
    assert s["errors"] == 1
    assert s["throughput_rps"] == 2.0
    assert s["p50_ms"] == 25.0
    assert s["mean_ms"] == 25.0


def test_mean_batch_size():
    # 2 batches of size 4, 1 batch of size 1 -> 9 items / 3 batches
    assert mean_batch_size({"4": 2, "1": 1}) == 3.0
    assert mean_batch_size({}) == 0.0
