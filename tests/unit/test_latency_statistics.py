import math

import numpy as np
import pytest

from vision_inference_regression.timing import (
    compare_latency,
    exclude_warmup,
    summarise_latency,
)


def test_warmup_excluded_by_count() -> None:
    measured, excluded = exclude_warmup([50.0, 20.0, 10.0, 10.0], warmup_count=2)
    assert measured == [10.0, 10.0]
    assert excluded == 2


def test_warmup_needs_both_count_and_time() -> None:
    samples = [5.0, 5.0, 5.0, 5.0, 5.0]
    assert exclude_warmup(samples, warmup_count=1, warmup_ms=12.0)[1] == 3
    assert exclude_warmup(samples, warmup_count=4, warmup_ms=1.0)[1] == 4


def test_warmup_can_consume_everything() -> None:
    assert exclude_warmup([1.0, 1.0], warmup_count=5) == ([], 2)
    assert summarise_latency([1.0, 1.0], warmup_count=5) is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_invalid_samples_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="finite and not negative"):
        summarise_latency([1.0, bad])


def test_negative_warmup_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="must not be negative"):
        exclude_warmup([1.0], warmup_count=-1)


def test_summary_percentiles_on_generated_samples() -> None:
    rng = np.random.default_rng(3)
    steady = rng.normal(10.0, 0.1, 1000).clip(min=0.0)
    samples = [200.0, 150.0, *steady.tolist()]
    summary = summarise_latency(samples, warmup_count=2)
    assert summary is not None
    assert summary.count == 1000
    assert summary.warmup_excluded == 2
    assert summary.median_ms == pytest.approx(np.median(steady))
    assert summary.p90_ms == pytest.approx(np.percentile(steady, 90))
    assert summary.p99_ms == pytest.approx(np.percentile(steady, 99))
    assert summary.min_ms <= summary.median_ms <= summary.p90_ms <= summary.p95_ms
    assert summary.p95_ms <= summary.p99_ms <= summary.max_ms
    assert not summary.noisy
    assert summary.as_dict()["count"] == 1000


def test_long_tail_is_flagged_noisy() -> None:
    samples = [10.0] * 95 + [40.0] * 5
    summary = summarise_latency(samples)
    assert summary is not None
    assert summary.noisy
    assert summary.p99_over_median == pytest.approx(4.0)


def test_single_sample_has_zero_spread() -> None:
    summary = summarise_latency([3.0])
    assert summary is not None
    assert summary.std_ms == 0.0


def test_zero_latency_ratios() -> None:
    summary = summarise_latency([0.0, 0.0])
    assert summary is not None
    assert summary.p99_over_median == 1.0
    tail = summarise_latency([0.0, 0.0, 0.0, 5.0])
    assert tail is not None
    assert math.isinf(tail.p99_over_median)


def test_compare_latency_report_only_by_default() -> None:
    reference = summarise_latency([10.0] * 20)
    candidate = summarise_latency([15.0] * 20)
    result = compare_latency(reference, candidate)
    assert result.median_ratio == pytest.approx(1.5)
    assert result.passed is None
    assert result.reason is None


def test_compare_latency_gate() -> None:
    reference = summarise_latency([10.0] * 20)
    slow = summarise_latency([15.0] * 20)
    fast = summarise_latency([9.0] * 20)
    failed = compare_latency(reference, slow, max_median_ratio=1.2)
    assert failed.passed is False
    assert failed.reason is not None
    assert "1.50 times" in failed.reason
    assert compare_latency(reference, fast, max_median_ratio=1.2).passed is True


def test_compare_latency_skips_noisy_and_missing() -> None:
    reference = summarise_latency([10.0] * 20)
    noisy = summarise_latency([10.0] * 95 + [40.0] * 5)
    assert compare_latency(reference, noisy, max_median_ratio=1.2).passed is None
    missing = compare_latency(reference, None, max_median_ratio=1.2)
    assert missing.passed is None
    assert missing.reason == "latency missing on one side"
    assert compare_latency(reference, noisy).as_dict()["max_median_ratio"] is None


def test_zero_reference_median_gives_infinite_ratio() -> None:
    reference = summarise_latency([0.0] * 5)
    candidate = summarise_latency([1.0] * 5)
    assert math.isinf(compare_latency(reference, candidate).median_ratio or 0.0)
