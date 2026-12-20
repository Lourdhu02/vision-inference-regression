import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class LatencySummary:
    count: int
    warmup_excluded: int
    mean_ms: float
    std_ms: float
    min_ms: float
    median_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    p99_over_median: float
    noisy: bool

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LatencyComparison:
    median_ratio: float | None
    p99_ratio: float | None
    max_median_ratio: float | None
    passed: bool | None
    reason: str | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_samples(samples_ms: Sequence[float]) -> list[float]:
    values = [float(value) for value in samples_ms]
    for value in values:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"latency samples must be finite and not negative, got {value}")
    return values


def exclude_warmup(
    samples_ms: Sequence[float], warmup_count: int = 0, warmup_ms: float = 0.0
) -> tuple[list[float], int]:
    if warmup_count < 0 or warmup_ms < 0.0:
        raise ValueError("warm-up count and time must not be negative")
    values = validate_samples(samples_ms)
    excluded = 0
    elapsed = 0.0
    while excluded < len(values) and (excluded < warmup_count or elapsed < warmup_ms):
        elapsed += values[excluded]
        excluded += 1
    return values[excluded:], excluded


def summarise_latency(
    samples_ms: Sequence[float],
    warmup_count: int = 0,
    warmup_ms: float = 0.0,
    noisy_ratio: float = 1.5,
) -> LatencySummary | None:
    measured, excluded = exclude_warmup(samples_ms, warmup_count, warmup_ms)
    if not measured:
        return None
    values = np.asarray(measured, dtype=np.float64)
    median = float(np.median(values))
    p99 = float(np.percentile(values, 99))
    ratio = p99 / median if median > 0.0 else math.inf if p99 > 0.0 else 1.0
    return LatencySummary(
        count=int(values.size),
        warmup_excluded=excluded,
        mean_ms=float(values.mean()),
        std_ms=float(values.std(ddof=1)) if values.size > 1 else 0.0,
        min_ms=min(measured),
        median_ms=median,
        p90_ms=float(np.percentile(values, 90)),
        p95_ms=float(np.percentile(values, 95)),
        p99_ms=p99,
        max_ms=max(measured),
        p99_over_median=ratio,
        noisy=ratio > noisy_ratio,
    )


def compare_latency(
    reference: LatencySummary | None,
    candidate: LatencySummary | None,
    max_median_ratio: float | None = None,
) -> LatencyComparison:
    if reference is None or candidate is None:
        return LatencyComparison(None, None, max_median_ratio, None, "latency missing on one side")
    median_ratio = _ratio(candidate.median_ms, reference.median_ms)
    p99_ratio = _ratio(candidate.p99_ms, reference.p99_ms)
    if max_median_ratio is None:
        return LatencyComparison(median_ratio, p99_ratio, None, None, None)
    if reference.noisy or candidate.noisy:
        return LatencyComparison(
            median_ratio, p99_ratio, max_median_ratio, None, "run flagged as noisy; not judged"
        )
    passed = median_ratio <= max_median_ratio
    reason = (
        None
        if passed
        else f"candidate median is {median_ratio:.2f} times the reference "
        f"(maximum {max_median_ratio})"
    )
    return LatencyComparison(median_ratio, p99_ratio, max_median_ratio, passed, reason)


def _ratio(numerator: float, denominator: float) -> float:
    if denominator > 0.0:
        return numerator / denominator
    return math.inf if numerator > 0.0 else 1.0
