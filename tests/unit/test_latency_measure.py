import json
from pathlib import Path

import pytest

from vision_inference_regression.timing import (
    LatencySamples,
    TimingSettings,
    measure_latency,
    read_latency_samples,
    write_latency_samples,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_warmup_and_measured_runs_follow_counts() -> None:
    clock = FakeClock()
    calls: list[int] = []

    def work(iteration: int) -> None:
        calls.append(iteration)
        clock.advance(0.002)

    settings = TimingSettings(warmup_count=3, warmup_seconds=0.0, min_runs=5, min_seconds=0.0)
    measurement = measure_latency(work, settings, clock=clock)
    assert calls == list(range(8))
    assert len(measurement.warmup_ms) == 3
    assert len(measurement.samples_ms) == 5
    assert measurement.samples_ms[0] == pytest.approx(2.0)
    assert measurement.clock == "time.perf_counter"


def test_time_limits_extend_runs() -> None:
    clock = FakeClock()

    def work(iteration: int) -> None:
        clock.advance(0.015625)

    settings = TimingSettings(warmup_count=1, warmup_seconds=0.0625, min_runs=1, min_seconds=0.125)
    measurement = measure_latency(work, settings, clock=clock)
    assert len(measurement.warmup_ms) == 4
    assert len(measurement.samples_ms) == 8


def test_max_runs_caps_a_slow_clock() -> None:
    clock = FakeClock()
    settings = TimingSettings(
        warmup_count=0, warmup_seconds=10.0, min_runs=2, min_seconds=10.0, max_runs=4
    )
    measurement = measure_latency(lambda iteration: None, settings, clock=clock)
    assert len(measurement.warmup_ms) == 4
    assert len(measurement.samples_ms) == 4


def test_synchronize_is_called_inside_the_timed_region() -> None:
    clock = FakeClock()
    synchronised: list[float] = []

    def synchronize() -> None:
        clock.advance(0.003)
        synchronised.append(clock.now)

    settings = TimingSettings(warmup_count=0, warmup_seconds=0.0, min_runs=2, min_seconds=0.0)
    measurement = measure_latency(lambda iteration: None, settings, clock, synchronize)
    assert len(synchronised) == 2
    assert measurement.samples_ms == pytest.approx((3.0, 3.0))


@pytest.mark.parametrize(
    "settings",
    [
        {"warmup_count": -1},
        {"warmup_seconds": -0.1},
        {"min_runs": 0},
        {"min_seconds": -1.0},
        {"min_runs": 10, "max_runs": 5},
    ],
)
def test_invalid_settings(settings: dict[str, float]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        TimingSettings(**settings)  # type: ignore[arg-type]


def test_latency_file_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "latency.json"
    samples = LatencySamples((5.0, 1.0, 1.1), warmup_count=1, clock="test", source="x")
    write_latency_samples(path, samples)
    loaded = read_latency_samples(path)
    assert loaded.samples_ms == (5.0, 1.0, 1.1)
    assert loaded.warmup_count == 1
    assert loaded.clock == "test"
    assert loaded.source == str(path)


def test_latency_file_accepts_plain_list(tmp_path: Path) -> None:
    path = tmp_path / "plain.json"
    path.write_text("[1.5, 2.5]", encoding="utf-8")
    loaded = read_latency_samples(path)
    assert loaded.samples_ms == (1.5, 2.5)
    assert loaded.warmup_count is None


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "not valid JSON"),
        (json.dumps({"samples": []}), "samples_ms"),
        (json.dumps({"unit": "s", "samples_ms": [1]}), "only ms"),
        (json.dumps({"samples_ms": [1], "warmup_count": -2}), "warmup_count"),
        (json.dumps({"samples_ms": [1, "fast"]}), "could not convert"),
        (json.dumps([1.0, -4.0]), "not negative"),
    ],
)
def test_latency_file_errors(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_latency_samples(path)
