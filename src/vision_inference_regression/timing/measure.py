import time
from collections.abc import Callable
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TimingSettings:
    warmup_count: int = 10
    warmup_seconds: float = 0.2
    min_runs: int = 10
    min_seconds: float = 3.0
    max_runs: int = 100_000

    def __post_init__(self) -> None:
        if self.warmup_count < 0 or self.warmup_seconds < 0.0:
            raise ValueError("warm-up count and time must not be negative")
        if self.min_runs < 1 or self.min_seconds < 0.0:
            raise ValueError("min_runs must be at least 1 and min_seconds not negative")
        if self.max_runs < self.min_runs:
            raise ValueError("max_runs must be at least min_runs")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Measurement:
    warmup_ms: tuple[float, ...]
    samples_ms: tuple[float, ...]
    clock: str


def measure_latency(
    work: Callable[[int], object],
    settings: TimingSettings,
    clock: Callable[[], float] = time.perf_counter,
    synchronize: Callable[[], None] | None = None,
    clock_name: str = "time.perf_counter",
) -> Measurement:
    iteration = 0

    def timed_call() -> float:
        nonlocal iteration
        start = clock()
        work(iteration)
        if synchronize is not None:
            synchronize()
        iteration += 1
        return (clock() - start) * 1000.0

    warmup: list[float] = []
    warmup_started = clock()
    while len(warmup) < settings.max_runs and (
        len(warmup) < settings.warmup_count or clock() - warmup_started < settings.warmup_seconds
    ):
        warmup.append(timed_call())

    samples: list[float] = []
    measured_started = clock()
    while len(samples) < settings.max_runs and (
        len(samples) < settings.min_runs or clock() - measured_started < settings.min_seconds
    ):
        samples.append(timed_call())
    return Measurement(warmup_ms=tuple(warmup), samples_ms=tuple(samples), clock=clock_name)
