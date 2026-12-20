import json
from dataclasses import dataclass
from pathlib import Path

from vision_inference_regression.timing.measure import Measurement
from vision_inference_regression.timing.statistics import validate_samples

LATENCY_FILE_NAME = "latency.json"


@dataclass(frozen=True)
class LatencySamples:
    samples_ms: tuple[float, ...]
    warmup_count: int | None
    clock: str | None
    source: str

    @classmethod
    def from_measurement(cls, measurement: Measurement, source: str) -> "LatencySamples":
        return cls(
            samples_ms=measurement.warmup_ms + measurement.samples_ms,
            warmup_count=len(measurement.warmup_ms),
            clock=measurement.clock,
            source=source,
        )


def write_latency_samples(path: Path, samples: LatencySamples) -> None:
    document = {
        "unit": "ms",
        "clock": samples.clock,
        "warmup_count": samples.warmup_count,
        "samples_ms": list(samples.samples_ms),
    }
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def read_latency_samples(path: Path) -> LatencySamples:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error
    if isinstance(document, list):
        return LatencySamples(tuple(validate_samples(document)), None, None, str(path))
    if not isinstance(document, dict) or not isinstance(document.get("samples_ms"), list):
        raise ValueError(f"{path} must be a list of numbers or an object with samples_ms")
    unit = document.get("unit", "ms")
    if unit != "ms":
        raise ValueError(f"{path} uses unit {unit!r}; only ms is supported")
    warmup_count = document.get("warmup_count")
    if warmup_count is not None and (not isinstance(warmup_count, int) or warmup_count < 0):
        raise ValueError(f"{path} has an invalid warmup_count")
    clock = document.get("clock")
    return LatencySamples(
        samples_ms=tuple(validate_samples(document["samples_ms"])),
        warmup_count=warmup_count,
        clock=clock if isinstance(clock, str) else None,
        source=str(path),
    )
