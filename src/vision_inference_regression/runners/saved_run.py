from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from vision_inference_regression.timing import LatencySamples

OutputArrays = dict[str, npt.NDArray[Any]]


class InputError(ValueError):
    pass


@dataclass(frozen=True)
class Iteration:
    iteration_id: str
    outputs: OutputArrays
    runtime_ms: float | None = None


@dataclass(frozen=True)
class SavedRun:
    source: str
    source_format: str
    runner_name: str | None
    iterations: tuple[Iteration, ...]
    latency: LatencySamples | None
    environment: dict[str, object] | None

    def describe(self) -> dict[str, object]:
        return {
            "source": self.source,
            "format": self.source_format,
            "runner": self.runner_name,
            "iterations": len(self.iterations),
            "outputs": sorted({name for item in self.iterations for name in item.outputs}),
        }


def as_output_arrays(values: dict[str, object], where: str) -> OutputArrays:
    arrays: OutputArrays = {}
    for name, value in values.items():
        if not isinstance(value, np.ndarray):
            raise InputError(f"{where}: output {name!r} is not an array")
        arrays[str(name)] = value
    return arrays
