import base64
import binascii
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from vision_inference_regression.runners.saved_run import (
    InputError,
    Iteration,
    SavedRun,
    as_output_arrays,
)
from vision_inference_regression.timing import LatencySamples

TYPE_MARKER = "polygraphy_class"
LEGACY_PREFIX = "__polygraphy_encoded_"
LEGACY_MARKER = "polygraphy_serialized_json_type"
RUNTIME_CLOCK = "polygraphy runtime"


@dataclass(frozen=True)
class _EncodedIteration:
    outputs: dict[str, object]
    runtime: float | None
    runner_name: str | None


@dataclass(frozen=True)
class _EncodedRunResults:
    entries: list[Any]


def decode_array(encoded: str) -> npt.NDArray[Any]:
    try:
        data = base64.b64decode(encoded.encode(), validate=True)
    except (binascii.Error, ValueError):
        data = encoded.encode("latin-1")
    try:
        loaded = np.load(io.BytesIO(data), allow_pickle=False)
    except (OSError, ValueError) as error:
        raise InputError(f"could not decode a saved array: {error}") from error
    if isinstance(loaded, np.ndarray):
        return loaded
    with loaded as archive:
        if not archive.files:
            raise InputError("saved array archive is empty")
        first: npt.NDArray[Any] = archive[archive.files[0]]
        return first


def _type_name(document: dict[str, Any]) -> str | None:
    marker = document.get(TYPE_MARKER)
    if isinstance(marker, str):
        return marker
    for key, value in document.items():
        if key.startswith(LEGACY_PREFIX) and value == LEGACY_MARKER:
            return key[len(LEGACY_PREFIX) :]
    return None


def _decode_object(document: dict[str, Any]) -> object:
    type_name = _type_name(document)
    if type_name is None:
        return document
    if type_name == "ndarray":
        return decode_array(str(document["array"]))
    if type_name in {"LazyArray", "LazyNumpyArray"}:
        return document["values"]
    if type_name == "IterationResult":
        runtime = document.get("runtime")
        runner_name = document.get("runner_name")
        return _EncodedIteration(
            outputs=dict(document.get("outputs") or {}),
            runtime=float(runtime) if isinstance(runtime, int | float) else None,
            runner_name=str(runner_name) if runner_name is not None else None,
        )
    if type_name == "RunResults":
        return _EncodedRunResults(list(document.get("lst") or []))
    raise InputError(f"unsupported saved type {type_name!r}; only NumPy arrays are read")


def _read_file(path: Path) -> list[tuple[str, list[_EncodedIteration]]]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"), object_hook=_decode_object)
    except json.JSONDecodeError as error:
        raise InputError(f"{path} is not valid JSON: {error}") from error
    except (KeyError, TypeError) as error:
        raise InputError(f"{path} is not a Polygraphy results file: {error}") from error
    if not isinstance(document, _EncodedRunResults):
        raise InputError(f"{path} does not hold Polygraphy RunResults")
    runs: list[tuple[str, list[_EncodedIteration]]] = []
    for entry in document.entries:
        if not (isinstance(entry, list) and len(entry) == 2 and isinstance(entry[1], list)):
            raise InputError(f"{path} has a malformed runner entry")
        name, iterations = entry
        if not all(isinstance(item, _EncodedIteration) for item in iterations):
            raise InputError(f"{path} has a malformed iteration for runner {name!r}")
        runs.append((str(name), iterations))
    return runs


def read_polygraphy_results(path: Path) -> dict[str, list[Iteration]]:
    if path.is_dir():
        files = sorted(item for item in path.glob("*.json") if item.is_file())
        if not files:
            raise InputError(f"{path} holds no .json files")
    elif path.is_file():
        files = [path]
    else:
        raise InputError(f"{path} does not exist")
    results: dict[str, list[Iteration]] = {}
    for file in files:
        for runner_name, encoded_iterations in _read_file(file):
            iterations = results.setdefault(runner_name, [])
            for encoded in encoded_iterations:
                index = len(iterations)
                iterations.append(
                    Iteration(
                        iteration_id=f"iteration-{index}",
                        outputs=as_output_arrays(
                            encoded.outputs, f"{file} runner {runner_name} iteration {index}"
                        ),
                        runtime_ms=None if encoded.runtime is None else encoded.runtime * 1000.0,
                    )
                )
    if not results:
        raise InputError(f"{path} holds no runner results")
    return results


def select_runner(results: dict[str, list[Iteration]], name: str | None) -> str:
    names = list(results)
    if name is None:
        if len(names) == 1:
            return names[0]
        raise InputError(f"several runners found, choose one of: {', '.join(names)}")
    if name in results:
        return name
    matches = [candidate for candidate in names if candidate.startswith(name)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise InputError(f"runner {name!r} not found; available: {', '.join(names)}")
    raise InputError(f"runner prefix {name!r} is ambiguous: {', '.join(matches)}")


def runner_names(path: Path) -> list[str]:
    return list(read_polygraphy_results(path))


def load_polygraphy_run(path: Path, runner_name: str | None = None) -> SavedRun:
    results = read_polygraphy_results(path)
    selected = select_runner(results, runner_name)
    iterations = tuple(results[selected])
    runtimes = [item.runtime_ms for item in iterations]
    latency = (
        LatencySamples(
            samples_ms=tuple(value for value in runtimes if value is not None),
            warmup_count=None,
            clock=RUNTIME_CLOCK,
            source=str(path),
        )
        if runtimes and all(value is not None for value in runtimes)
        else None
    )
    return SavedRun(
        source=str(path),
        source_format="polygraphy",
        runner_name=selected,
        iterations=iterations,
        latency=latency,
        environment=None,
    )
