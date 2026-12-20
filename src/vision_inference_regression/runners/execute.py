from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from vision_inference_regression.environment import (
    ENVIRONMENT_FILE_NAME,
    collect_environment,
    write_environment,
)
from vision_inference_regression.runners.backend import Backend
from vision_inference_regression.runners.npz_results import (
    load_npz_run,
    npz_files,
    write_npz,
)
from vision_inference_regression.runners.onnxruntime_runner import (
    DEFAULT_PROVIDERS,
    OnnxRuntimeBackend,
)
from vision_inference_regression.runners.saved_run import InputError, Iteration
from vision_inference_regression.runners.tensorrt_runner import TensorRTBackend
from vision_inference_regression.timing import (
    LATENCY_FILE_NAME,
    LatencySamples,
    TimingSettings,
    measure_latency,
    write_latency_samples,
)

BACKENDS = ("onnxruntime", "tensorrt")


@dataclass(frozen=True)
class RunOutcome:
    output_dir: Path
    images: int
    warmup_runs: int
    measured_runs: int


def create_backend(
    name: str,
    model_path: Path,
    providers: tuple[str, ...] = DEFAULT_PROVIDERS,
    fp16: bool = False,
    tf32: bool = False,
) -> Backend:
    if not model_path.is_file():
        raise InputError(f"model {model_path} does not exist")
    if name == "onnxruntime":
        return OnnxRuntimeBackend(model_path, providers)
    if name == "tensorrt":
        return TensorRTBackend(model_path, fp16=fp16, tf32=tf32)
    raise InputError(f"unknown backend {name!r}; choose one of {', '.join(BACKENDS)}")


def read_inputs(path: Path) -> list[Iteration]:
    return list(load_npz_run(path).iterations)


def prepare_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        if not output_dir.is_dir():
            raise InputError(f"{output_dir} exists and is not a folder")
        if npz_files(output_dir) or (output_dir / LATENCY_FILE_NAME).exists():
            raise InputError(f"{output_dir} already holds results; choose an empty folder")
    output_dir.mkdir(parents=True, exist_ok=True)


def run_backend(
    backend: Backend,
    inputs: list[Iteration],
    output_dir: Path,
    settings: TimingSettings,
    run_settings: Mapping[str, str] | None = None,
    collect: Callable[[Mapping[str, str] | None], dict[str, object]] = collect_environment,
) -> RunOutcome:
    if not inputs:
        raise InputError("no inputs to run")
    prepare_output_dir(output_dir)
    for item in inputs:
        write_npz(output_dir / f"{item.iteration_id}.npz", backend.infer(item.outputs))
    measurement = measure_latency(
        lambda iteration: backend.infer(inputs[iteration % len(inputs)].outputs), settings
    )
    write_latency_samples(
        output_dir / LATENCY_FILE_NAME,
        LatencySamples.from_measurement(measurement, source=str(output_dir)),
    )
    environment = collect(run_settings)
    environment["backend"] = backend.describe()
    environment["timing"] = settings.as_dict()
    write_environment(output_dir / ENVIRONMENT_FILE_NAME, environment)
    return RunOutcome(
        output_dir=output_dir,
        images=len(inputs),
        warmup_runs=len(measurement.warmup_ms),
        measured_runs=len(measurement.samples_ms),
    )
