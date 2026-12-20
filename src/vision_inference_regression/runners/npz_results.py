from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt

from vision_inference_regression.environment import ENVIRONMENT_FILE_NAME, read_environment
from vision_inference_regression.runners.saved_run import InputError, Iteration, SavedRun
from vision_inference_regression.timing import LATENCY_FILE_NAME, read_latency_samples

save_archive: Callable[..., None] = np.savez


def read_npz(path: Path) -> dict[str, npt.NDArray[np.generic]]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}
    except (OSError, ValueError) as error:
        raise InputError(f"{path} is not a readable NumPy .npz file: {error}") from error


def write_npz(path: Path, outputs: Mapping[str, npt.ArrayLike]) -> None:
    arrays = {name: np.asarray(value) for name, value in outputs.items()}
    with path.open("wb") as handle:
        save_archive(handle, **arrays)


def npz_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.glob("*.npz") if path.is_file())


def load_npz_run(path: Path) -> SavedRun:
    if path.is_file():
        files = [path]
        directory = path.parent
        latency_path = None
        environment_path = None
    elif path.is_dir():
        files = npz_files(path)
        if not files:
            raise InputError(f"{path} holds no .npz files")
        directory = path
        latency_path = directory / LATENCY_FILE_NAME
        environment_path = directory / ENVIRONMENT_FILE_NAME
    else:
        raise InputError(f"{path} does not exist")
    iterations = tuple(Iteration(file.stem, read_npz(file)) for file in files)
    try:
        latency = (
            read_latency_samples(latency_path)
            if latency_path is not None and latency_path.is_file()
            else None
        )
        environment = (
            read_environment(environment_path)
            if environment_path is not None and environment_path.is_file()
            else None
        )
    except ValueError as error:
        raise InputError(str(error)) from error
    return SavedRun(
        source=str(path),
        source_format="npz",
        runner_name=None,
        iterations=iterations,
        latency=latency,
        environment=environment,
    )
