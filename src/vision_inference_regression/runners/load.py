from pathlib import Path

from vision_inference_regression.runners.npz_results import load_npz_run, npz_files
from vision_inference_regression.runners.polygraphy_results import load_polygraphy_run
from vision_inference_regression.runners.saved_run import InputError, SavedRun

NPZ_FORMAT = "npz"
POLYGRAPHY_FORMAT = "polygraphy"


def detect_format(path: Path) -> str:
    if path.is_dir():
        if npz_files(path):
            return NPZ_FORMAT
        if any(item.is_file() for item in path.glob("*.json")):
            return POLYGRAPHY_FORMAT
        raise InputError(f"{path} holds neither .npz nor .json results")
    if not path.exists():
        raise InputError(f"{path} does not exist")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return NPZ_FORMAT
    if suffix == ".json":
        return POLYGRAPHY_FORMAT
    raise InputError(f"{path} is neither a .npz file nor a Polygraphy .json file")


def load_saved_run(path: Path, runner_name: str | None = None) -> SavedRun:
    source_format = detect_format(path)
    if source_format == NPZ_FORMAT:
        if runner_name is not None:
            raise InputError("a runner name applies only to Polygraphy results")
        return load_npz_run(path)
    return load_polygraphy_run(path, runner_name)
