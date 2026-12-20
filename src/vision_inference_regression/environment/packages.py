from collections.abc import Callable, Iterable
from importlib import metadata

TRACKED_PACKAGES = (
    "vision-inference-regression",
    "numpy",
    "onnxruntime",
    "onnxruntime-gpu",
    "tensorrt",
    "tensorrt-cu12",
    "tensorrt-cu13",
    "polygraphy",
)


def collect_packages(
    names: Iterable[str] = TRACKED_PACKAGES,
    lookup: Callable[[str], str] = metadata.version,
) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = lookup(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions
