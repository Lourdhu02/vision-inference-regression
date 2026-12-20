import importlib
from collections.abc import Mapping
from types import ModuleType
from typing import Any, Protocol

import numpy.typing as npt

from vision_inference_regression.runners.saved_run import InputError, OutputArrays


class MissingBackendError(InputError):
    pass


class Backend(Protocol):
    name: str

    def infer(self, feed: Mapping[str, npt.NDArray[Any]]) -> OutputArrays: ...

    def describe(self) -> dict[str, object]: ...

    def close(self) -> None: ...


def import_optional(module_name: str, extra: str) -> ModuleType:
    try:
        return importlib.import_module(module_name)
    except ImportError as error:
        raise MissingBackendError(
            f"{module_name} is not installed; install it with "
            f"pip install 'vision-inference-regression[{extra}]'"
        ) from error
