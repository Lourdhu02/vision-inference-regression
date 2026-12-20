from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from vision_inference_regression.runners.backend import import_optional
from vision_inference_regression.runners.saved_run import OutputArrays

DEFAULT_PROVIDERS = ("CPUExecutionProvider",)


class OnnxRuntimeBackend:
    name = "onnxruntime"

    def __init__(self, model_path: Path, providers: Sequence[str] = DEFAULT_PROVIDERS) -> None:
        self._module = import_optional("onnxruntime", "onnxruntime")
        self._model_path = model_path
        self._session: Any = self._module.InferenceSession(
            str(model_path), providers=list(providers)
        )
        self._output_names = [str(output.name) for output in self._session.get_outputs()]

    def infer(self, feed: Mapping[str, npt.NDArray[Any]]) -> OutputArrays:
        values = self._session.run(self._output_names, dict(feed))
        return {
            name: np.asarray(value) for name, value in zip(self._output_names, values, strict=True)
        }

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.name,
            "model": self._model_path.name,
            "version": getattr(self._module, "__version__", None),
            "providers": [str(item) for item in self._session.get_providers()],
        }

    def close(self) -> None:
        self._session = None
