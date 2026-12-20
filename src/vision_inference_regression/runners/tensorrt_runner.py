from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from vision_inference_regression.runners.backend import import_optional
from vision_inference_regression.runners.saved_run import OutputArrays


class TensorRTBackend:
    name = "tensorrt"

    def __init__(self, model_path: Path, fp16: bool = False, tf32: bool = False) -> None:
        tensorrt = import_optional("tensorrt", "tensorrt")
        trt_backend = import_optional("polygraphy.backend.trt", "tensorrt")
        self._version = getattr(tensorrt, "__version__", None)
        self._model_path = model_path
        self._from_onnx = model_path.suffix.lower() == ".onnx"
        self._fp16 = fp16
        self._tf32 = tf32
        if self._from_onnx:
            loader = trt_backend.EngineFromNetwork(
                trt_backend.NetworkFromOnnxPath(str(model_path)),
                config=trt_backend.CreateConfig(fp16=fp16, tf32=tf32),
            )
        else:
            loader = trt_backend.EngineFromPath(str(model_path))
        self._runner: Any = trt_backend.TrtRunner(loader)
        self._runner.activate()

    def infer(self, feed: Mapping[str, npt.NDArray[Any]]) -> OutputArrays:
        outputs = self._runner.infer(dict(feed))
        return {str(name): np.asarray(value) for name, value in outputs.items()}

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.name,
            "model": self._model_path.name,
            "version": self._version,
            "built_from_onnx": self._from_onnx,
            "fp16": self._fp16 if self._from_onnx else None,
            "tf32": self._tf32 if self._from_onnx else None,
        }

    def close(self) -> None:
        if self._runner is not None:
            self._runner.deactivate()
            self._runner = None
