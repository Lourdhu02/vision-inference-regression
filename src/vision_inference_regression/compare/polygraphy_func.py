import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from vision_inference_regression.compare.detection import (
    DetectionTolerances,
    ImageComparison,
    compare_detections,
)
from vision_inference_regression.decoders import DecodeError, DFineDecoder

LOGGER = logging.getLogger("vision_inference_regression")
RESULT_KEY = "detections"


def _arrays(outputs: Mapping[str, Any]) -> dict[str, npt.NDArray[Any]]:
    return {str(name): np.asarray(value) for name, value in outputs.items()}


def _log_line(image: ImageComparison) -> dict[str, object]:
    return {
        "id": image.image_id,
        "verdict": "pass" if image.passed else "fail",
        "reasons": list(image.reasons),
        "reference_count": image.reference_count,
        "candidate_count": image.candidate_count,
        "matched": len(image.matched),
        "lost": len(image.lost),
        "new": len(image.new),
        "moved": image.moved_count,
        "score_changed": image.score_changed_count,
        "candidate_nonfinite": image.candidate_nonfinite,
    }


class DetectionCompareFunc:
    def __init__(
        self,
        decoder: DFineDecoder | None = None,
        tolerances: DetectionTolerances | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.decoder = decoder or DFineDecoder()
        self.tolerances = tolerances or DetectionTolerances()
        self.log_path = log_path

    def __call__(
        self, reference: Mapping[str, Any], candidate: Mapping[str, Any]
    ) -> dict[str, bool]:
        try:
            reference_images = self.decoder.decode(_arrays(reference))
            candidate_images = self.decoder.decode(_arrays(candidate))
        except DecodeError as error:
            LOGGER.error("could not decode outputs: %s", error)
            return {RESULT_KEY: False}
        if len(reference_images) != len(candidate_images):
            LOGGER.error(
                "batch sizes differ: %d and %d", len(reference_images), len(candidate_images)
            )
            return {RESULT_KEY: False}
        single = len(reference_images) == 1
        verdicts: dict[str, bool] = {}
        for index, (reference_image, candidate_image) in enumerate(
            zip(reference_images, candidate_images, strict=True)
        ):
            key = RESULT_KEY if single else f"{RESULT_KEY}[{index}]"
            image = compare_detections(key, reference_image, candidate_image, self.tolerances)
            for reason in image.reasons:
                LOGGER.warning("%s: %s", key, reason)
            self._append_log(image)
            verdicts[key] = image.passed
        return verdicts

    def _append_log(self, image: ImageComparison) -> None:
        if self.log_path is None:
            return
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_log_line(image)) + "\n")


compare_outputs = DetectionCompareFunc()
