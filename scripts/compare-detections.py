import os
from pathlib import Path

from vision_inference_regression.compare import DetectionTolerances
from vision_inference_regression.compare.polygraphy_func import DetectionCompareFunc
from vision_inference_regression.decoders import DFineDecoder

LOG_PATH = os.environ.get("VIR_DETECTIONS_LOG")

compare_outputs = DetectionCompareFunc(
    decoder=DFineDecoder(),
    tolerances=DetectionTolerances(),
    log_path=Path(LOG_PATH) if LOG_PATH else None,
)
