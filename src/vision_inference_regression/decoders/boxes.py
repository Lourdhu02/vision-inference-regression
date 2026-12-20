from enum import StrEnum

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


class BoxFormat(StrEnum):
    XYXY = "xyxy"
    XYWH = "xywh"
    CXCYWH = "cxcywh"


def to_xyxy(boxes: npt.ArrayLike, box_format: BoxFormat) -> FloatArray:
    array = np.asarray(boxes, dtype=np.float64)
    if array.ndim < 1 or array.shape[-1] != 4:
        raise ValueError(f"boxes must have a last dimension of 4, got shape {array.shape}")
    if box_format is BoxFormat.XYXY:
        return array.copy()
    first, second, third, fourth = (array[..., index] for index in range(4))
    if box_format is BoxFormat.XYWH:
        return np.stack([first, second, first + third, second + fourth], axis=-1)
    half_width = third / 2.0
    half_height = fourth / 2.0
    return np.stack(
        [first - half_width, second - half_height, first + half_width, second + half_height],
        axis=-1,
    )


def box_areas(boxes: FloatArray) -> FloatArray:
    widths = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None)
    heights = np.clip(boxes[:, 3] - boxes[:, 1], 0.0, None)
    return widths * heights


def pairwise_iou(first: npt.ArrayLike, second: npt.ArrayLike) -> FloatArray:
    left = np.asarray(first, dtype=np.float64).reshape(-1, 4)
    right = np.asarray(second, dtype=np.float64).reshape(-1, 4)
    top_left = np.maximum(left[:, None, :2], right[None, :, :2])
    bottom_right = np.minimum(left[:, None, 2:], right[None, :, 2:])
    overlap = np.clip(bottom_right - top_left, 0.0, None)
    intersection = overlap[..., 0] * overlap[..., 1]
    union = box_areas(left)[:, None] + box_areas(right)[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0.0, intersection / union, 0.0)
    return np.nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0)
