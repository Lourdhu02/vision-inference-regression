from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class TensorDifference:
    name: str
    reference_shape: tuple[int, ...] | None
    candidate_shape: tuple[int, ...] | None
    compared_values: int
    max_abs_diff: float | None
    mean_abs_diff: float | None
    reference_nonfinite: int
    candidate_nonfinite: int
    note: str | None

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "reference_shape": None if self.reference_shape is None else list(self.reference_shape),
            "candidate_shape": None if self.candidate_shape is None else list(self.candidate_shape),
            "compared_values": self.compared_values,
            "max_abs_diff": self.max_abs_diff,
            "mean_abs_diff": self.mean_abs_diff,
            "reference_nonfinite": self.reference_nonfinite,
            "candidate_nonfinite": self.candidate_nonfinite,
            "note": self.note,
        }


@dataclass
class _Running:
    reference_shape: tuple[int, ...] | None = None
    candidate_shape: tuple[int, ...] | None = None
    compared_values: int = 0
    abs_diff_total: float = 0.0
    max_abs_diff: float | None = None
    reference_nonfinite: int = 0
    candidate_nonfinite: int = 0
    notes: list[str] = field(default_factory=list)


class TensorDiagnostics:
    def __init__(self) -> None:
        self._outputs: dict[str, _Running] = {}

    def add(
        self,
        reference: Mapping[str, npt.ArrayLike],
        candidate: Mapping[str, npt.ArrayLike],
    ) -> None:
        for name in [*reference, *(key for key in candidate if key not in reference)]:
            running = self._outputs.setdefault(name, _Running())
            reference_array = _as_float(reference.get(name))
            candidate_array = _as_float(candidate.get(name))
            if reference_array is not None:
                running.reference_shape = tuple(reference_array.shape)
                running.reference_nonfinite += int((~np.isfinite(reference_array)).sum())
            if candidate_array is not None:
                running.candidate_shape = tuple(candidate_array.shape)
                running.candidate_nonfinite += int((~np.isfinite(candidate_array)).sum())
            if name not in reference or name not in candidate:
                _note(running, "output present on one side only")
                continue
            if reference_array is None or candidate_array is None:
                _note(running, "not numeric")
                continue
            if reference_array.shape != candidate_array.shape:
                _note(running, "shapes differ")
                continue
            both_finite = np.isfinite(reference_array) & np.isfinite(candidate_array)
            differences = np.abs(reference_array[both_finite] - candidate_array[both_finite])
            if differences.size == 0:
                continue
            running.compared_values += int(differences.size)
            running.abs_diff_total += float(differences.sum())
            largest = float(differences.max())
            if running.max_abs_diff is None or largest > running.max_abs_diff:
                running.max_abs_diff = largest

    def results(self) -> list[TensorDifference]:
        return [
            TensorDifference(
                name=name,
                reference_shape=running.reference_shape,
                candidate_shape=running.candidate_shape,
                compared_values=running.compared_values,
                max_abs_diff=running.max_abs_diff,
                mean_abs_diff=(
                    running.abs_diff_total / running.compared_values
                    if running.compared_values
                    else None
                ),
                reference_nonfinite=running.reference_nonfinite,
                candidate_nonfinite=running.candidate_nonfinite,
                note="; ".join(running.notes) or None,
            )
            for name, running in self._outputs.items()
        ]


def _as_float(value: npt.ArrayLike | None) -> npt.NDArray[np.float64] | None:
    if value is None:
        return None
    array = np.asarray(value)
    if array.dtype == np.bool_ or np.issubdtype(array.dtype, np.number):
        return array.astype(np.float64)
    return None


def _note(running: _Running, message: str) -> None:
    if message not in running.notes:
        running.notes.append(message)
