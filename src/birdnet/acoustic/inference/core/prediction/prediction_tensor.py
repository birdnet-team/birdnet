from __future__ import annotations

import numpy as np
from numpy.typing import DTypeLike

from birdnet.acoustic.inference.core.tensor import (
  AcousticArrayTensorBase,
  AcousticTensorBase,
  _allocate,
)
from birdnet.utils.dtypes import UIntCType, get_uint_dtype


def _used_width(masked: np.ndarray) -> int:
  """Columns up to the last one with an unmasked entry, at least one."""
  used = np.flatnonzero(~masked.all(axis=tuple(range(masked.ndim - 1))))
  return int(used[-1]) + 1 if used.size else 1


class AcousticPredictionTensor(AcousticArrayTensorBase):
  """Species ids, scores and masks, ``top_k`` wide.

  With ``fit_width`` the width follows the data: a block is as wide as its
  segment with the most unmasked entries, and each row holds its unmasked
  entries first. The arrays take the width of the first block, widen with the
  later ones and are cut to the last column in use once the mask is final, in
  ``set_unprocessable_inputs``; ``copy_file_slice`` cuts a file's copy to what
  that file uses.
  """

  _ARRAYS = (("_species_ids", 0), ("_species_probs", 0.0), ("_species_masked", True))

  _species_ids: np.ndarray
  _species_probs: np.ndarray
  _species_masked: np.ndarray
  _fit_width = False
  _written = False

  def __init__(
    self,
    session_id: str,
    n_inputs: int,
    top_k: int,
    n_species: int,
    half_precision: bool,
    input_indices_dtype: DTypeLike,
    segment_indices_dtype: DTypeLike,
    max_segment_index: UIntCType,  # TODO: track max_n_segments
    fit_width: bool = False,
  ) -> None:
    species_probs_dtype = np.float16 if half_precision else np.float32
    self._fit_width = fit_width
    self._top_k = top_k
    width = 1 if fit_width else top_k
    super().__init__(
      session_id,
      n_inputs,
      input_indices_dtype,
      segment_indices_dtype,
      max_segment_index,
      array_specs=(
        ("_species_ids", width, get_uint_dtype(max(0, n_species - 1))),
        ("_species_probs", width, species_probs_dtype),
        ("_species_masked", width, bool),
      ),
    )

  def _ensure_width(self, needed_width: int) -> None:
    old_width = self._species_ids.shape[2]
    if needed_width <= old_width:
      return

    # Doubled, so a run whose blocks widen one column at a time copies its
    # arrays a few times and not once per column.
    new_width = min(self._top_k, max(needed_width, 2 * old_width))
    for name, value in self._ARRAYS:
      old = getattr(self, name)
      shape = (old.shape[0], old.shape[1], new_width)
      if self._written:
        new = np.full(shape, value, dtype=old.dtype)
        new[:, :, :old_width] = old
      else:
        # Ids and scores stay unfilled: filled, a first block as wide as the
        # class list brings the rows no block ever writes into resident memory.
        new = _allocate(shape, old.dtype)
      setattr(self, name, new)

    self._logger.debug(
      f"[widened] from {old_width} to {new_width} columns. "
      f"Resulting array allocated: {self.memory_usage_mb:.2f} MB"
    )

  def write_block(
    self,
    input_indices: np.ndarray,
    segment_indices: np.ndarray,
    top_k_species: np.ndarray,  # 2dim
    top_k_scores: np.ndarray,  # 2dim
    top_k_mask: np.ndarray,  # 2dim
  ) -> None:
    assert top_k_species.dtype == self._species_ids.dtype
    assert top_k_scores.dtype == self._species_probs.dtype
    assert top_k_mask.dtype == self._species_masked.dtype
    width = top_k_species.shape[1]
    assert self._fit_width or width == self._species_ids.shape[2]
    self._prepare_block(input_indices, segment_indices)
    self._ensure_width(width)
    self._species_ids[input_indices, segment_indices, :width] = top_k_species
    self._species_probs[input_indices, segment_indices, :width] = top_k_scores
    self._species_masked[input_indices, segment_indices, :width] = top_k_mask
    if width < self._species_ids.shape[2]:
      # A row that was not written yet holds whatever was in memory.
      self._species_ids[input_indices, segment_indices, width:] = 0
      self._species_probs[input_indices, segment_indices, width:] = 0
    self._written = True

  def set_unprocessable_inputs(self, unprocessable_inputs: set[int]) -> None:
    super().set_unprocessable_inputs(unprocessable_inputs)
    if self._fit_width:
      width = _used_width(self._species_masked)
      for name, _ in self._ARRAYS:
        setattr(self, name, getattr(self, name)[:, :, :width])

  def copy_file_slice(self, file_idx: int, n_segments: int) -> tuple[np.ndarray, ...]:
    if not self._fit_width:
      return super().copy_file_slice(file_idx, n_segments)
    assert 0 <= n_segments <= self.current_n_segments
    width = _used_width(self._species_masked[file_idx, :n_segments])
    return tuple(
      array[file_idx, :n_segments, :width].copy()[np.newaxis] for array in self.arrays()
    )


class PrebuiltPredictionTensor(AcousticPredictionTensor):
  """Minimal tensor holder wrapping already-materialised per-file arrays.

  Used to build a single-file ``AcousticFilePredictionResult`` from the slice
  copied out of the shared result tensor, without re-running any inference.
  """

  def __init__(
    self,
    species_ids: np.ndarray,
    species_probs: np.ndarray,
    species_masked: np.ndarray,
  ) -> None:
    AcousticTensorBase.__init__(self)
    self._species_ids = species_ids
    self._species_probs = species_probs
    self._species_masked = species_masked

  def write_block(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
    raise NotImplementedError("PrebuiltPredictionTensor is read-only.")
