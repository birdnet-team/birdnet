"""A prediction tensor whose width follows its blocks (``fit_width``)."""

import multiprocessing as mp

import numpy as np
import pytest

from birdnet.acoustic.inference.core.prediction.prediction_tensor import (
  AcousticPredictionTensor,
)

pytestmark = pytest.mark.no_tf

N_SPECIES = 40


def _tensor() -> AcousticPredictionTensor:
  return AcousticPredictionTensor(
    session_id="test",
    n_inputs=2,
    top_k=N_SPECIES,
    n_species=N_SPECIES,
    half_precision=False,
    input_indices_dtype=np.dtype(np.uint8),
    segment_indices_dtype=np.dtype(np.uint8),
    max_segment_index=mp.RawValue("I", 1),
    fit_width=True,
  )


def _write(
  tensor: AcousticPredictionTensor, input_idx: int, segment_idx: int, n_species: int
) -> None:
  """Write one segment whose block is exactly as wide as its ``n_species``."""
  width = max(1, n_species)
  ids = np.zeros((1, width), dtype=tensor._species_ids.dtype)
  scores = np.zeros((1, width), dtype=tensor._species_probs.dtype)
  masked = np.ones((1, width), dtype=bool)
  ids[0, :n_species] = np.arange(1, n_species + 1)
  scores[0, :n_species] = np.linspace(0.9, 0.5, n_species)
  masked[0, :n_species] = False
  tensor.write_block(
    np.array([input_idx], dtype=np.uint8),
    np.array([segment_idx], dtype=np.uint8),
    ids,
    scores,
    masked,
  )


def test_a_wider_block_keeps_the_rows_written_before_it() -> None:
  tensor = _tensor()
  _write(tensor, 0, 0, 3)
  before = [array[0, 0, :3].copy() for array in tensor.arrays()]

  _write(tensor, 1, 1, 21)

  ids, scores, masked = tensor.arrays()
  assert ids.shape[2] >= 21
  for array, expected in zip(tensor.arrays(), before, strict=True):
    np.testing.assert_array_equal(array[0, 0, :3], expected)
  assert masked[0, 0, 3:].all()
  assert not ids[0, 0, 3:].any()
  assert not scores[0, 0, 3:].any()
  assert not masked[1, 1, :21].any()
  np.testing.assert_array_equal(ids[1, 1, :21], np.arange(1, 22))


def test_the_arrays_double_their_width_up_to_top_k() -> None:
  tensor = _tensor()
  _write(tensor, 0, 0, 5)

  _write(tensor, 0, 1, 6)
  assert tensor._species_ids.shape[2] == 10

  _write(tensor, 1, 0, 21)
  _write(tensor, 1, 1, 22)
  assert tensor._species_ids.shape[2] == N_SPECIES


def test_a_block_narrower_than_the_arrays_clears_the_rest_of_its_rows() -> None:
  tensor = _tensor()
  _write(tensor, 1, 0, 6)
  # A row that was not written yet holds whatever was in memory.
  tensor._species_ids[0] = 7
  tensor._species_probs[0] = 0.7

  _write(tensor, 0, 0, 2)

  ids, scores, masked = tensor.arrays()
  assert ids.shape[2] == 6
  assert masked[0, 0].tolist() == [False, False] + [True] * (ids.shape[2] - 2)
  assert not ids[0, 0, 2:].any()
  assert not scores[0, 0, 2:].any()


def test_the_arrays_end_as_wide_as_the_processable_inputs_need() -> None:
  tensor = _tensor()
  _write(tensor, 0, 0, 3)
  _write(tensor, 0, 1, 0)
  _write(tensor, 1, 0, 21)

  tensor.set_unprocessable_inputs({1})

  for array in tensor.arrays():
    assert array.shape == (2, 2, 3)
  assert tensor._species_ids[0, 0].tolist() == [1, 2, 3]
  assert tensor._species_masked[1].all()


def test_a_run_without_an_unmasked_entry_keeps_one_column() -> None:
  tensor = _tensor()
  _write(tensor, 0, 0, 0)

  tensor.set_unprocessable_inputs(set())

  for array in tensor.arrays():
    assert array.shape == (2, 2, 1)
  assert tensor._species_masked.all()


def test_copy_file_slice_is_as_wide_as_that_file_needs() -> None:
  tensor = _tensor()
  _write(tensor, 0, 0, 3)
  _write(tensor, 0, 1, 5)
  _write(tensor, 1, 0, 21)

  copies = tensor.copy_file_slice(0, 2)

  for copy, array in zip(copies, tensor.arrays(), strict=True):
    assert copy.shape == (1, 2, 5)
    np.testing.assert_array_equal(copy[0], array[0, :2, :5])
    assert not np.shares_memory(copy, array)
  assert [array.shape for array in tensor.copy_file_slice(0, 0)] == [(1, 0, 1)] * 3


def test_a_tensor_of_fixed_width_refuses_a_narrower_block() -> None:
  tensor = AcousticPredictionTensor(
    session_id="test",
    n_inputs=1,
    top_k=4,
    n_species=N_SPECIES,
    half_precision=False,
    input_indices_dtype=np.dtype(np.uint8),
    segment_indices_dtype=np.dtype(np.uint8),
    max_segment_index=mp.RawValue("I", 1),
  )

  with pytest.raises(AssertionError):
    _write(tensor, 0, 0, 3)
