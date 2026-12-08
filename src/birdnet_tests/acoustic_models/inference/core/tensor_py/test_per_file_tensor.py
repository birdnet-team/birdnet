"""``AcousticPerFileTensor`` holds a file's rows only until they are copied."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from birdnet.acoustic.inference.core.encoding.encoding_tensor import (
  AcousticEncodingTensor,
)
from birdnet.acoustic.inference.core.tensor import AcousticPerFileTensor

pytestmark = pytest.mark.no_tf

EMB_DIM = 4


def _file_tensor(n_segments: int) -> AcousticEncodingTensor:
  return AcousticEncodingTensor(
    session_id="test",
    n_inputs=1,
    emb_dim=EMB_DIM,
    half_precision=False,
    input_indices_dtype=np.dtype(np.uint8),
    segment_indices_dtype=np.dtype(np.uint8),
    max_segment_index=ctypes.c_uint8(max(0, n_segments - 1)),
  )


def _write(tensor: AcousticPerFileTensor, rows: list[tuple[int, int]]) -> None:
  files, segments = (
    np.array(column, dtype=np.uint8) for column in zip(*rows, strict=True)
  )
  embeddings = (10 * files + segments)[:, np.newaxis] * np.ones(EMB_DIM, np.float32)
  tensor.write_block(files, segments, embeddings.astype(np.float32))


def test_a_copy_holds_the_rows_of_its_file_from_every_block() -> None:
  tensor = AcousticPerFileTensor(_file_tensor, n_inputs=3)
  _write(tensor, [(2, 1), (2, 0), (0, 0)])
  _write(tensor, [(2, 2)])

  embeddings, masked = tensor.copy_file_slice(2, 3)

  assert embeddings[0, :, 0].tolist() == [20.0, 21.0, 22.0]
  assert not masked.any()


def test_the_rows_of_a_copied_file_are_dropped() -> None:
  tensor = AcousticPerFileTensor(_file_tensor, n_inputs=2)
  _write(tensor, [(0, 0), (0, 1), (1, 0)])
  held_by_two_files = tensor.memory_usage_mb

  tensor.copy_file_slice(0, 2)

  assert 0 < tensor.memory_usage_mb < held_by_two_files
  tensor.copy_file_slice(1, 1)
  assert tensor.memory_usage_mb == 0


def test_the_rows_of_a_file_copied_without_segments_are_dropped() -> None:
  tensor = AcousticPerFileTensor(_file_tensor, n_inputs=1)
  _write(tensor, [(0, 0), (0, 1)])

  tensor.copy_file_slice(0, 0)

  assert tensor.memory_usage_mb == 0


def test_rows_that_arrive_after_the_copy_of_their_file_are_not_kept() -> None:
  tensor = AcousticPerFileTensor(_file_tensor, n_inputs=2)

  embeddings, _ = tensor.copy_file_slice(0, 0)
  _write(tensor, [(0, 0), (0, 1)])

  assert embeddings.shape == (1, 0, EMB_DIM)
  assert tensor.memory_usage_mb == 0
