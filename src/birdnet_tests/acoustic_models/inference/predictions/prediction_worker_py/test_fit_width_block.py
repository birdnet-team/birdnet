"""The block a worker builds; a session builds it in a child process."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from birdnet.acoustic.inference.core.prediction.prediction_worker import (
  PredictionWorker,
)

pytestmark = pytest.mark.no_tf

_N_SPECIES = 6
_THRESHOLD = 0.5
_SCORES = np.array(
  [
    [0.1, 0.9, 0.2, 0.3, 0.7, 0.0],
    [0.8, 0.1, 0.6, 0.2, 0.3, 0.9],
    [0.1, 0.2, 0.3, 0.2, 0.1, 0.0],
  ],
  dtype=np.float32,
)


def _block(threshold: float, fit_width: bool) -> tuple[np.ndarray, ...]:
  stub = SimpleNamespace(
    _species_dtype=None,
    _apply_sigmoid=False,
    _apply_softmax=False,
    _thresholds=np.full((1, _N_SPECIES), threshold, dtype=np.float32),
    _blacklist=np.zeros((1, _N_SPECIES), dtype=bool),
    _top_k=_N_SPECIES,
    _fit_width=fit_width,
    _batch_idx_cache={},
  )
  stub._get_batch_idx = MethodType(PredictionWorker._get_batch_idx, stub)
  indices = np.arange(_SCORES.shape[0], dtype=np.uint8)
  block = PredictionWorker._get_block(stub, indices, indices, _SCORES)  # type: ignore[arg-type]
  return block[2:]


def test_a_block_is_as_wide_as_its_row_with_the_most_passing_species() -> None:
  species, scores, masked = _block(_THRESHOLD, fit_width=True)

  np.testing.assert_array_equal(
    masked, [[False, False, True], [False, False, False], [True, True, True]]
  )
  passing = [
    {int(s): float(v) for s, v, m in zip(*row, strict=True) if not m}
    for row in zip(species, scores, masked, strict=True)
  ]
  assert passing == [
    {1: pytest.approx(0.9), 4: pytest.approx(0.7)},
    {0: pytest.approx(0.8), 2: pytest.approx(0.6), 5: pytest.approx(0.9)},
    {},
  ]
  assert not species[masked].any()
  assert not scores[masked].any()

  fixed_species, _, fixed_masked = _block(_THRESHOLD, fit_width=False)
  np.testing.assert_array_equal(species[~masked], fixed_species[~fixed_masked])


def test_a_block_with_no_masked_entry_keeps_every_class() -> None:
  species, scores, masked = _block(-np.inf, fit_width=True)

  assert not masked.any()
  np.testing.assert_array_equal(np.sort(species, axis=1), [np.arange(_N_SPECIES)] * 3)
  np.testing.assert_array_equal(np.take_along_axis(_SCORES, species, axis=1), scores)


def test_a_block_of_a_fixed_width_keeps_its_masked_scores() -> None:
  species, scores, masked = _block(_THRESHOLD, fit_width=False)

  assert masked.shape == (3, _N_SPECIES)
  assert masked.sum() == 13
  np.testing.assert_array_equal(np.take_along_axis(_SCORES, species, axis=1), scores)
