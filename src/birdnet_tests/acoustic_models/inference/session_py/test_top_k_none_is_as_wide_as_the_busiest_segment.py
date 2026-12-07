"""Without a ``top_k`` the result holds each segment's species above the threshold.

The arrays are as wide as the segment with the most of them, not as wide as the
species list. The reference is the same run with ``top_k`` set to the number
of species, which takes the fixed-width path and masks what is below the
threshold.

The stub's scores are one ramp per segment, shifted by the segment's marker,
and ``_THRESHOLD`` lies between the scores species 16 gets in the second and in
the third segment: 15 species pass in the first two segments of a file and 16
from the third on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from birdnet.acoustic.inference.core.prediction.prediction_result import (
  AcousticFilePredictionResult,
)
from birdnet_tests.fake_acoustic_backend import (
  FakeAcousticBackend,
  fake_predict_session,
  write_marked_audio,
)
from birdnet_tests.helper import FileResultCollector

pytestmark = pytest.mark.no_tf

_THRESHOLD = 0.6268
_SEGMENTS = {"long.wav": 4, "short.wav": 2}
_PASSING = {"long.wav": [15, 15, 16, 16], "short.wav": [15, 15]}


def _files(tmp_path: Path) -> list[str]:
  return [str(write_marked_audio(tmp_path / name, n)) for name, n in _SEGMENTS.items()]


def _run(
  tmp_path: Path,
  top_k: int | None,
  threshold: float = _THRESHOLD,
  **kwargs: object,
) -> AcousticFilePredictionResult:
  with fake_predict_session(
    tmp_path, top_k=top_k, default_confidence_threshold=threshold, **kwargs
  ) as session:
    return session.run(_files(tmp_path))


def test_each_segment_holds_its_passing_species_first_and_in_their_order(
  tmp_path: Path,
) -> None:
  reference = _run(tmp_path, FakeAcousticBackend.n_species_out)
  passing = (~reference.species_masked).sum(axis=2)
  assert [passing[i, :n].tolist() for i, n in enumerate(_SEGMENTS.values())] == list(
    _PASSING.values()
  )

  result = _run(tmp_path, None)

  assert result.species_ids.shape == (2, 4, 16)
  for input_idx, n_segments in enumerate(_SEGMENTS.values()):
    for segment_idx in range(n_segments):
      n = passing[input_idx, segment_idx]
      kept = ~reference.species_masked[input_idx, segment_idx]
      where = f"input {input_idx}, segment {segment_idx}"
      np.testing.assert_array_equal(
        result.species_ids[input_idx, segment_idx, :n],
        reference.species_ids[input_idx, segment_idx][kept],
        err_msg=where,
      )
      np.testing.assert_array_equal(
        result.species_probs[input_idx, segment_idx, :n],
        reference.species_probs[input_idx, segment_idx][kept],
        err_msg=where,
      )
      assert not result.species_masked[input_idx, segment_idx, :n].any(), where
      assert result.species_masked[input_idx, segment_idx, n:].all(), where
      assert not result.species_ids[input_idx, segment_idx, n:].any(), where
      assert not result.species_probs[input_idx, segment_idx, n:].any(), where
  assert result.species_masked[1, 2:].all()
  np.testing.assert_array_equal(
    result.to_structured_array(), reference.to_structured_array()
  )


def test_a_batch_does_not_change_what_a_segment_holds(tmp_path: Path) -> None:
  one_by_one = _run(tmp_path, None, n_workers=1)
  batched = _run(tmp_path, None, n_workers=1, batch_size=4)

  np.testing.assert_array_equal(batched.species_masked, one_by_one.species_masked)
  for input_idx, n_segments in enumerate(_SEGMENTS.values()):
    for name in ("species_ids", "species_probs"):
      np.testing.assert_array_equal(
        getattr(batched, name)[input_idx, :n_segments],
        getattr(one_by_one, name)[input_idx, :n_segments],
        err_msg=f"{name}, input {input_idx}",
      )


def test_a_run_without_a_passing_species_is_one_masked_column_wide(
  tmp_path: Path,
) -> None:
  result = _run(tmp_path, None, threshold=0.99)

  assert result.species_ids.shape == (2, 4, 1)
  assert result.species_masked.all()
  assert len(result.to_structured_array()) == 0


def test_a_file_result_is_as_wide_as_that_file_needs(tmp_path: Path) -> None:
  collector: FileResultCollector[AcousticFilePredictionResult] = FileResultCollector()

  aggregate = _run(tmp_path, None, on_file_complete=collector)

  assert len(collector.results) == len(_SEGMENTS)
  for input_idx, key in enumerate(aggregate.inputs):
    name = Path(key).name
    per_file = collector.results[key]
    width = max(_PASSING[name])
    assert per_file.species_ids.shape == (1, _SEGMENTS[name], width), name
    for array in ("species_ids", "species_probs", "species_masked"):
      np.testing.assert_array_equal(
        getattr(per_file, array)[0],
        getattr(aggregate, array)[input_idx, : _SEGMENTS[name], :width],
        err_msg=f"{array}, {name}",
      )
