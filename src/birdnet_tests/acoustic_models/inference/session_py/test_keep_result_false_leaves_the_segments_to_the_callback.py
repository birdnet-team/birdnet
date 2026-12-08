"""A run with ``keep_result=False`` hands each file's segments to the callback only.

The files are a short and a long one, whose segments differ and share a batch
that starts with the short one's, one that is no audio and one without samples.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from birdnet_tests.fake_acoustic_backend import (
  fake_encode_session,
  fake_predict_session,
  write_marked_audio,
)
from birdnet_tests.helper import FileResultCollector, create_zero_len_wav

pytestmark = pytest.mark.no_tf

_LONG_SEGMENTS = 7
_SHORT_SEGMENTS = 2


def _files(tmp_path: Path) -> dict[str, Path]:
  broken = tmp_path / "broken.wav"
  broken.write_bytes(b"NOT_A_VALID_WAV_FILE")
  empty = tmp_path / "empty.wav"
  with empty.open("wb") as f:
    create_zero_len_wav(f)
  return {
    "broken": broken,
    "empty": empty,
    "short": write_marked_audio(
      tmp_path / "file_1.wav", _SHORT_SEGMENTS, first_marker=_LONG_SEGMENTS
    ),
    "long": write_marked_audio(tmp_path / "file_2.wav", _LONG_SEGMENTS),
  }


def _run(
  session: Callable[..., Any], tmp_path: Path, files: dict[str, Path], **options: object
) -> tuple[Any, dict[str, Any]]:
  collector: FileResultCollector[Any] = FileResultCollector()
  with session(
    tmp_path, n_workers=1, batch_size=3, on_file_complete=collector, **options
  ) as run:
    result = run.run([str(file) for file in files.values()])
  return result, collector.results


def _unprocessable(result: Any) -> list[str]:  # noqa: ANN401
  indices = result.unprocessable_inputs
  return list(result.inputs[indices() if callable(indices) else indices])


def _assert_names_the_files_without_segments(
  returned: Any,  # noqa: ANN401
  kept: Any,  # noqa: ANN401
  files: dict[str, Path],
  array: str,
) -> None:
  assert getattr(kept, array).shape[1] == _LONG_SEGMENTS
  assert getattr(returned, array).shape[:2] == (len(files), 0)
  np.testing.assert_array_equal(returned.inputs, kept.inputs)
  np.testing.assert_array_equal(returned.input_durations, kept.input_durations)
  assert _unprocessable(returned) == [str(files["broken"].absolute())]
  assert len(returned.to_structured_array()) == 0


@pytest.mark.parametrize("top_k", [5, None])
def test_the_callback_gets_the_predictions_of_a_run_that_keeps_them(
  tmp_path: Path, top_k: int | None
) -> None:
  files = _files(tmp_path)
  kept, expected = _run(fake_predict_session, tmp_path, files, top_k=top_k)
  returned, per_file = _run(
    fake_predict_session, tmp_path, files, top_k=top_k, keep_result=False
  )

  assert set(per_file) == set(expected) == set(kept.inputs)
  for path, result in per_file.items():
    for array in ("species_ids", "species_probs", "species_masked"):
      np.testing.assert_array_equal(
        getattr(result, array), getattr(expected[path], array), err_msg=array
      )
    assert _unprocessable(result) == _unprocessable(expected[path])
    pd.testing.assert_frame_equal(result.to_dataframe(), expected[path].to_dataframe())

  assert sum(len(result.to_dataframe()) for result in per_file.values()) == len(
    kept.to_dataframe()
  )
  _assert_names_the_files_without_segments(returned, kept, files, "species_probs")


def test_the_callback_gets_the_embeddings_of_a_run_that_keeps_them(
  tmp_path: Path,
) -> None:
  files = _files(tmp_path)
  kept, expected = _run(fake_encode_session, tmp_path, files)
  returned, per_file = _run(fake_encode_session, tmp_path, files, keep_result=False)

  assert set(per_file) == set(expected) == set(kept.inputs)
  for path, result in per_file.items():
    for array in ("embeddings", "embeddings_masked"):
      np.testing.assert_array_equal(
        getattr(result, array), getattr(expected[path], array), err_msg=array
      )
    assert _unprocessable(result) == _unprocessable(expected[path])

  long = per_file[str(files["long"].absolute())]
  assert long.embeddings.shape[:2] == (1, _LONG_SEGMENTS)
  assert not long.embeddings_masked.any()
  _assert_names_the_files_without_segments(returned, kept, files, "embeddings")
