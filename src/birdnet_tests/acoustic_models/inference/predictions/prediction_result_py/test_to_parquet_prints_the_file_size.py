"""The last line `to_parquet` prints gives the size of the file in MiB."""

import re
from pathlib import Path

import pytest

from birdnet_tests.acoustic_models.inference.predictions.prediction_result_py.test_prediction_to_structured_array import (  # noqa: E501
  create_file_prediction_result,
)

pytestmark = pytest.mark.no_tf


def test_the_last_line_gives_the_file_size_in_mib(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  result = create_file_prediction_result(
    n_files=2, duration_s=12, top_k=3, segment_duration_s=3.0, overlap_duration_s=0.0
  )
  out = tmp_path / "predictions.parquet"

  result.to_parquet(out)

  last = capsys.readouterr().out.splitlines()[-1]
  size = out.stat().st_size / 1024**2
  assert last.startswith(f"Parquet file: {size:.1f} MiB (compression: ")
  assert re.fullmatch(r"Parquet file: \d+\.\d MiB \(compression: \d+\.\dx\)", last)
