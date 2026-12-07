"""Issue #192: slowed-down runs and file lengths.

Rounded once, the hop in the file added up to one segment more than the
sped-up time axis for some speeds and sample rates (1/7 at 48 kHz), and the
run stopped without a result. File lengths were stored as float16 below
2048 s, which rounds them to 0.5 s from 512 s on and clipped the end of the
last segment. The cuts themselves are pinned in
``producer_py/test_get_segments_with_overlap_samples.py``.
"""

from pathlib import Path

import numpy as np
import pytest

from birdnet_tests.fake_acoustic_backend import fake_predict_session

pytestmark = pytest.mark.no_tf

_SR = 48_000


def test_slow_down_by_7_at_48_khz_returns_every_segment(tmp_path: Path) -> None:
  audio = np.zeros(15 * _SR, dtype=np.float32)

  with fake_predict_session(
    tmp_path, n_workers=1, speed=1 / 7, default_confidence_threshold=-np.inf
  ) as session:
    result = session.run_arrays((audio, _SR))

  assert result.species_probs.shape[1] == 35
  assert not result.species_masked.any()


def test_last_segment_ends_at_the_file_length(tmp_path: Path) -> None:
  audio = np.zeros(round(600.2 * _SR), dtype=np.float32)

  with fake_predict_session(
    tmp_path, n_workers=1, top_k=1, default_confidence_threshold=-np.inf
  ) as session:
    result = session.run_arrays((audio, _SR))
  structured = result.to_structured_array()

  assert result.input_durations[0] == pytest.approx(600.2, abs=1e-3)
  assert structured["start_time"][-1] == pytest.approx(600.0)
  assert structured["end_time"][-1] == pytest.approx(600.2, abs=1e-3)
