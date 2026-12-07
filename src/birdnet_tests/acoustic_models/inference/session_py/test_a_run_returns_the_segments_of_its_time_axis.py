"""A run returns the segments of its time axis, whatever its hop is in samples.

The input analyzer counts an input's segments and the producer cuts them. A hop
of 1.5 s is 16537.5 samples at 11025 Hz, and ``3 - 2.7`` is no exact float: a
producer one segment ahead ends a file with a segment that starts where the
file ends, or sends an index its ring cannot hold; an analyzer one segment
ahead leaves a masked segment and a run that closes at 99.5 %.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats
from birdnet_tests.fake_acoustic_backend import (
  DEFAULT_EMB_DIM,
  fake_encode_session,
  fake_predict_session,
)

pytestmark = pytest.mark.no_tf

_SR = 11_025
_OVERLAP_S = 1.5
_MINUTE = np.zeros(60 * _SR, dtype=np.float32)


def test_a_hop_between_two_samples_adds_no_segment_at_the_end(tmp_path: Path) -> None:
  with fake_predict_session(
    tmp_path,
    n_workers=1,
    top_k=1,
    default_confidence_threshold=-np.inf,
    overlap_duration_s=_OVERLAP_S,
  ) as session:
    result = session.run_arrays((_MINUTE, _SR))
  rows = result.to_structured_array()

  assert result.species_probs.shape == (1, 40, 1)
  assert not result.species_masked.any()
  assert (rows["start_time"][-1], rows["end_time"][-1]) == (58.5, 60.0)


def test_every_segment_ends_after_it_starts(tmp_path: Path) -> None:
  # 59.998 s: stepped by 16537 whole samples, segment 40 starts at 59.997 s
  # and is reported at 60.0 s.
  audio = np.zeros(661_481, dtype=np.float32)

  with fake_predict_session(
    tmp_path,
    n_workers=1,
    top_k=1,
    default_confidence_threshold=-np.inf,
    overlap_duration_s=_OVERLAP_S,
  ) as session:
    result = session.run_arrays((audio, _SR))
  rows = result.to_structured_array()

  assert len(rows) == 40
  assert (rows["start_time"] < rows["end_time"]).all()


def test_a_file_is_counted_like_an_array(tmp_path: Path) -> None:
  path = tmp_path / "minute.wav"
  sf.write(path, _MINUTE, _SR)
  updates: list[AcousticProgressStats] = []

  with fake_predict_session(
    tmp_path,
    n_workers=1,
    top_k=1,
    default_confidence_threshold=-np.inf,
    overlap_duration_s=_OVERLAP_S,
    show_stats="progress",
    progress_callback=updates.append,
  ) as session:
    result = session.run(path)

  assert result.species_probs.shape == (1, 40, 1)
  assert not result.species_masked.any()
  # The analyzer's count, which the producer's rows above do not show.
  assert updates[-1].total_segments == 40
  assert updates[-1].processed_segments == 40


def test_a_hop_no_float_holds_adds_no_segment_at_the_end(tmp_path: Path) -> None:
  # 1.999 s are 88155.9 samples at 44.1 kHz. Segment 45 belongs at 3967015.5 and
  # starts where 3967016 samples end; a hop held as a float puts it a sample
  # before the end.
  audio = np.zeros(3_967_016, dtype=np.float32)

  with fake_predict_session(
    tmp_path,
    n_workers=1,
    top_k=1,
    default_confidence_threshold=-np.inf,
    overlap_duration_s=1.001,
  ) as session:
    result = session.run_arrays((audio, 44_100))

  assert result.species_probs.shape == (1, 45, 1)
  assert not result.species_masked.any()


def test_inputs_at_two_rates_get_the_same_segments(tmp_path: Path) -> None:
  at_48_khz = np.zeros(60 * 48_000, dtype=np.float32)

  with fake_predict_session(
    tmp_path,
    n_workers=1,
    top_k=1,
    default_confidence_threshold=-np.inf,
    overlap_duration_s=_OVERLAP_S,
  ) as session:
    result = session.run_arrays([(_MINUTE, _SR), (at_48_khz, 48_000)])

  assert result.species_probs.shape == (2, 40, 1)
  assert not result.species_masked.any()


def test_embeddings_have_one_row_per_segment(tmp_path: Path) -> None:
  with fake_encode_session(
    tmp_path, n_workers=1, overlap_duration_s=_OVERLAP_S
  ) as session:
    result = session.run_arrays((_MINUTE, _SR))

  assert result.embeddings.shape == (1, 40, DEFAULT_EMB_DIM)
  assert not result.embeddings_masked.any()


def test_an_overlap_without_an_exact_float_hop_leaves_no_empty_segment(
  tmp_path: Path,
) -> None:
  audio = np.zeros(60 * 48_000, dtype=np.float32)

  with fake_predict_session(
    tmp_path,
    n_workers=1,
    top_k=1,
    default_confidence_threshold=-np.inf,
    overlap_duration_s=2.7,
  ) as session:
    result = session.run_arrays((audio, 48_000))

  assert result.species_probs.shape == (1, 200, 1)
  assert not result.species_masked.any()


def test_sped_up_audio_gets_no_segment_at_its_end(tmp_path: Path) -> None:
  # 6615 samples at double speed are 3307.5, the place of segment 1 at this hop.
  audio = np.zeros(6_615, dtype=np.float32)

  with fake_predict_session(
    tmp_path,
    n_workers=1,
    top_k=1,
    default_confidence_threshold=-np.inf,
    overlap_duration_s=2.7,
    speed=2.0,
  ) as session:
    result = session.run_arrays((audio, _SR))

  assert result.species_probs.shape == (1, 1, 1)
  assert not result.species_masked.any()


def test_an_input_counted_at_the_last_index_its_ring_holds_runs(tmp_path: Path) -> None:
  # Six minutes reserve 240 segments, so the ring's indices are uint8 and 254
  # is the last it holds: an input of 255 segments fits, a 256th cancels the run.
  audio = np.zeros(4_216_936, dtype=np.float32)

  with fake_predict_session(
    tmp_path,
    n_workers=1,
    top_k=1,
    default_confidence_threshold=-np.inf,
    overlap_duration_s=_OVERLAP_S,
    max_audio_duration_min=6,
  ) as session:
    result = session.run_arrays((audio, _SR))

  assert result.species_probs.shape == (1, 255, 1)
  assert not result.species_masked.any()


@pytest.mark.parametrize(
  ("sample_rate", "overlap_s", "n_segments"),
  [(_SR, _OVERLAP_S, 40), (48_000, 2.7, 200)],
)
def test_a_run_closes_with_every_announced_segment_processed(
  tmp_path: Path, sample_rate: int, overlap_s: float, n_segments: int
) -> None:
  updates: list[AcousticProgressStats] = []
  audio = np.zeros(60 * sample_rate, dtype=np.float32)

  with fake_predict_session(
    tmp_path,
    n_workers=1,
    top_k=1,
    overlap_duration_s=overlap_s,
    show_stats="progress",
    progress_callback=updates.append,
  ) as session:
    session.run_arrays((audio, sample_rate))

  assert updates[-1].finished
  assert updates[-1].total_segments == n_segments
  assert updates[-1].processed_segments == n_segments
  assert updates[-1].progress_pct == 100.0
