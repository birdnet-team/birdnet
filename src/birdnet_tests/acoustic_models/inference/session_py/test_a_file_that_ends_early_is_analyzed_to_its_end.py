"""A file with less audio than it announces is analyzed up to where it ends.

The input analyzer counts the segments of a file from its announced length, so
such a file sends fewer segments through the pipeline than the run was told to
expect. The run must still complete, with the file's real segments and those of
the other files.
"""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile

from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats
from birdnet_tests.fake_acoustic_backend import (
  fake_encode_session,
  fake_predict_session,
  write_marked_audio,
)
from birdnet_tests.helper import (
  MP3_FRAME_SAMPLES,
  FileResultCollector,
  run_session_in_thread,
  write_mp3,
)

pytestmark = pytest.mark.no_tf

# 6.24 s of audio that a tag of 96 KiB lets the file announce as 10.3 s.
_MP3_FRAMES = 260
_MP3_TAG_BYTES = 96 * 1024
_SEGMENT = 3 * 48_000
_REAL_SEGMENTS = ceil(_MP3_FRAMES * MP3_FRAME_SAMPLES / _SEGMENT)
_ANNOUNCED_SEGMENTS = _REAL_SEGMENTS + 1
_OTHER_SEGMENTS = 2
_DEADLINE_S = 90.0
# As a result holds them, in float32.
_REAL_S = float(np.float32(_MP3_FRAMES * MP3_FRAME_SAMPLES / 48_000))
_OTHER_S = 3.0 * _OTHER_SEGMENTS


def _files(tmp_path: Path) -> dict[str, Path]:
  tagged = write_mp3(tmp_path / "tagged.mp3", _MP3_FRAMES, tag_bytes=_MP3_TAG_BYTES)
  assert ceil(soundfile.info(tagged).frames / _SEGMENT) == _ANNOUNCED_SEGMENTS
  assert len(soundfile.read(tagged)[0]) == _MP3_FRAMES * MP3_FRAME_SAMPLES
  return {
    "tagged": tagged,
    "plain": write_mp3(tmp_path / "plain.mp3", _MP3_FRAMES),
    "other": write_marked_audio(tmp_path / "other.wav", _OTHER_SEGMENTS),
  }


def _n_segments(masked: np.ndarray) -> int:
  return int((~masked).any(axis=-1).sum())


@pytest.mark.parametrize("keep_result", [True, False])
def test_the_embeddings_are_those_of_the_same_file_at_its_real_length(
  tmp_path: Path, keep_result: bool
) -> None:
  files = _files(tmp_path)
  collector: FileResultCollector[Any] = FileResultCollector()

  with fake_encode_session(
    tmp_path, n_workers=1, on_file_complete=collector, keep_result=keep_result
  ) as session:
    result = session.run([str(path) for path in files.values()])

  assert len(result.unprocessable_inputs()) == 0
  per_file = {
    name: collector.results[str(path.absolute())] for name, path in files.items()
  }
  assert per_file["tagged"].embeddings.shape[:2] == (1, _REAL_SEGMENTS)
  assert not per_file["tagged"].embeddings_masked.any()
  np.testing.assert_array_equal(
    per_file["tagged"].embeddings, per_file["plain"].embeddings
  )
  assert per_file["other"].embeddings.shape[:2] == (1, _OTHER_SEGMENTS)
  assert per_file["tagged"].input_durations.tolist() == [_REAL_S]
  assert per_file["plain"].input_durations.tolist() == [_REAL_S]
  if keep_result:
    rows = {str(path): row for row, path in enumerate(result.inputs)}
    for name, n_segments in (
      ("tagged", _REAL_SEGMENTS),
      ("plain", _REAL_SEGMENTS),
      ("other", _OTHER_SEGMENTS),
    ):
      row = rows[str(files[name].absolute())]
      assert _n_segments(result.embeddings_masked[row]) == n_segments, name
    durations = {
      name: result.input_durations[rows[str(path.absolute())]]
      for name, path in files.items()
    }
    assert durations == {"tagged": _REAL_S, "plain": _REAL_S, "other": _OTHER_S}


@pytest.mark.parametrize("overlap_s", [0.0, 2.0])
def test_the_segments_end_where_the_audio_does(
  tmp_path: Path, overlap_s: float
) -> None:
  files = _files(tmp_path)
  collector: FileResultCollector[Any] = FileResultCollector()

  with fake_predict_session(
    tmp_path,
    n_workers=1,
    top_k=1,
    default_confidence_threshold=None,
    overlap_duration_s=overlap_s,
    on_file_complete=collector,
  ) as session:
    result = session.run([str(files["tagged"]), str(files["plain"])])

  rows = result.to_structured_array()
  times = {}
  for name in ("tagged", "plain"):
    path = str(files[name].absolute())
    of_file = rows[rows["input"] == path]
    times[name] = (of_file["start_time"].tolist(), of_file["end_time"].tolist())
    per_file = collector.results[path].to_structured_array()
    assert per_file["end_time"].tolist() == times[name][1], name
  starts, ends = times["tagged"]
  assert times["plain"] == (starts, ends)
  assert len(starts) == ceil(_REAL_S / (3.0 - overlap_s))
  # The file announces 10.3 s, so nothing but its decoded length clips these.
  assert ends[-1] == _REAL_S
  assert max(ends) == _REAL_S


def test_a_run_with_progress_closes_with_the_segments_it_got(tmp_path: Path) -> None:
  files = _files(tmp_path)
  seen: list[AcousticProgressStats] = []

  outcome = run_session_in_thread(
    lambda: fake_predict_session(
      tmp_path,
      n_workers=1,
      top_k=None,
      show_stats="progress",
      progress_callback=seen.append,
    ),
    [str(files["tagged"]), str(files["other"])],
    lambda session: None,
    _DEADLINE_S,
  )

  assert outcome["finished"], f"the run did not finish within {_DEADLINE_S:.0f} s"
  assert "error" not in outcome, f"the run failed: {outcome['error']!r}"
  result = outcome["result"]
  assert result.get_unprocessed_files() == set()
  rows = {str(path): row for row, path in enumerate(result.inputs)}
  tagged_row = rows[str(files["tagged"].absolute())]
  assert _n_segments(result.species_masked[tagged_row]) == _REAL_SEGMENTS
  assert seen[-1].finished
  assert seen[-1].processed_segments == _REAL_SEGMENTS + _OTHER_SEGMENTS
  # The total is counted from the announced length, so the run closes below it.
  assert seen[-1].total_segments == _ANNOUNCED_SEGMENTS + _OTHER_SEGMENTS
  assert 0 < seen[-1].progress_pct < 100
