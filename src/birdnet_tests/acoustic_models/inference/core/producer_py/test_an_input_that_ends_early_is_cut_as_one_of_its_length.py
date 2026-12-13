"""An input with fewer samples than announced is cut as one of the length it has.

libsndfile takes the length of an MP3 without a Xing header from the file size,
tags included, so a file can announce more samples than it decodes to. A window
across the real end then reads fewer samples than it spans, and one past it
reads none.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import soundfile

from birdnet.acoustic.inference.core.producer import (
  get_file_segments_with_overlap,
  get_segments_with_overlap,
)
from birdnet.utils.segments import get_hop_samples, get_n_segments
from birdnet_tests.helper import MP3_FRAME_SAMPLES, bare_producer, write_mp3

pytestmark = pytest.mark.no_tf

_SR = 8_000
_SEGMENT_S = 3.0
_SEGMENT = 24_000
# Five segments, and five and a part of the sixth.
_REAL_LENGTHS = [5 * _SEGMENT, 5 * _SEGMENT + 9_792]

# 6.24 s of audio that a tag of 96 KiB lets the file announce as 10.3 s: with
# 3 s segments the fourth starts past the real end.
_MP3_FRAMES = 260
_MP3_TAG_BYTES = 96 * 1024


class _Reader:
  """Reads the windows of an array as a file that ends there does."""

  def __init__(self, audio: np.ndarray) -> None:
    self._audio = audio
    self.starts: list[int] = []

  def __call__(self, start: int, end: int) -> np.ndarray:
    self.starts.append(start)
    return self._audio[start:end].copy()


def _audio(n_samples: int) -> np.ndarray:
  return np.random.default_rng(0).standard_normal(n_samples).astype(np.float32)


def _cut(
  n_announced: int,
  audio: np.ndarray,
  overlap_s: float,
  speed: float = 1.0,
  target_sr: int = _SR,
) -> tuple[list[np.ndarray], list[int]]:
  reader = _Reader(audio)
  segments = list(
    get_segments_with_overlap(
      n_announced, _SR, reader, _SEGMENT_S, overlap_s, speed, target_sr
    )
  )
  return segments, reader.starts


@pytest.mark.parametrize("n_real", _REAL_LENGTHS)
@pytest.mark.parametrize("n_extra", [1, 18_924, 5 * _SEGMENT])
@pytest.mark.parametrize(
  ("overlap_s", "target_sr"),
  [(0.0, _SR), (1.0, _SR), (2.9, _SR), (0.0, 48_000), (2.0, 48_000)],
)
def test_the_segments_are_those_of_the_real_length(
  n_real: int, n_extra: int, overlap_s: float, target_sr: int
) -> None:
  audio = _audio(n_real)
  expected, _ = _cut(n_real, audio, overlap_s, target_sr=target_sr)

  segments, _ = _cut(n_real + n_extra, audio, overlap_s, target_sr=target_sr)

  assert len(segments) == len(expected) > 0
  for segment, expected_segment in zip(segments, expected, strict=True):
    np.testing.assert_array_equal(segment, expected_segment)


@pytest.mark.parametrize("n_real", _REAL_LENGTHS)
@pytest.mark.parametrize("speed", [0.5, 1.5, 2.0])
@pytest.mark.parametrize("overlap_s", [0.0, 2.0])
def test_at_another_speed_the_segments_have_the_lengths_of_the_real_length(
  n_real: int, speed: float, overlap_s: float
) -> None:
  """Lengths only: a window's end is rounded from the length, so a sample can differ."""
  audio = _audio(n_real)
  expected, _ = _cut(n_real, audio, overlap_s, speed)

  segments, _ = _cut(n_real + 3 * _SEGMENT, audio, overlap_s, speed)

  assert [len(s) for s in segments] == [len(s) for s in expected]
  assert len(segments) > 0


def test_no_window_past_the_real_end_is_read() -> None:
  """A file reader would seek there, which a file can refuse."""
  n_real = 5 * _SEGMENT + 9_792

  _, starts = _cut(n_real + 5 * _SEGMENT, _audio(n_real), overlap_s=0.0)

  assert starts == [index * _SEGMENT for index in range(6)]


def _reported_ends(
  n_announced: int, n_real: int, overlap_s: float, speed: float
) -> list[int]:
  reported: list[int] = []
  for _ in get_segments_with_overlap(
    n_announced,
    _SR,
    _Reader(_audio(n_real)),
    _SEGMENT_S,
    overlap_s,
    speed,
    _SR,
    on_early_end=reported.append,
  ):
    pass
  return reported


@pytest.mark.parametrize("n_real", _REAL_LENGTHS)
@pytest.mark.parametrize("n_extra", [1, 18_924, 5 * _SEGMENT])
@pytest.mark.parametrize("overlap_s", [0.0, 2.9])
@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0])
def test_the_real_length_is_reported(
  n_real: int, n_extra: int, overlap_s: float, speed: float
) -> None:
  reported = _reported_ends(n_real + n_extra, n_real, overlap_s, speed)

  assert set(reported) == {n_real}


def test_an_input_without_samples_is_reported_as_empty() -> None:
  assert _reported_ends(5 * _SEGMENT, 0, overlap_s=0.0, speed=1.0) == [0]


@pytest.mark.parametrize("overlap_s", [0.0, 2.9])
@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0])
def test_an_input_of_its_announced_length_reports_no_end(
  overlap_s: float, speed: float
) -> None:
  n_real = _REAL_LENGTHS[1]

  assert _reported_ends(n_real, n_real, overlap_s, speed) == []


def _cut_at_1_hz(n_announced: int, n_real: int, speed: float) -> list[int]:
  """The segment lengths at 1 Hz, where a rounded window is a sample wide."""
  reader = _Reader(np.ones(n_real, dtype=np.float32))
  segments = get_segments_with_overlap(
    n_announced, 1, reader, _SEGMENT_S, 0.0, speed, 1
  )
  return [len(segment) for segment in segments]


def test_a_window_without_samples_ends_the_input_at_half_speed() -> None:
  """Its length rounds to one sample there, which nothing can be resampled to.

  The same audio at its real length gets one more segment, of a single sample:
  its last window is moved back into the file.
  """
  assert _cut_at_1_hz(n_announced=10, n_real=2, speed=0.5) == [3]


def test_a_window_that_rounds_to_no_sample_ends_the_input_at_triple_speed() -> None:
  """One sample is read, a third of a sample at that speed."""
  assert _cut_at_1_hz(n_announced=30, n_real=10, speed=3.0) == [3]
  assert _cut_at_1_hz(n_announced=10, n_real=10, speed=3.0) == [3]


def _mp3s(tmp_path: Path) -> tuple[Path, Path]:
  """The same frames with a tag and without; only the first announces too much."""
  tagged = write_mp3(tmp_path / "tagged.mp3", _MP3_FRAMES, tag_bytes=_MP3_TAG_BYTES)
  plain = write_mp3(tmp_path / "plain.mp3", _MP3_FRAMES)
  n_real = _MP3_FRAMES * MP3_FRAME_SAMPLES
  # Read, not taken from the header: these are what the tests rest on.
  assert len(soundfile.read(tagged)[0]) == len(soundfile.read(plain)[0]) == n_real
  assert soundfile.info(plain).frames == n_real
  assert soundfile.info(tagged).frames > n_real
  return tagged, plain


def _file_segments(path: Path, overlap_s: float) -> list[np.ndarray]:
  info = soundfile.info(path)
  return list(
    get_file_segments_with_overlap(
      path,
      info.frames,
      info.samplerate,
      segment_duration_s=_SEGMENT_S,
      overlap_duration_s=overlap_s,
      speed=1.0,
      target_sample_rate=info.samplerate,
    )
  )


@pytest.mark.parametrize("overlap_s", [0.0, 2.0])
def test_an_mp3_with_a_tag_is_cut_as_the_same_frames_without_it(
  tmp_path: Path, overlap_s: float
) -> None:
  tagged, plain = _mp3s(tmp_path)
  info = soundfile.info(tagged)
  n_announced_segments = get_n_segments(
    info.frames, get_hop_samples(_SEGMENT_S, overlap_s, info.samplerate), 1.0
  )

  segments = _file_segments(tagged, overlap_s)

  expected = _file_segments(plain, overlap_s)
  # A segment starts past the real end, the case that reads no samples.
  assert 0 < len(expected) < n_announced_segments
  assert len(segments) == len(expected)
  for segment, expected_segment in zip(segments, expected, strict=True):
    np.testing.assert_array_equal(segment, expected_segment)


def test_the_log_names_a_file_with_fewer_segments_than_announced(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  tagged, _ = _mp3s(tmp_path)
  producer = bare_producer(monkeypatch, max_supported_segment_index=100)

  with caplog.at_level(logging.WARNING):
    segments = list(producer.get_segments_from_input(3, tagged))

  assert [index for index, _ in segments] == [0, 1, 2]
  assert all(len(segment) == 3 * 48_000 for _, segment in segments)
  assert producer._unprocessable_inputs == set()
  assert not producer._cancel_event.is_set()
  (record,) = caplog.records
  assert f"File #3 '{tagged.absolute()}' holds less audio" in record.getMessage()
  assert "ended after 3 of 4 segments" in record.getMessage()


def test_the_log_is_silent_about_a_file_of_its_announced_length(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  _, plain = _mp3s(tmp_path)
  producer = bare_producer(monkeypatch, max_supported_segment_index=100)

  with caplog.at_level(logging.WARNING):
    segments = list(producer.get_segments_from_input(3, plain))

  assert [index for index, _ in segments] == [0, 1, 2]
  assert caplog.records == []


def test_the_producer_keeps_the_duration_a_file_decoded_to(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  tagged, plain = _mp3s(tmp_path)
  decoded_s = soundfile.info(plain).duration
  assert soundfile.info(tagged).duration > decoded_s
  producer = bare_producer(monkeypatch, max_supported_segment_index=100)

  for _ in producer.get_segments_from_input(3, tagged):
    pass

  # The completion marker of the file carries the first, the report of the
  # producer the second.
  assert producer._current_input_duration_s == decoded_s
  assert producer._decoded_durations == {3: decoded_s}


def test_the_producer_keeps_no_duration_for_a_file_of_its_announced_length(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _, plain = _mp3s(tmp_path)
  producer = bare_producer(monkeypatch, max_supported_segment_index=100)

  for _ in producer.get_segments_from_input(3, plain):
    pass

  assert producer._current_input_duration_s == soundfile.info(plain).duration
  assert producer._decoded_durations == {}
