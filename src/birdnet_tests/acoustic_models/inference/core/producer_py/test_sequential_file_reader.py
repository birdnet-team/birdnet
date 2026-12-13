"""`SequentialFileReader` yields what reading each window separately yields."""

from pathlib import Path

import numpy as np
import pytest
import soundfile

from birdnet.acoustic.inference.core.producer import (
  ContinuousSoundFile,
  SequentialFileReader,
  get_segments_with_overlap_samples,
)
from birdnet.utils.segments import duration_as_samples, get_hop_samples
from birdnet_tests.helper import decode_once
from birdnet_tests.test_files import AUDIO_FORMATS_DIR

pytestmark = pytest.mark.no_tf

LOSSLESS = ["soundscape.wav", "soundscape_stereo.wav", "soundscape.flac"]
# 8 kbit/s at 16 kHz: frames of 36 bytes, which build on many frames before them.
SMALL_FRAMES_MP3 = "soundscape_8kbps.mp3"


def _read_window(path: Path, start: int, end: int) -> np.ndarray:
  audio, _ = soundfile.read(path, start=start, stop=end, dtype="float32")
  return audio if audio.ndim == 1 else audio.mean(axis=1, dtype=np.float32)


def _windows(n_frames: int, sr: int, overlap_s: float, speed: float) -> list:
  return list(
    get_segments_with_overlap_samples(
      n_frames,
      segment_samples=duration_as_samples(3.0, sr),
      hop_samples=get_hop_samples(3.0, overlap_s, sr),
      speed=speed,
    )
  )


def _sampled(windows: list) -> list:
  # Forty overlapping advances, then the forward jump to the file's last two.
  if len(windows) <= 42:
    return windows
  return windows[:40] + windows[-2:]


@pytest.mark.parametrize("filename", LOSSLESS)
@pytest.mark.parametrize(
  ("overlap_s", "speed"), [(0.0, 1.0), (1.5, 1.0), (2.9, 1.0), (0.0, 0.5), (1.0, 2.0)]
)
def test_windows_match_separate_reads(
  filename: str, overlap_s: float, speed: float
) -> None:
  path = AUDIO_FORMATS_DIR / filename
  info = soundfile.info(path)
  windows = _windows(info.frames, info.samplerate, overlap_s, speed)

  with soundfile.SoundFile(path) as audio_file:
    reader = SequentialFileReader(audio_file)
    for start, end, _ in _sampled(windows):
      expected = _read_window(path, start, end)
      np.testing.assert_array_equal(reader(start, end), expected)


def test_backward_jump_seeks() -> None:
  path = AUDIO_FORMATS_DIR / "soundscape.wav"
  with soundfile.SoundFile(path) as audio_file:
    reader = SequentialFileReader(audio_file)
    reader(48_000, 96_000)
    np.testing.assert_array_equal(reader(0, 48_000), _read_window(path, 0, 48_000))


@pytest.mark.parametrize(
  "filename",
  # Not against separate reads: a seek to each window misses for these codecs
  # (by up to 9.2e-3 for Vorbis at 2.9 s overlap).
  ["soundscape.ogg", "soundscape.opus", "soundscape.mp3", SMALL_FRAMES_MP3],
)
def test_lossy_windows_match_a_decode_of_the_whole_file(filename: str) -> None:
  path = AUDIO_FORMATS_DIR / filename
  info = soundfile.info(path)
  whole, _ = decode_once(path)
  whole = whole if whole.ndim == 1 else whole.mean(axis=1, dtype=np.float32)

  with ContinuousSoundFile(path) as audio_file:
    reader = SequentialFileReader(audio_file)
    for start, end, _ in _sampled(_windows(info.frames, info.samplerate, 2.9, 1.0)):
      np.testing.assert_array_equal(reader(start, end), whole[start:end])


def test_a_window_ahead_is_reached_by_reading_on() -> None:
  """A seek to it would start the MP3 decoder anew, with wrong samples after it."""
  path = AUDIO_FORMATS_DIR / SMALL_FRAMES_MP3
  whole, _ = decode_once(path)
  assert len(whole) == 192_000

  with ContinuousSoundFile(path) as audio_file:
    reader = SequentialFileReader(audio_file)
    # One frame ahead, several windows ahead, across the end and past it.
    for start, end in [
      (0, 16_000),
      (16_001, 32_000),
      (100_000, 116_000),
      (190_000, 200_000),
      (250_000, 260_000),
    ]:
      np.testing.assert_array_equal(reader(start, end), whole[start:end])


def test_returned_window_survives_in_place_mutation() -> None:
  path = AUDIO_FORMATS_DIR / "soundscape.wav"
  n = duration_as_samples(3.0, soundfile.info(path).samplerate)
  overlap = n // 2
  with soundfile.SoundFile(path) as audio_file:
    reader = SequentialFileReader(audio_file)
    first = reader(0, n)
    first[:] = 0.0
    second = reader(n - overlap, 2 * n - overlap)
  np.testing.assert_array_equal(
    second, _read_window(path, n - overlap, 2 * n - overlap)
  )
