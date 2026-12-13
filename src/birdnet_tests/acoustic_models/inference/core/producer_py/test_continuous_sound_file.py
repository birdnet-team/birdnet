"""`ContinuousSoundFile` decodes on from one read to the next."""

import numpy as np
import pytest
import soundfile

from birdnet.acoustic.inference.core.producer import ContinuousSoundFile
from birdnet_tests.helper import decode_once
from birdnet_tests.test_files import AUDIO_FORMATS_DIR

pytestmark = pytest.mark.no_tf

# 8 kbit/s at 16 kHz: frames of 36 bytes, which build on many frames before them.
SMALL_FRAMES_MP3 = AUDIO_FORMATS_DIR / "soundscape_8kbps.mp3"


def _read_in_pieces(audio_file: soundfile.SoundFile, n_frames: int) -> np.ndarray:
  pieces = []
  while len(piece := audio_file.read(n_frames, dtype="float32")) > 0:
    pieces.append(piece)
  return np.concatenate(pieces)


@pytest.mark.parametrize("piece_s", [0.1, 3.0])
def test_a_continuous_file_decodes_small_mp3_frames_as_in_one_read(
  piece_s: float,
) -> None:
  whole, sr = decode_once(SMALL_FRAMES_MP3)

  with ContinuousSoundFile(SMALL_FRAMES_MP3) as audio_file:
    pieces = _read_in_pieces(audio_file, round(piece_s * sr))

  np.testing.assert_array_equal(pieces, whole)


def test_a_plain_file_decodes_small_mp3_frames_wrong_after_each_read() -> None:
  """The fault `ContinuousSoundFile` avoids, shown on the file its tests read.

  If this fails, the installed python-soundfile or libsndfile no longer has
  the fault, and the tests on this file no longer show that the class works.
  The class stays for as long as a supported version has the fault.
  """
  whole, sr = decode_once(SMALL_FRAMES_MP3)

  with soundfile.SoundFile(SMALL_FRAMES_MP3) as audio_file:
    pieces = _read_in_pieces(audio_file, 3 * sr)

  assert len(pieces) == len(whole) == 12 * sr
  error = np.abs(pieces - whole)
  assert error[: 3 * sr].max() == 0
  # As large as the signal, which peaks at 6e-3.
  assert error[3 * sr :].max() > 1e-3


def test_a_continuous_file_still_seeks_to_another_position() -> None:
  path = AUDIO_FORMATS_DIR / "soundscape.wav"
  with ContinuousSoundFile(path) as audio_file:
    audio_file.read(48_000, dtype="float32")
    for position in (48_000, 48_001, 47_999, 1_000):
      assert audio_file.seek(position) == audio_file.tell() == position
    window = audio_file.read(2_000, dtype="float32")
    assert audio_file.seek(-500, soundfile.SEEK_CUR) == 2_500
    assert audio_file.seek(0, soundfile.SEEK_END) == audio_file.frames

  expected, _ = soundfile.read(path, start=1_000, stop=3_000, dtype="float32")
  np.testing.assert_array_equal(window, expected)
