import io
import logging
import multiprocessing as mp
import os
import sys
import threading
import time
import zipfile
from collections.abc import Callable, Iterable, Mapping
from multiprocessing import get_all_start_methods, set_start_method
from pathlib import Path
from typing import IO, Generic, TypeVar

import numpy as np
import pytest
import soundfile

from birdnet.acoustic.inference.core.encoding.encoding_result import (
  AcousticEncodingResultBase,
  AcousticFileEncodingResult,
)
from birdnet.acoustic.inference.core.prediction.prediction_result import (
  AcousticFilePredictionResult,
  AcousticPredictionResultBase,
)
from birdnet.acoustic.inference.core.producer import Producer
from birdnet.acoustic.inference.session import AcousticSessionBase
from birdnet.core.backends import (
  _get_major_minor_version,
  _get_onnx_session_providers,
  check_is_intel_macos,
  litert_installed,
  onnxruntime_installed,
  set_torch_device,
  tf_installed,
  torch_installed,
)
from birdnet.core.base import (
  NP_MODEL_PATH_KEY,
  NP_MODEL_PRECISION_KEY,
  NP_MODEL_VERSION_KEY,
  ResultBase,
)
from birdnet.utils import downloads
from birdnet_tests.test_files import AUDIO_FORMATS_DIR


def check_is_python_312() -> bool:
  return sys.version_info.major == 3 and sys.version_info.minor == 12


def fake_version_info(major: int, minor: int) -> tuple:
  # sys.version_info compares like a tuple *and* exposes .major/.minor; a
  # namedtuple gives both.
  from collections import namedtuple

  vi = namedtuple("version_info", "major minor micro releaselevel serial")
  return vi(major, minor, 0, "final", 0)


def fake_wheels(
  monkeypatch: pytest.MonkeyPatch,
  minor: int,
  wheels: Mapping[str, range | Mapping[str, range]] | None = None,
  wheel_platform: str = "linux",
) -> None:
  # Independent of the CI cell and of the real table, which changes as runtimes
  # publish wheels. Unlisted runtimes get 3.11-3.29; a bare range covers every
  # platform.
  import birdnet.model_loader as ml

  table = {
    package: {platform_key: range(11, 30) for platform_key in rows}
    for package, rows in ml._WHEEL_MINORS.items()
  }
  for package, rows in (wheels or {}).items():
    if isinstance(rows, range):
      rows = dict.fromkeys(table[package], rows)
    table[package].update(rows)
  monkeypatch.setattr(sys, "version_info", fake_version_info(3, minor))
  monkeypatch.setattr(ml, "_wheel_platform", lambda: wheel_platform)
  monkeypatch.setattr(ml, "_WHEEL_MINORS", table)


def create_zero_len_wav(f: IO[bytes]) -> None:
  # 44-Byte WAV Header
  f.write(
    b"RIFF"
    + (36).to_bytes(4, "little")
    + b"WAVEfmt "
    + (16).to_bytes(4, "little")  # fmt chunk length
    + (1).to_bytes(2, "little")  # PCM
    + (1).to_bytes(2, "little")  # channels
    + (44100).to_bytes(4, "little")  # sample rate
    + (88200).to_bytes(4, "little")  # byte rate
    + (2).to_bytes(2, "little")  # block align
    + (16).to_bytes(2, "little")  # bits per sample
    + b"data"
    + (0).to_bytes(4, "little")  # data size = 0
  )


def assert_encoding_result_is_equal(
  a: AcousticEncodingResultBase, b: AcousticEncodingResultBase
) -> None:
  assert isinstance(a, AcousticEncodingResultBase), (
    "a must be AcousticEncodingResultBase"
  )
  assert isinstance(b, AcousticEncodingResultBase), (
    "b must be AcousticEncodingResultBase"
  )

  np.testing.assert_array_equal(
    a.segment_duration_s, b.segment_duration_s, err_msg="segment_duration_s"
  )
  np.testing.assert_array_equal(
    a.overlap_duration_s, b.overlap_duration_s, err_msg="overlap_duration_s"
  )
  np.testing.assert_array_equal(a.inputs, b.inputs, err_msg="inputs")
  np.testing.assert_array_equal(
    a.input_durations, b.input_durations, err_msg="input_durations"
  )
  np.testing.assert_array_equal(a.embeddings, b.embeddings, err_msg="embeddings")
  np.testing.assert_array_equal(
    a.embeddings_masked, b.embeddings_masked, err_msg="embeddings_masked"
  )


def assert_prediction_result_is_equal(
  a: AcousticPredictionResultBase, b: AcousticPredictionResultBase
) -> None:
  assert isinstance(a, AcousticPredictionResultBase), (
    "a must be AcousticPredictionResultBase"
  )
  assert isinstance(b, AcousticPredictionResultBase), (
    "b must be AcousticPredictionResultBase"
  )

  np.testing.assert_array_equal(
    a.segment_duration_s, b.segment_duration_s, err_msg="segment_duration_s"
  )
  np.testing.assert_array_equal(
    a.overlap_duration_s, b.overlap_duration_s, err_msg="overlap_duration_s"
  )
  np.testing.assert_array_equal(a.inputs, b.inputs, err_msg="inputs")
  np.testing.assert_array_equal(a.species_list, b.species_list, err_msg="species_list")
  np.testing.assert_array_equal(
    a.input_durations, b.input_durations, err_msg="input_durations"
  )

  # Sort species probabilities by species IDs before comparison
  sort_idx_a = np.argsort(a.species_ids, axis=-1)
  sort_idx_b = np.argsort(b.species_ids, axis=-1)

  sorted_ids_a = np.take_along_axis(a.species_ids, sort_idx_a, axis=-1)
  sorted_ids_b = np.take_along_axis(b.species_ids, sort_idx_b, axis=-1)

  # order may differ due to different top-k selection, but ids must be the same
  np.testing.assert_array_equal(sorted_ids_a, sorted_ids_b, err_msg="species_ids")

  sorted_probs_a = np.take_along_axis(a.species_probs, sort_idx_a, axis=-1)
  sorted_probs_b = np.take_along_axis(b.species_probs, sort_idx_b, axis=-1)
  np.testing.assert_array_equal(sorted_probs_a, sorted_probs_b, err_msg="species_probs")

  sorted_masks_a = np.take_along_axis(a.species_masked, sort_idx_a, axis=-1)
  sorted_masks_b = np.take_along_axis(b.species_masked, sort_idx_b, axis=-1)
  np.testing.assert_array_equal(
    sorted_masks_a, sorted_masks_b, err_msg="species_masked"
  )


def assert_encoding_result_is_close(
  a: AcousticEncodingResultBase,
  b: AcousticEncodingResultBase,
  max_abs_diff: float | None,
  mean_abs_diff: float | None = None,
) -> None:
  assert isinstance(a, AcousticEncodingResultBase)
  assert isinstance(b, AcousticEncodingResultBase)

  np.testing.assert_array_equal(
    a.segment_duration_s, b.segment_duration_s, err_msg="segment_duration_s"
  )
  np.testing.assert_array_equal(
    a.overlap_duration_s, b.overlap_duration_s, err_msg="overlap_duration_s"
  )
  np.testing.assert_array_equal(a.inputs, b.inputs, err_msg="inputs")
  np.testing.assert_array_equal(
    a.input_durations, b.input_durations, err_msg="input_durations"
  )

  np.testing.assert_array_equal(
    a.embeddings.shape, b.embeddings.shape, err_msg="embeddings.shape"
  )
  _assert_array_is_close(
    a.embeddings,
    b.embeddings,
    max_abs_diff=max_abs_diff,
    mean_abs_diff=mean_abs_diff,
    label="embeddings",
  )


def assert_prediction_result_is_close(
  a: AcousticPredictionResultBase,
  b: AcousticPredictionResultBase,
  max_abs_diff: float | None,
  mean_abs_diff: float | None = None,
) -> None:
  assert isinstance(a, AcousticPredictionResultBase), (
    "a must be AcousticPredictionResultBase"
  )
  assert isinstance(b, AcousticPredictionResultBase), (
    "b must be AcousticPredictionResultBase"
  )

  np.testing.assert_array_equal(
    a.segment_duration_s, b.segment_duration_s, err_msg="segment_duration_s"
  )
  np.testing.assert_array_equal(
    a.overlap_duration_s, b.overlap_duration_s, err_msg="overlap_duration_s"
  )
  np.testing.assert_array_equal(a.inputs, b.inputs, err_msg="inputs")
  np.testing.assert_array_equal(a.species_list, b.species_list, err_msg="species_list")
  np.testing.assert_array_equal(
    a.input_durations, b.input_durations, err_msg="input_durations"
  )

  # Sort species probabilities by species IDs before comparison
  sort_idx_a = np.argsort(a.species_ids, axis=-1)
  sort_idx_b = np.argsort(b.species_ids, axis=-1)

  sorted_ids_a = np.take_along_axis(a.species_ids, sort_idx_a, axis=-1)
  sorted_ids_b = np.take_along_axis(b.species_ids, sort_idx_b, axis=-1)

  # order may differ due to different top-k selection, but ids must be the same
  np.testing.assert_array_equal(sorted_ids_a, sorted_ids_b, err_msg="species_ids")

  sorted_masks_a = np.take_along_axis(a.species_masked, sort_idx_a, axis=-1)
  sorted_masks_b = np.take_along_axis(b.species_masked, sort_idx_b, axis=-1)
  np.testing.assert_array_equal(
    sorted_masks_a, sorted_masks_b, err_msg="species_masked"
  )

  sorted_probs_a = np.take_along_axis(a.species_probs, sort_idx_a, axis=-1)
  sorted_probs_b = np.take_along_axis(b.species_probs, sort_idx_b, axis=-1)

  np.testing.assert_array_equal(
    sorted_probs_a.shape, sorted_probs_b.shape, err_msg="species_probs.shape"
  )
  _assert_array_is_close(
    sorted_probs_a,
    sorted_probs_b,
    max_abs_diff=max_abs_diff,
    mean_abs_diff=mean_abs_diff,
    label="species_probs",
  )


def _assert_array_is_close(
  a: np.ndarray,
  b: np.ndarray,
  *,
  max_abs_diff: float | None,
  mean_abs_diff: float | None,
  label: str,
) -> None:
  if max_abs_diff is None and mean_abs_diff is None:
    raise ValueError("At least one difference threshold must be provided.")

  diff = np.abs(a - b)

  if max_abs_diff is not None:
    max_abs = np.max(diff)
    assert max_abs <= max_abs_diff, (
      f"{label} max absolute difference {max_abs} exceeds threshold {max_abs_diff}"
    )

  if mean_abs_diff is not None:
    mean_abs = np.mean(diff)
    assert mean_abs <= mean_abs_diff, (
      f"{label} mean absolute difference {mean_abs} exceeds threshold {mean_abs_diff}"
    )


def _check_tf_gpu() -> bool:
  try:
    import tensorflow as tf

    devices = tf.config.list_physical_devices("GPU")
    return len(devices) > 0
  except Exception:
    return False


def tensorflow_gpu_available() -> bool:
  ctx = mp.get_context()
  with ctx.Pool(1) as pool:
    result = pool.apply(_check_tf_gpu)
  return result


def ensure_gpu_or_skip() -> None:
  if not tensorflow_gpu_available():
    pytest.skip("GPU not available")


def ensure_not_intel_macos_or_skip() -> None:
  if check_is_intel_macos():
    pytest.skip("Test not supported on Intel macOS systems")


def ensure_v3_0_torch_backend_or_skip() -> None:
  # torch 2.2.2 is the last release shipping x86 macOS wheels and is too old for the
  # v3.0 TorchScript model: loading it succeeds, but the inference workers then die and
  # the session is cancelled. The onnx backend works on the same machines.
  if check_is_intel_macos():
    pytest.skip("Acoustic model v3.0 needs a newer torch than Intel macOS provides")


def ensure_litert_or_skip() -> None:
  if not litert_installed():
    pytest.skip("litert library is not available")


def ensure_torch_or_skip() -> None:
  if not torch_installed():
    pytest.skip("PyTorch runtime is not available")


def ensure_torch_gpu_or_skip() -> None:
  """Skip where the pt backend's own device lookup finds no CUDA GPU."""
  ensure_torch_or_skip()
  try:
    set_torch_device("GPU")
  except ValueError as e:
    pytest.skip(str(e))


def validity_check_available() -> bool:
  # The validity check opens the model in a subprocess, which times out on
  # Intel macOS under Python 3.12.
  return not (check_is_python_312() and check_is_intel_macos())


def ensure_validity_check_or_skip() -> None:
  if not validity_check_available():
    pytest.skip("The model validity check times out on Intel macOS, Python 3.12")


def ensure_onnxruntime_or_skip() -> None:
  if not onnxruntime_installed():
    pytest.skip("ONNX Runtime is not available")


def ensure_onnxruntime_gpu_or_skip() -> None:
  """Skip where the onnx backend's own provider lookup finds no GPU provider."""
  ensure_onnxruntime_or_skip()
  try:
    _get_onnx_session_providers("GPU")
  except ValueError as e:
    pytest.skip(str(e))


def ensure_no_onnxruntime_gpu_provider_or_skip() -> None:
  """Skip where the onnx backend's own provider lookup finds a GPU provider."""
  ensure_onnxruntime_or_skip()
  try:
    providers, _ = _get_onnx_session_providers("GPU")
  except ValueError:
    return
  pytest.skip(f"ONNX Runtime lists the GPU provider '{providers[0]}'")


def _tf_version_or_skip() -> str:
  if not tf_installed():
    pytest.skip("TensorFlow is not installed (pip install birdnet[tf])")
  import tensorflow as tf

  version: str = tf.__version__
  return version


def _tf_major_minor_or_skip() -> tuple[int, int]:
  version = _tf_version_or_skip()
  try:
    return _get_major_minor_version(version)
  except RuntimeError:
    pytest.skip(f"Unsupported TensorFlow version string for this test: {version!r}")


def ensure_tf_2_19_or_2_18() -> None:
  """Skip where the geo v3.0 tf backend's own version check rejects TensorFlow."""
  _tf_version_or_skip()
  from birdnet.geo.models.v3_0.tf import _check_tf_version_for_v3_0

  try:
    _check_tf_version_for_v3_0()
  except RuntimeError as e:
    pytest.skip(str(e))


def ensure_tf_2_18_or_skip() -> None:
  """Skip where the TFLite runtime is too old to even parse the current models.

  The macOS Intel wheels are pinned to TensorFlow <2.17, whose interpreter cannot
  open the geo v3.0 INT8 export ("Didn't find op for builtin opcode
  'FULLY_CONNECTED' version '12'"). The geo v3.0 TF backend requires 2.18/2.19
  anyway, so there is nothing to verify on such a runtime.
  """
  if _tf_major_minor_or_skip() < (2, 18):
    pytest.skip("TensorFlow >= 2.18 is required to load the geo v3.0 models")


def ensure_tf_2_20_or_skip() -> None:
  if _tf_major_minor_or_skip() < (2, 20):
    pytest.skip("TensorFlow >= 2.20 is required for this test")


CHILD_JOIN_TIMEOUT_S = 300


def join_children_or_fail(
  *processes: mp.process.BaseProcess, timeout_s: float = CHILD_JOIN_TIMEOUT_S
) -> None:
  """Fail unless every child exits with code 0 within `timeout_s` in total.

  A child that dies (a refused download, a crash) would otherwise leave the
  parent waiting for its result until the per-test timeout. One deadline for
  all children keeps the bound below that timeout however many of them hang.
  Children still running at the deadline are killed before the test fails.
  """
  deadline = time.monotonic() + timeout_s
  for process in processes:
    process.join(max(0.0, deadline - time.monotonic()))
  exitcodes = [process.exitcode for process in processes]
  for process in processes:
    if process.is_alive():
      process.kill()
      process.join()
  if any(code != 0 for code in exitcodes):
    pytest.fail(
      f"child exit codes {exitcodes} (None: still running after {timeout_s:.0f} s, "
      "killed); a child that raised printed its traceback to the captured stderr"
    )


def use_forkserver_or_skip() -> None:
  if "forkserver" in get_all_start_methods():
    set_start_method("forkserver", force=True)
  else:
    pytest.skip("forkserver start method not available on this platform")


def use_fork_or_skip() -> None:
  if "fork" in get_all_start_methods():
    set_start_method("fork", force=True)
  else:
    pytest.skip("fork start method not available on this platform")


def use_spawn_or_skip() -> None:
  if "spawn" in get_all_start_methods():
    set_start_method("spawn", force=True)
  else:
    pytest.skip("spawn start method not available on this platform")


def scores_at_sigmoid_sensitivity(scores: np.ndarray, sensitivity: float) -> np.ndarray:
  """The pipeline's scaled sigmoid on the logits behind a model's sigmoid scores.

  An independent float64 reference for what the prediction worker does with a
  sigmoid-in-graph model at a non-default sensitivity. It shares no code with
  the library's helpers, so a recovery that does nothing is caught.
  """
  p = scores.astype(np.float64)
  with np.errstate(divide="ignore"):
    logits = np.log(p) - np.log(1.0 - p)
  shifted = np.clip(logits + (sensitivity - 1.0) * 10.0, -15.0, 15.0)
  return 1.0 / (1.0 + np.exp(-shifted))


def create_fake_saved_model(model_dir: Path) -> None:
  """Write the file layout `check_protobuf_model_files_exist` looks for."""
  (model_dir / "variables").mkdir(parents=True, exist_ok=True)
  (model_dir / "saved_model.pb").write_bytes(b"")
  (model_dir / "variables" / "variables.data-00000-of-00001").write_bytes(b"")
  (model_dir / "variables" / "variables.index").write_bytes(b"")


def fake_labels(n_classes: int) -> list[str]:
  """A label list of the length a model's downloader accepts."""
  return [f"Genus species{index}_Species {index}" for index in range(n_classes)]


def create_fake_lang_dir(
  lang_dir: Path, languages: Iterable[str], n_classes: int
) -> None:
  lang_dir.mkdir(parents=True, exist_ok=True)
  content = "\n".join(fake_labels(n_classes)) + "\n"
  for lang in languages:
    (lang_dir / f"{lang}.txt").write_text(content, encoding="utf-8")


def saved_model_members(prefix: str) -> dict[str, bytes]:
  """Zip members of the layout `check_protobuf_model_files_exist` looks for."""
  return {
    f"{prefix}saved_model.pb": b"",
    f"{prefix}variables/variables.data-00000-of-00001": b"",
    f"{prefix}variables/variables.index": b"",
  }


def label_members(
  prefix: str, languages: Iterable[str], n_classes: int
) -> dict[str, bytes]:
  content = ("\n".join(fake_labels(n_classes)) + "\n").encode()
  return {f"{prefix}{lang}.txt": content for lang in languages}


def zip_bytes(members: Mapping[str, bytes]) -> bytes:
  """A zip of `members` whose bytes depend on nothing else, so its digest is known."""
  buffer = io.BytesIO()
  with zipfile.ZipFile(buffer, "w") as archive:
    for member, content in members.items():
      # A ZipInfo carries a fixed date; a bare name would take the clock's.
      archive.writestr(zipfile.ZipInfo(member), content)
  return buffer.getvalue()


def fake_zip_downloads(
  monkeypatch: pytest.MonkeyPatch,
  archives: dict[str, dict[str, bytes]],
  *,
  held_lock: Path | None = None,
) -> list[str]:
  """Serve `archives` (URL to member path to content) instead of downloading.

  Each is served as `zip_bytes` of its members. Returns the list the requested
  URLs are appended to. With `held_lock`, every download asserts that this lock
  directory is held while it runs.
  """
  calls: list[str] = []

  def fake(
    url: str,
    file_path: Path,
    *,
    download_size: int | None = None,
    description: str | None = None,
  ) -> int:
    calls.append(url)
    if held_lock is not None:
      assert (held_lock / "owner").is_file(), f"downloading without {held_lock}"
    file_path.write_bytes(zip_bytes(archives[url]))
    return file_path.stat().st_size

  monkeypatch.setattr(downloads, "download_file_tqdm", fake)
  return calls


def saved_arrays(result: ResultBase) -> dict[str, np.ndarray]:
  """Every array ``ResultBase.save`` writes, as the result holds it now."""
  return {
    NP_MODEL_PATH_KEY: result._model_path,
    NP_MODEL_VERSION_KEY: result._model_version,
    NP_MODEL_PRECISION_KEY: result._model_precision,
  } | result._get_extra_save_data()


def move_mtime_forward(path: Path) -> None:
  """Make `path` look edited a second after it was written.

  Within one mtime tick a stat fast path cannot tell a same-size rewrite from
  the original; a real edit happens later than the generation it replaces.
  """
  st = path.stat()
  os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
  assert path.stat().st_mtime_ns != st.st_mtime_ns, "the mtime bump was not recorded"


FileResultT = TypeVar(
  "FileResultT", AcousticFilePredictionResult, AcousticFileEncodingResult
)


class FileResultCollector(Generic[FileResultT]):
  """Thread-safe sink for ``on_file_complete``, which fires on a background thread."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self.results: dict[str, FileResultT] = {}
    self.order: list[str] = []

  def __call__(self, result: FileResultT) -> None:
    assert result.n_inputs == 1
    key = str(result.inputs[0])
    with self._lock:
      self.results[key] = result
      self.order.append(key)


def run_session_in_thread(
  session_factory: Callable[[], AcousticSessionBase],
  files: list[str],
  before_run: Callable[[AcousticSessionBase], None],
  deadline_s: float,
) -> dict:
  """Run a session to completion in one thread, and report what happened.

  The session is entered and exited on the same thread on purpose: if anything
  wedges, exiting the `with` from the test thread would block there instead,
  and the caller's deadline assertion would never be reached. The outcome holds
  ``finished`` (the thread returned within ``deadline_s``), the ``session``,
  and the run's ``result`` or the ``error`` that ended it.
  """
  outcome: dict = {}
  finished = threading.Event()

  def run() -> None:
    try:
      with session_factory() as session:
        outcome["session"] = session
        before_run(session)
        outcome["result"] = session.run(files)
    except BaseException as e:  # noqa: BLE001 - asserted on by the caller
      outcome["error"] = e
    finally:
      finished.set()

  threading.Thread(target=run, name="session-run", daemon=True).start()
  outcome["finished"] = finished.wait(timeout=deadline_s)
  return outcome


class _SharedValue:
  value = 0


def bare_producer(
  monkeypatch: pytest.MonkeyPatch,
  *,
  max_supported_segment_index: int,
  sample_rate: int = 48_000,
  segment_s: float = 3.0,
) -> Producer:
  """A producer with only the state ``get_segments_from_input`` reads.

  The real constructor wants a session's worth of queues, events and ring
  fields; none of them is touched on this path. It logs to this module's
  logger, which ``caplog`` sees.
  """
  producer = Producer.__new__(Producer)
  producer._segment_duration_s = segment_s
  producer._overlap_duration_s = 0.0
  producer._speed = 1.0
  producer._target_sample_rate = sample_rate
  producer.segment_duration_samples = int(segment_s * sample_rate)
  producer._use_bandpass = False
  producer._max_segment_idx_ptr = _SharedValue()
  producer._max_supported_segment_index = max_supported_segment_index
  producer._cancel_event = threading.Event()  # type: ignore[assignment]
  producer._unprocessable_inputs = set()
  producer._decoded_durations = {}
  monkeypatch.setattr(Producer, "_logger", logging.getLogger(__name__))
  return producer


# soundscape.mp3: 192 kbit/s at 48 kHz, so every frame has 576 bytes and
# 1152 samples.
_MP3_FRAME_BYTES = 576
MP3_FRAME_SAMPLES = 1152


def write_mp3(path: Path, n_frames: int, *, tag_bytes: int = 0) -> Path:
  """An MP3 of ``n_frames`` audio frames of the suite's MP3, without its Info frame.

  libsndfile takes the length of an MP3 without that frame from the file size,
  so an ID3v2 tag of ``tag_bytes`` bytes makes the file announce more audio
  than it holds; without a tag it announces its real length.
  """
  data = (AUDIO_FORMATS_DIR / "soundscape.mp3").read_bytes()
  assert data[:3] == b"ID3"
  first = 10 + (data[6] << 21 | data[7] << 14 | data[8] << 7 | data[9])
  start = first + _MP3_FRAME_BYTES
  frames = data[start : start + n_frames * _MP3_FRAME_BYTES]
  assert len(frames) == n_frames * _MP3_FRAME_BYTES
  assert all(
    frames[i : i + 2] == b"\xff\xfb" for i in range(0, len(frames), _MP3_FRAME_BYTES)
  )

  tag = b""
  if tag_bytes > 0:
    size = tag_bytes - 10
    tag = (
      b"ID3\x04\x00\x00"
      + bytes((size >> shift) & 0x7F for shift in (21, 14, 7, 0))
      + bytes(size)
    )
  path.write_bytes(tag + frames)
  return path


def decode_once(path: Path) -> tuple[np.ndarray, int]:
  """The frames of a file from one read, and its sample rate.

  Not `soundfile.read`: it seeks to the start first, which moves the samples of
  an MP3 at 8, 16 and 22.05 kHz by up to 2e-9.
  """
  with soundfile.SoundFile(path) as audio_file:
    return audio_file.read(dtype="float32"), audio_file.samplerate
