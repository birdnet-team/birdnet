"""Which input shapes an ONNX backend hands to its session.

On a GPU every change of the input shape is expensive, so a batch shorter than
the largest one so far is filled up to it with copies of its last segment, and
the padding rows are dropped. On one CPU thread a batch gains nothing and costs
cache, so its rows run one by one. With several threads the rows of a batch
that has one for every thread run in parallel, on a session reopened with one
thread per call; a smaller batch runs as it is. A CoreML session takes one
batch size alone, so there every batch is filled up to it. Pinned on a session
stand-in.
"""

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxBackendFP32V3_0
from birdnet.core import backends
from birdnet.core.coreml import CoreMLModel

pytestmark = pytest.mark.no_tf


class _Session:
  def __init__(self) -> None:
    self.shapes: list[tuple[int, ...]] = []
    self.batches: list[np.ndarray] = []
    self.asked_for: list[str] = []

  def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list:
    [batch] = feed.values()
    self.asked_for.extend(output_names)
    self.shapes.append(batch.shape)
    self.batches.append(batch.copy())
    # One row per input row, so a row of padding is told from a real one.
    return [batch[:, :2] * 2]

  def get_inputs(self) -> list[SimpleNamespace]:
    return [SimpleNamespace(name="input")]

  def get_outputs(self) -> list[SimpleNamespace]:
    return [
      SimpleNamespace(name="predictions", shape=["batch_size", "n_species"]),
      SimpleNamespace(name="embeddings", shape=["batch_size", 1280]),
    ]


def _backend(
  device: str, cpu_threads: int | None = None
) -> tuple[AcousticOnnxBackendFP32V3_0, _Session]:
  backend = AcousticOnnxBackendFP32V3_0(
    model_path=Path("does-not-exist.onnx"),
    device_name=device,
    half_precision=False,
    cpu_threads=cpu_threads,
  )
  session = _Session()
  backend._session = session  # type: ignore[assignment]
  backend._input_name = "input"
  backend._output_names = ["predictions", "embeddings"]
  return backend, session


_FULL = np.arange(1, 13, dtype=np.float32).reshape(4, 3)
_SHORT = _FULL[:2] * 10


def test_gpu_runs_a_short_batch_at_the_largest_shape_so_far() -> None:
  backend, session = _backend("GPU")

  backend.predict(_FULL)
  result = backend.predict(_SHORT)

  assert session.shapes == [(4, 3), (4, 3)]
  np.testing.assert_array_equal(result, _SHORT[:, :2] * 2)


def test_gpu_pads_with_the_last_segment_not_with_silence() -> None:
  backend, session = _backend("GPU")

  backend.predict(_FULL)
  backend.predict(_SHORT)

  np.testing.assert_array_equal(session.batches[1][2:], [_SHORT[-1], _SHORT[-1]])


def test_gpu_runs_embeddings_of_a_short_batch_padded_too() -> None:
  backend, session = _backend("GPU:1")

  backend.encode(_FULL)
  result = backend.encode(_SHORT)

  assert session.shapes == [(4, 3), (4, 3)]
  assert result.shape == (2, 2)


def test_gpu_runs_a_batch_larger_than_any_before_as_it_is() -> None:
  backend, session = _backend("GPU")

  backend.predict(_SHORT)
  result = backend.predict(_FULL)

  assert session.shapes == [(2, 3), (4, 3)]
  np.testing.assert_array_equal(result, _FULL[:, :2] * 2)


def test_one_cpu_thread_runs_the_rows_one_by_one() -> None:
  backend, session = _backend("CPU", cpu_threads=1)

  result = backend.predict(_FULL)

  assert session.shapes == [(1, 3)] * 4
  np.testing.assert_array_equal(result, _FULL[:, :2] * 2)


def test_one_gpu_keeps_the_batch_whatever_the_cpu_threads() -> None:
  backend, session = _backend("GPU", cpu_threads=1)

  backend.predict(_FULL)

  assert session.shapes == [(4, 3)]


def test_outside_the_pipeline_a_batch_runs_at_its_own_shape() -> None:
  """No thread count was handed in: the validity check and direct callers."""
  backend, session = _backend("CPU")

  backend.predict(_FULL)
  result = backend.predict(_SHORT)

  assert session.shapes == [(4, 3), (2, 3)]
  np.testing.assert_array_equal(result, _SHORT[:, :2] * 2)


def test_unload_forgets_the_largest_batch() -> None:
  backend, session = _backend("GPU")
  backend.predict(_FULL)

  backend.unload()
  backend._session = session  # type: ignore[assignment]
  backend._input_name = "input"
  backend._output_names = ["predictions", "embeddings"]
  backend.predict(_SHORT)

  assert session.shapes == [(4, 3), (2, 3)]


_PREPARED = CoreMLModel(Path("cache"), 4, 3, 6, 10)


def _loaded_with_coreml(
  monkeypatch: pytest.MonkeyPatch, device: str
) -> tuple[AcousticOnnxBackendFP32V3_0, _Session, list[tuple]]:
  session = _Session()
  loads: list[tuple] = []

  def load_onnx_model(*args: object) -> _Session:
    loads.append(args)
    return session

  monkeypatch.setattr(backends, "load_onnx_model", load_onnx_model)
  backend = AcousticOnnxBackendFP32V3_0(
    model_path=Path("does-not-exist.onnx"),
    device_name=device,
    half_precision=False,
    cpu_threads=3,
    coreml=_PREPARED,
  )
  backend.load()
  return backend, session, loads


def test_coreml_runs_a_first_short_batch_at_its_one_size(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, session, loads = _loaded_with_coreml(monkeypatch, "GPU")

  result = backend.predict(_SHORT)

  assert loads == [(Path("does-not-exist.onnx"), "GPU", 3, _PREPARED)]
  assert session.shapes == [(4, 3)]
  np.testing.assert_array_equal(result, _SHORT[:, :2] * 2)
  np.testing.assert_array_equal(session.batches[0][2:], [_SHORT[-1], _SHORT[-1]])


def test_coreml_runs_embeddings_at_its_one_size_too(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, session, _loads = _loaded_with_coreml(monkeypatch, "GPU:0")

  result = backend.encode(_SHORT[:1])

  assert session.shapes == [(4, 3)]
  assert result.shape == (1, 2)


def test_coreml_counts_the_species_with_a_batch_of_its_one_size(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, session, _loads = _loaded_with_coreml(monkeypatch, "GPU")

  assert backend.n_species == 2
  assert [shape[0] for shape in session.shapes] == [4]


def test_coreml_keeps_its_one_size_after_a_reload(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, session, _loads = _loaded_with_coreml(monkeypatch, "GPU")
  backend.predict(_FULL)

  backend.unload()
  backend.load()
  backend.predict(_SHORT)

  assert session.shapes == [(4, 3), (4, 3)]


def test_a_cpu_worker_next_to_coreml_runs_a_batch_as_it_is(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, session, loads = _loaded_with_coreml(monkeypatch, "CPU")

  result = backend.predict(_SHORT)

  assert loads == [(Path("does-not-exist.onnx"), "CPU", 3, None)]
  assert session.shapes == [(2, 3)]
  np.testing.assert_array_equal(result, _SHORT[:, :2] * 2)


def test_a_row_for_every_thread_runs_the_rows_in_parallel_on_one_thread_each(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, first_session = _backend("CPU", cpu_threads=3)
  reopened = _Session()
  threads_asked_for: list[int | None] = []
  held_while_reopening: list[object] = []

  def fake_load_onnx_model(
    model_path: Path, device: str, cpu_threads: int | None = None
  ) -> _Session:
    threads_asked_for.append(cpu_threads)
    held_while_reopening.append(backend._session)
    return reopened

  monkeypatch.setattr(backends, "load_onnx_model", fake_load_onnx_model)

  result = backend.predict(_FULL)
  short = backend.predict(_SHORT)

  assert threads_asked_for == [1]
  # A second session next to the first would hold the model twice.
  assert held_while_reopening == [None]
  assert first_session.shapes == []
  assert reopened.shapes == [(1, 3)] * 6
  np.testing.assert_array_equal(result, _FULL[:, :2] * 2)
  np.testing.assert_array_equal(short, _SHORT[:, :2] * 2)
  pool = backend._row_pool
  assert pool is not None
  backend.unload()
  with pytest.raises(RuntimeError, match="after shutdown"):
    pool.submit(len, [])


class _SessionOfCallsThatMeet(_Session):
  """A call returns once as many calls as there are parties are inside `run`."""

  def __init__(self, parties: int) -> None:
    super().__init__()
    self._all_inside = threading.Barrier(parties, timeout=60)

  def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list:
    self._all_inside.wait()
    return super().run(output_names, feed)


def test_as_many_rows_as_threads_are_inside_the_session_at_the_same_time(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  threads = len(_FULL)
  backend, _first_session = _backend("CPU", cpu_threads=threads)
  reopened = _SessionOfCallsThatMeet(parties=threads)
  monkeypatch.setattr(backends, "load_onnx_model", lambda *_args: reopened)

  try:
    result = backend.predict(_FULL)
  finally:
    backend.unload()

  assert reopened.shapes == [(1, 3)] * threads
  np.testing.assert_array_equal(result, _FULL[:, :2] * 2)


def test_embeddings_of_a_row_for_every_thread_run_in_parallel_too(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, first_session = _backend("CPU", cpu_threads=3)
  reopened = _Session()
  monkeypatch.setattr(backends, "load_onnx_model", lambda *_args: reopened)

  try:
    result = backend.encode(_FULL)
  finally:
    backend.unload()

  assert first_session.shapes == []
  assert reopened.asked_for == ["embeddings"] * 4
  assert reopened.shapes == [(1, 3)] * 4
  assert result.shape == (4, 2)


def test_fewer_rows_than_threads_run_as_one_batch(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, session = _backend("CPU", cpu_threads=8)
  monkeypatch.setattr(
    backends, "load_onnx_model", lambda *_args: pytest.fail("session reopened")
  )

  result = backend.predict(_FULL)

  assert session.shapes == [(4, 3)]
  np.testing.assert_array_equal(result, _FULL[:, :2] * 2)
