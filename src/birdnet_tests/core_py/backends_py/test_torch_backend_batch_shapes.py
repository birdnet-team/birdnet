"""Which input shapes a PyTorch backend hands to its module.

On a CPU a call holds the activations of all its rows at once, and a batch
gains nothing on one thread, so there the rows run one by one. With several
threads the rows of a batch run in parallel, each on a thread of a pool with
one operator thread, while a single row stays in the calling thread and keeps
the worker's threads. On a GPU, and without a thread count, a batch runs as it
is. Pinned on a module stand-in.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from birdnet.acoustic.models.v3_0.pt import AcousticPTBackendFP32V3_0
from birdnet_tests.helper import ensure_torch_or_skip

pytestmark = pytest.mark.no_tf


class _Module:
  """Returns (predictions, embeddings), one row per input row."""

  def __init__(self) -> None:
    self.shapes: list[tuple[int, ...]] = []
    self.thread_names: list[str] = []
    self.operator_threads: list[int] = []
    self.inference_mode: list[bool] = []
    self._lock = threading.Lock()

  def __call__(self, batch: Any) -> tuple[Any, Any]:  # noqa: ANN401
    import torch

    with self._lock:
      self.shapes.append(tuple(batch.shape))
      self.thread_names.append(threading.current_thread().name)
      self.operator_threads.append(torch.get_num_threads())
      self.inference_mode.append(torch.is_inference_mode_enabled())
    return batch[:, :2] * 2, batch[:, :1] * 3


class _ModuleOfCallsThatMeet(_Module):
  """A call returns once as many calls as there are parties are inside it."""

  def __init__(self, parties: int) -> None:
    super().__init__()
    self._all_inside = threading.Barrier(parties, timeout=60)
    self._inside = 0
    self.most_inside = 0

  def __call__(self, batch: Any) -> tuple[Any, Any]:  # noqa: ANN401
    with self._lock:
      self._inside += 1
      self.most_inside = max(self.most_inside, self._inside)
    try:
      self._all_inside.wait()
      return super().__call__(batch)
    finally:
      with self._lock:
        self._inside -= 1


def _backend(
  module: _Module, device: str = "cpu", cpu_threads: int | None = None
) -> AcousticPTBackendFP32V3_0:
  import torch

  backend = AcousticPTBackendFP32V3_0(
    model_path=Path("does-not-exist.pt"),
    device_name="CPU" if device == "cpu" else "GPU",
    half_precision=False,
    cpu_threads=cpu_threads,
  )
  backend._model = module  # type: ignore[assignment]
  # Naming a device needs no such device.
  backend._device = torch.device(device)
  return backend


@pytest.fixture
def full() -> Any:  # noqa: ANN401
  ensure_torch_or_skip()
  import torch

  return torch.arange(1, 13, dtype=torch.float32).reshape(4, 3)


@pytest.fixture
def two_operator_threads() -> Iterator[int]:
  """The calling thread with two operator threads, as a worker's main thread.

  A thread started after this begins with two as well, on any machine.
  """
  ensure_torch_or_skip()
  import torch

  before = torch.get_num_threads()
  torch.set_num_threads(2)
  yield 2
  torch.set_num_threads(before)


def test_one_cpu_thread_runs_the_rows_one_by_one(full: Any) -> None:  # noqa: ANN401
  import torch

  module = _Module()
  backend = _backend(module, cpu_threads=1)

  result = backend.predict(full)

  assert module.shapes == [(1, 3)] * 4
  assert set(module.thread_names) == {threading.current_thread().name}
  assert module.inference_mode == [True] * 4
  assert torch.equal(result, full[:, :2] * 2)
  assert backend._row_pool is None


def test_one_cpu_thread_runs_the_rows_of_embeddings_one_by_one_too(
  full: Any,  # noqa: ANN401
) -> None:
  import torch

  module = _Module()
  backend = _backend(module, cpu_threads=1)

  result = backend.encode(full)

  assert module.shapes == [(1, 3)] * 4
  assert torch.equal(result, full[:, :1] * 3)


def test_several_cpu_threads_run_the_rows_on_pool_threads_of_one_operator_thread(
  full: Any,  # noqa: ANN401
  two_operator_threads: int,
) -> None:
  import torch

  module = _Module()
  backend = _backend(module, cpu_threads=3)

  try:
    result = backend.predict(full)
    short = backend.predict(full[:2] * 10)
  finally:
    pool = backend._row_pool
    backend.unload()

  assert module.shapes == [(1, 3)] * 6
  assert all(name.startswith("birdnet-pt-row") for name in module.thread_names)
  assert module.operator_threads == [1] * 6
  assert module.inference_mode == [True] * 6
  # In the order of the rows, whichever thread finished first.
  assert torch.equal(result, full[:, :2] * 2)
  assert torch.equal(short, full[:2, :2] * 20)
  assert pool is not None
  assert backend._row_pool is None
  with pytest.raises(RuntimeError, match="after shutdown"):
    pool.submit(len, [])


def test_as_many_rows_as_threads_are_inside_the_module_at_the_same_time(
  full: Any,  # noqa: ANN401
) -> None:
  import torch

  threads = len(full)
  module = _ModuleOfCallsThatMeet(parties=threads)
  backend = _backend(module, cpu_threads=threads)

  try:
    result = backend.predict(full)
  finally:
    backend.unload()

  assert module.shapes == [(1, 3)] * threads
  assert torch.equal(result, full[:, :2] * 2)


def test_no_more_rows_than_threads_are_inside_the_module_at_once(
  full: Any,  # noqa: ANN401
) -> None:
  module = _ModuleOfCallsThatMeet(parties=2)
  backend = _backend(module, cpu_threads=2)

  try:
    backend.predict(full)
  finally:
    backend.unload()

  assert module.shapes == [(1, 3)] * 4
  assert module.most_inside == 2


def test_fewer_rows_than_threads_run_in_parallel_as_well(full: Any) -> None:  # noqa: ANN401
  import torch

  module = _ModuleOfCallsThatMeet(parties=2)
  backend = _backend(module, cpu_threads=8)

  try:
    result = backend.encode(full[:2])
  finally:
    backend.unload()

  assert module.shapes == [(1, 3)] * 2
  assert torch.equal(result, full[:2, :1] * 3)


def test_one_row_stays_in_the_calling_thread_and_keeps_its_operator_threads(
  full: Any,  # noqa: ANN401
  two_operator_threads: int,
) -> None:
  module = _Module()
  backend = _backend(module, cpu_threads=3)

  try:
    backend.predict(full)
    backend.predict(full[:1])
  finally:
    backend.unload()

  assert module.shapes[-1] == (1, 3)
  assert module.thread_names[-1] == threading.current_thread().name
  # The pool's threads set their own count, not this thread's.
  assert module.operator_threads == [1] * 4 + [two_operator_threads]


def test_a_thread_that_has_not_used_its_operator_threads_keeps_them_beside_the_pool(
  full: Any,  # noqa: ANN401
) -> None:
  """PyTorch gives such a thread the count that was set last in the process."""
  import torch

  module = _Module()
  backend = _backend(module, cpu_threads=3)

  def as_a_worker_that_starts_with_a_batch() -> None:
    torch.set_num_threads(2)
    try:
      backend.predict(full)
      backend.predict(full[:1])
    finally:
      backend.unload()

  worker = threading.Thread(target=as_a_worker_that_starts_with_a_batch)
  worker.start()
  worker.join(60)

  assert not worker.is_alive()
  assert module.operator_threads == [1] * 4 + [2]


def test_a_gpu_keeps_the_batch_whatever_the_cpu_threads(full: Any) -> None:  # noqa: ANN401
  import torch

  module = _Module()
  backend = _backend(module, device="cuda", cpu_threads=1)

  result = backend.predict(full)

  assert module.shapes == [(4, 3)]
  assert torch.equal(result, full[:, :2] * 2)


def test_a_gpu_starts_no_pool_whatever_the_cpu_threads(full: Any) -> None:  # noqa: ANN401
  module = _Module()
  backend = _backend(module, device="cuda", cpu_threads=3)

  backend.predict(full)

  assert module.shapes == [(4, 3)]
  assert backend._row_pool is None


def test_outside_the_pipeline_a_batch_runs_at_its_own_shape(full: Any) -> None:  # noqa: ANN401
  """No thread count was handed in: the validity check and direct callers."""
  import torch

  module = _Module()
  backend = _backend(module)

  backend.predict(full)
  result = backend.predict(full[:2])

  assert module.shapes == [(4, 3), (2, 3)]
  assert torch.equal(result, full[:2, :2] * 2)
