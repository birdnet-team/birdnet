"""The queue of finished files clears the producers' gate while much waits in it.

The files here hold 1 MiB each and the bound is 4.5 MiB, so the fifth file
reaches it and two waiting files are less than half of it.
"""

from __future__ import annotations

import multiprocessing as mp
import queue

import numpy as np
import pytest

from birdnet.acoustic.inference.core.file_completion import DispatchQueue
from birdnet.acoustic.inference.core.sync import FinishSignal
from birdnet.core.start_method import resolve_start_method

pytestmark = pytest.mark.no_tf

_MIB = 1024**2
_HOLD_BYTES = int(4.5 * _MIB)

_File = tuple[str, tuple[np.ndarray, ...], bool, float]


def _file(n_bytes: int = _MIB) -> _File:
  return ("a.wav", (np.zeros(n_bytes, dtype=np.uint8),), False, 3.0)


def _queue(hold_bytes: int = _HOLD_BYTES) -> tuple[DispatchQueue, FinishSignal]:
  gate = FinishSignal(mp.get_context(resolve_start_method()))
  return DispatchQueue(gate, hold_bytes), gate


def test_the_gate_is_set_while_little_waits() -> None:
  waiting, gate = _queue()
  assert gate.is_set()

  for _ in range(4):
    waiting.put(_file())

  assert gate.is_set()


def test_the_gate_is_cleared_at_the_bound() -> None:
  waiting, gate = _queue()

  for _ in range(5):
    waiting.put(_file())

  assert not gate.is_set()


def test_the_gate_is_set_again_at_half_the_bound() -> None:
  waiting, gate = _queue()
  for _ in range(5):
    waiting.put(_file())

  waiting.get()
  waiting.get()
  assert not gate.is_set(), "three files wait, more than half the bound"
  waiting.get()

  assert gate.is_set()


def test_a_set_gate_stays_set_until_the_bound_is_reached_again() -> None:
  waiting, gate = _queue()
  for _ in range(5):
    waiting.put(_file())
  for _ in range(3):
    waiting.get()

  waiting.put(_file())
  waiting.put(_file())
  assert gate.is_set(), "four files wait, less than the bound"
  waiting.put(_file())

  assert not gate.is_set()


class _CountingGate:
  def __init__(self) -> None:
    self.sets = 0

  def set(self) -> None:
    self.sets += 1

  def clear(self) -> None:
    pass


def test_a_set_gate_is_not_set_for_every_file_taken() -> None:
  """Every ``set()`` adds a permit to the gate's semaphore."""
  gate = _CountingGate()
  waiting = DispatchQueue(gate, _HOLD_BYTES)  # type: ignore[arg-type]

  for _ in range(3):
    for _ in range(5):
      waiting.put(_file())
    for _ in range(5):
      waiting.get()

  assert gate.sets == 1 + 3, "once when the queue is made, once for every hold"


def test_files_without_segments_count_too() -> None:
  waiting, gate = _queue(hold_bytes=10_000)

  for _ in range(100):
    waiting.put(("empty.wav", (np.zeros((1, 0, 5), dtype=np.float32),), False, 0.0))

  assert not gate.is_set()


def test_the_end_of_a_run_is_no_waiting_file() -> None:
  waiting, gate = _queue(hold_bytes=1)

  waiting.put(None)

  assert gate.is_set()
  assert waiting.get() is None


def test_emptying_the_queue_sets_the_gate() -> None:
  """As ``reset()`` does between runs."""
  waiting, gate = _queue()
  for _ in range(6):
    waiting.put(_file())

  with pytest.raises(queue.Empty):
    while True:
      waiting.get_nowait()

  assert gate.is_set()
