"""A producer starts no batch while its input gate is cleared.

It asks the gate before it takes a ring slot, with a bounded wait, and leaves
the wait when the run is cancelled.
"""

from __future__ import annotations

import logging

import pytest

from birdnet.acoustic.inference.core.producer import Producer

pytestmark = pytest.mark.no_tf


class _TookASlot(Exception):  # noqa: N818 - a marker, not an error
  pass


class _Gate:
  def __init__(self, answers: list[bool]) -> None:
    self._answers = answers
    self.timeouts: list[float] = []

  def wait(self, timeout: float) -> bool:
    self.timeouts.append(timeout)
    assert len(self.timeouts) <= 50, "the gate is waited at without end"
    return self._answers[min(len(self.timeouts), len(self._answers)) - 1]


class _FreeSlots:
  def acquire(self, timeout: float) -> bool:
    raise _TookASlot


class _Flag:
  def __init__(self, is_set: bool) -> None:
    self._is_set = is_set

  def is_set(self) -> bool:
    return self._is_set


def _producer(
  monkeypatch: pytest.MonkeyPatch, gate: _Gate | None, cancelled: bool = False
) -> Producer:
  producer = Producer.__new__(Producer)
  producer._batch_size = 1
  producer._input_gate = gate
  producer._sem_free_slots = _FreeSlots()  # type: ignore[assignment]
  producer._cancel_event = _Flag(cancelled)  # type: ignore[assignment]
  monkeypatch.setattr(Producer, "_logger", logging.getLogger(__name__))
  monkeypatch.setattr(Producer, "_parent_is_gone", lambda self: False)
  return producer


def test_a_set_gate_lets_the_producer_take_a_slot(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  gate = _Gate([True])

  with pytest.raises(_TookASlot):
    _producer(monkeypatch, gate)._iter_files()

  assert len(gate.timeouts) == 1


def test_a_cleared_gate_is_waited_at_until_it_is_set(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  gate = _Gate([False, False, True])

  with pytest.raises(_TookASlot):
    _producer(monkeypatch, gate)._iter_files()

  assert len(gate.timeouts) == 3
  assert max(gate.timeouts) <= 1.0, "a wait longer than the other polls of a producer"


def test_a_cancelled_run_ends_the_wait_without_a_slot(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  gate = _Gate([False])

  _producer(monkeypatch, gate, cancelled=True)._iter_files()

  assert len(gate.timeouts) == 1


def test_a_run_without_a_callback_has_no_gate(monkeypatch: pytest.MonkeyPatch) -> None:
  with pytest.raises(_TookASlot):
    _producer(monkeypatch, None)._iter_files()
