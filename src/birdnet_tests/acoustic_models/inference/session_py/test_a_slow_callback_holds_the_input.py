"""A callback slower than the run holds the run, so its results do not pile up.

The bound is lowered to about seven of the files here. The first call waits
until it is reached and a second longer, in which a run that is not held
delivers every file.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from birdnet.acoustic.inference import resources
from birdnet.acoustic.inference.session import AcousticSessionBase
from birdnet_tests.fake_acoustic_backend import (
  WideFakeAcousticBackend,
  fake_encode_session,
  write_marked_audio,
)
from birdnet_tests.helper import run_session_in_thread

pytestmark = pytest.mark.no_tf

_N_FILES = 40
# One file of one segment waits with 5,120 bytes of arrays.
_HOLD_BYTES = 50_000
_DEADLINE_S = 120.0
_HELD_WITHIN_S = 60.0
_SETTLE_S = 1.0


class _Callback:
  """Waits in its first call for the gate to be cleared, then looks at the queue."""

  def __init__(self, raises: bool = False) -> None:
    self.session: AcousticSessionBase | None = None
    self.held = False
    self.waiting_once_settled = -1
    self.files: list[str] = []
    self._raises = raises

  def __call__(self, result: object) -> None:
    if not self.files:
      assert self.session is not None
      completion = self.session._resources.file_completion_resources
      assert completion.input_gate is not None
      assert completion.dispatch_queue is not None
      deadline = time.monotonic() + _HELD_WITHIN_S
      while completion.input_gate.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
      self.held = not completion.input_gate.is_set()
      time.sleep(_SETTLE_S)
      self.waiting_once_settled = completion.dispatch_queue.qsize()
    self.files.append(str(result.inputs[0]))  # type: ignore[attr-defined]
    if self._raises:
      raise ValueError("the store is full")


def _run(folder: Path, callback: _Callback) -> dict:
  files = [
    str(write_marked_audio(folder / f"in_{i:02d}.wav", 1, first_marker=i))
    for i in range(_N_FILES)
  ]

  def remember(session: AcousticSessionBase) -> None:
    callback.session = session

  with pytest.MonkeyPatch.context() as patch:
    patch.setattr(resources, "HOLD_INPUT_BYTES", _HOLD_BYTES)
    return run_session_in_thread(
      lambda: fake_encode_session(
        folder,
        n_workers=1,
        backend=WideFakeAcousticBackend,
        on_file_complete=callback,
        keep_result=False,
      ),
      files,
      remember,
      _DEADLINE_S,
    )


@pytest.fixture(scope="module")
def held_run(
  tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[_Callback, dict]]:
  callback = _Callback()
  outcome = _run(tmp_path_factory.mktemp("held"), callback)
  assert outcome["finished"], "the run did not return"
  assert "error" not in outcome, outcome.get("error")
  yield callback, outcome


def test_the_run_reads_no_further_while_the_results_wait(
  held_run: tuple[_Callback, dict],
) -> None:
  callback, _ = held_run

  assert callback.held, "the waiting results never cleared the gate"
  assert callback.waiting_once_settled <= _N_FILES // 2, (
    f"{callback.waiting_once_settled} of {_N_FILES} files waited for the callback"
  )


def test_every_file_reaches_the_callback_once_it_has_caught_up(
  held_run: tuple[_Callback, dict],
) -> None:
  callback, outcome = held_run

  assert len(callback.files) == _N_FILES
  assert sorted(callback.files) == sorted(outcome["result"].inputs)


def test_a_callback_that_raises_while_the_input_is_held_ends_the_run(
  tmp_path: Path,
) -> None:
  callback = _Callback(raises=True)

  outcome = _run(tmp_path, callback)

  assert outcome["finished"], "the run did not return"
  assert callback.held
  error = outcome.get("error")
  assert isinstance(error, RuntimeError), error
  assert isinstance(error.__cause__, ValueError), error.__cause__
