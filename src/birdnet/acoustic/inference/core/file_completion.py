from __future__ import annotations

import os
import queue
import threading
from collections.abc import Callable

import numpy as np

import birdnet.acoustic.inference.core.logs as bn_logging
from birdnet.acoustic.inference.core.sync import FinishSignal, SharedFlag

# (file_path, tensor_slice_arrays, is_invalid, duration_s)
# ``tensor_slice_arrays`` is a strategy-specific tuple of copied per-file arrays
# (e.g. species ids/probs/masked for predictions, embeddings/mask for encodings).
BuildResultFn = Callable[[object, tuple[np.ndarray, ...], bool, float], object]

# What a waiting file takes besides its arrays. Measured 1.1 KiB a file for
# predictions and 2.1 KiB for embeddings (Windows 11, Python 3.13, numpy 2.4).
_WAITING_FILE_BYTES = 2 * 1024
# Half of it is 21,000 embeddings of 1,280 values, 70 s of work for a callback that
# stores 300 a second.
HOLD_INPUT_BYTES = 256 * 1024**2


class DispatchQueue(queue.Queue):
  """The finished files that wait for the callback, bounded by holding the input.

  At ``hold_bytes`` of waiting results the gate is cleared, and the producers
  start no further batch until the callback has brought them down to half. The
  consumer never waits: stalled, it would leave the workers' blocks to pile up in
  their processes instead. What is in the pipeline when the gate is cleared still
  arrives, so the bound is overshot by that much.

  ``queue.Queue`` calls ``_put`` and ``_get`` under its mutex, so the gate always
  shows the latest count. A cleared gate means waiting results, which is why
  taking them is all that sets it again.
  """

  def __init__(self, gate: FinishSignal, hold_bytes: int) -> None:
    super().__init__()
    self._gate = gate
    self._hold_bytes = hold_bytes
    self._waiting_bytes = 0
    self._holding = False
    gate.set()

  @staticmethod
  def _bytes_of(item: object) -> int:
    if item is None:
      return 0
    assert isinstance(item, tuple)
    arrays: tuple[np.ndarray, ...] = item[1]
    return _WAITING_FILE_BYTES + sum(array.nbytes for array in arrays)

  def _put(self, item: object) -> None:
    super()._put(item)
    self._waiting_bytes += self._bytes_of(item)
    if not self._holding and self._waiting_bytes >= self._hold_bytes:
      self._holding = True
      self._gate.clear()

  def _get(self) -> object:
    item = super()._get()
    self._waiting_bytes -= self._bytes_of(item)
    if self._holding and self._waiting_bytes <= self._hold_bytes // 2:
      self._holding = False
      self._gate.set()
    return item


class FileCompletionDispatcher:
  """Turns per-file completion items into results and invokes the user callback.

  Runs on a dedicated thread in the main process, draining the in-process
  dispatch queue the consumer feeds. Keeping the (potentially heavy) result
  construction and user I/O here — off the consumer's hot path — is what lets
  ``on_file_complete`` stream results without throttling inference.

  Mirrors :class:`ProgressDispatcher`: it loops per run, driven by
  ``start_signal``/``finish_signal``, and exits on ``end_event``.
  """

  def __init__(
    self,
    session_id: str,
    dispatch_queue: queue.Queue,
    callback_fn: Callable[[object], None],
    build_result_fn: BuildResultFn,
    cancel_event: SharedFlag,
    end_event: SharedFlag,
    start_signal: threading.Event,
    finish_signal: threading.Event,
    report_error: Callable[[BaseException], None] | None = None,
  ) -> None:
    self._report_error = report_error
    self._dispatch_queue = dispatch_queue
    self._callback_fn = callback_fn
    self._build_result_fn = build_result_fn
    self._cancel_event = cancel_event
    self._end_event = end_event
    self._start_signal = start_signal
    self._finish_signal = finish_signal
    self._logger = bn_logging.get_logger_from_session(session_id, __name__)

  def _log(self, message: str, *args: object) -> None:
    self._logger.debug(f"FCD_{os.getpid()}: {message}", *args)

  def __call__(self) -> None:
    try:
      self.run_main_loop()
    except Exception as e:
      self._logger.exception(
        "FileCompletionDispatcher encountered an exception.",
        exc_info=e,
        stack_info=True,
      )
      self._fail(e)

  def _fail(self, error: BaseException) -> None:
    if self._report_error is not None:
      self._report_error(error)
    self._cancel_event.set()

  def run_main_loop(self) -> None:
    while True:
      while True:
        # A wake is not a run start: end() sets every idle start signal so the
        # end event is seen at once, and a cancel can land on the same wake.
        started = self._start_signal.wait(timeout=1.0)
        if self._cancel_event.is_set():
          return
        if self._end_event.is_set():
          return
        if started:
          break

      self._start_signal.clear()
      self._log("Received start signal. Dispatching file completions.")
      self.run_main()

      self._log("Set finish signal.")
      self._finish_signal.set()

  def run_main(self) -> None:
    while True:
      try:
        item = self._dispatch_queue.get(timeout=1.0)
      except queue.Empty:
        if self._cancel_event.is_set() or self._end_event.is_set():
          return
        continue

      if item is None:
        # Sentinel: the consumer finished this run.
        return

      file_path, arrays, is_invalid, duration = item
      try:
        result = self._build_result_fn(file_path, arrays, is_invalid, duration)
        self._callback_fn(result)
      except Exception as e:
        self._logger.exception(
          "on_file_complete callback raised; cancelling analysis.",
          exc_info=e,
          stack_info=True,
        )
        self._fail(e)
        # Stop immediately: draining the rest of the queue would re-invoke the
        # failing callback on every remaining file (extra work and log spam)
        # after the run is already being cancelled.
        return
