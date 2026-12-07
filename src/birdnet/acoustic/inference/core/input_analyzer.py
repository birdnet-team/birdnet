import ctypes
import os
import queue
import threading
from collections.abc import Callable
from pathlib import Path
from queue import Empty

import numpy as np
import soundfile

import birdnet.acoustic.inference.core.logs as bn_logging
from birdnet.acoustic.inference.core.producer import (
  get_audio_duration_from_sf,
  get_audio_n_samples_from_sf,
  get_sample_rate_from_sf,
  get_sf_info,
)
from birdnet.acoustic.inference.core.shm import RingField
from birdnet.acoustic.inference.core.sync import SharedFlag
from birdnet.utils.dtypes import UIntCType, max_value_for_uint_dtype
from birdnet.utils.segments import get_hop_samples, get_n_segments


class InputAnalyzer:
  def __init__(
    self,
    session_id: str,
    segment_duration_s: float,
    overlap_duration_s: float,
    speed: float,
    rf_segment_indices: RingField,
    max_segment_idx_ptr: UIntCType,
    input_queue: queue.Queue,
    analyzing_result: queue.Queue,
    tot_n_segments: ctypes.c_uint64,
    cancel_event: SharedFlag,
    end_event: SharedFlag,
    start_signal: threading.Event,
    finish_signal: threading.Event,
    report_error: Callable[[BaseException], None] | None = None,
  ) -> None:
    self._logger = bn_logging.get_logger_from_session(session_id, __name__)
    self._report_error = report_error
    self._input_queue = input_queue
    self._segment_duration_s = segment_duration_s
    self._overlap_duration_s = overlap_duration_s
    self._speed = speed
    self._rf_segment_indices = rf_segment_indices
    self._max_segment_idx_ptr = max_segment_idx_ptr
    self._tot_n_segments = tot_n_segments
    self._max_supported_segment_index = (
      max_value_for_uint_dtype(rf_segment_indices.dtype) - 1
    )
    self._analyzing_result = analyzing_result
    self._cancel_event = cancel_event
    self._end_event = end_event
    self._start_signal = start_signal
    self._finish_signal = finish_signal

  def _check_cancel_event(self) -> bool:
    if self._cancel_event.is_set():
      self._log("Received cancel event.")
      return True
    return False

  def _check_end_event(self) -> bool:
    if self._end_event.is_set():
      self._log("Received end event.")
      return True
    return False

  def _log(self, message: str, *args: object) -> None:
    self._logger.debug(f"IA_{os.getpid()}: {message}", *args)

  def __call__(self) -> None:
    try:
      self.run_main_loop()
    except Exception as e:
      self._logger.exception(
        "InputAnalyzer encountered an exception.", exc_info=e, stack_info=True
      )
      self._fail(e)

  def _fail(self, error: BaseException) -> None:
    if self._report_error is not None:
      self._report_error(error)
    self._cancel_event.set()

  def run_main_loop(self) -> None:
    while True:
      self._log("InputAnalyzer waiting for inputs...")
      while True:
        # A wake is not a run start: end() sets every idle start signal so the
        # end event is seen at once, and a cancel can land on the same wake.
        started = self._start_signal.wait(timeout=1.0)
        if self._check_cancel_event():
          return
        if self._check_end_event():
          return
        if started:
          break

      self._start_signal.clear()
      self._log("Received start signal. Starting processing.")
      assert self._tot_n_segments.value == 0
      self.run_main()

      self._log("Set finish signal.")
      self._finish_signal.set()

  def run_main(self) -> None:
    durations: list[float] = []
    current_max_segment_index = 0
    n_segments = 0

    while True:
      try:
        input_data: list[Path] | list[tuple[np.ndarray, int]] = self._input_queue.get(
          block=True, timeout=1.0
        )
        break
      except Empty:
        # it has started, so ending is not possible, only canceling
        if self._check_cancel_event():
          return

    self._log("Received %s inputs to analyze.", len(input_data))

    for input_idx, inp_data in enumerate(input_data):
      if self._check_cancel_event():
        return

      audio_duration_s: float = 0.0
      audio_n_samples = 0
      audio_sample_rate = 0
      if isinstance(inp_data, Path):
        try:
          sf_info = get_sf_info(inp_data)
          audio_duration_s = get_audio_duration_from_sf(sf_info)
          audio_n_samples = get_audio_n_samples_from_sf(sf_info)
          audio_sample_rate = get_sample_rate_from_sf(sf_info)
        except (
          soundfile.LibsndfileError,
          soundfile.SoundFileRuntimeError,
          soundfile.SoundFileError,
        ) as error:
          self._logger.warning(
            f"FA_{os.getpid()}: "
            f"Could not read audio file #{input_idx} '{inp_data.absolute()}': {error}. "
            f"Skipped file.",
          )
        except Exception as error:
          self._logger.warning(
            f"FA_{os.getpid()}: "
            f"Could not read audio file #{input_idx} '{inp_data.absolute()}': {error}. "
            f"Skipped file.",
            exc_info=error,
            stack_info=True,
          )
      else:
        assert isinstance(inp_data, tuple)
        assert len(inp_data) == 2
        assert isinstance(inp_data[0], np.ndarray)
        assert isinstance(inp_data[1], int)
        audio_array, audio_sample_rate = inp_data
        audio_n_samples = audio_array.shape[0]
        audio_duration_s = audio_n_samples / audio_sample_rate

      durations.append(audio_duration_s)

      # Counted as the producer cuts: a count of its own announces segments that
      # never arrive, or too few.
      input_n_segments = 0
      if audio_n_samples > 0:
        input_n_segments = get_n_segments(
          audio_n_samples,
          get_hop_samples(
            self._segment_duration_s, self._overlap_duration_s, audio_sample_rate
          ),
          self._speed,
        )
      input_max_segment_index = input_n_segments - 1
      n_segments += input_n_segments

      if input_max_segment_index > current_max_segment_index:
        if input_max_segment_index > self._max_supported_segment_index:
          inp_path = (
            f"'{inp_data.absolute()}'"
            if isinstance(inp_data, Path)
            else f"<in-memory audio array> at index {input_idx}"
          )
          message = (
            f"Input {inp_path} has a duration of {audio_duration_s / 60:.2f} min and "
            f"contains {input_n_segments} segments, which exceeds the maximum supported"
            f" amount of segments {self._max_supported_segment_index + 1}. "
            f"Please set maximum audio duration."
          )
          self._logger.error(message)
          self._fail(ValueError(message))
          return

        current_max_segment_index = input_max_segment_index
        self._max_segment_idx_ptr.value = current_max_segment_index
    self._tot_n_segments.value = n_segments
    self._log("Putting analyzing result into queue.")
    self._analyzing_result.put(durations, block=True)
    self._log("Done putting analyzing result into queue.")
    self._log("Total duration of all inputs: %.2f h.", sum(durations) / 60**2)
