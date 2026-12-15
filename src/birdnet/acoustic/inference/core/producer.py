from __future__ import annotations

import ctypes
import multiprocessing.synchronize
import os
import time
from collections.abc import Callable, Generator, Iterable
from fractions import Fraction
from functools import partial
from itertools import count, islice
from multiprocessing import Queue, shared_memory
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Semaphore
from pathlib import Path
from queue import Empty
from typing import Any

import numpy as np
import numpy.typing as npt
import soundfile

import birdnet.acoustic.inference.core.logs as bn_logging
from birdnet.acoustic.inference.core.shm import RingField
from birdnet.acoustic.inference.core.sync import (
  ChildSideEvent,
  ChildSideGate,
  ChildToParentQueue,
  CountedSemaphore,
  FailureSlot,
  abandon_queue_feeders,
  acquire_or_give_up_when_cancelled,
)
from birdnet.globals import (
  READABLE_FLAG,
  READING_FLAG,
  WRITABLE_FLAG,
  WRITING_FLAG,
  Float32Array,
  FloatArray,
  IntArray,
)
from birdnet.utils.audio_files import SF_FORMATS
from birdnet.utils.dsp import bandpass_signal, fillup_with_silence
from birdnet.utils.dtypes import UIntCType, max_value_for_uint_dtype
from birdnet.utils.segments import (
  apply_speed_to_samples,
  duration_as_samples,
  get_hop_samples,
  get_n_segments,
  get_segment_start_samples,
)


class Producer(bn_logging.LogableProcessBase):
  def __init__(
    self,
    session_id: str,
    input_queue: Queue,
    batch_size: int,
    n_slots: int,
    rf_file_indices: RingField,
    rf_segment_indices: RingField,
    rf_audio_samples: RingField,
    rf_batch_sizes: RingField,
    rf_flags: RingField,
    sem_free_slots: Semaphore,
    sem_filled_slots: CountedSemaphore,
    max_segment_idx_ptr: UIntCType,
    prod_done_ptr: Synchronized[int],
    end_event: ChildSideEvent,
    start_signal: Semaphore,
    finish_signal: ChildSideEvent,
    n_producers: int,
    prd_ring_access_lock: multiprocessing.synchronize.Lock,
    logging_queue: Queue,
    logging_level: int,
    prod_stats_queue: ChildToParentQueue | None,
    segment_duration_s: float,
    overlap_duration_s: float,
    speed: float,
    target_sample_rate: int,
    cancel_event: ChildSideEvent,
    all_finished: ChildSideEvent,
    use_bandpass: bool,
    bandpass_fmin: int,
    bandpass_fmax: int,
    fmin: int | None,
    fmax: int | None,
    unprocessed_inputs_queue: ChildToParentQueue,
    start_method: str,
    rows_written: ctypes.c_uint64,
    completion_queue: ChildToParentQueue | None = None,
    input_gate: ChildSideGate | None = None,
    failure_slot: FailureSlot | None = None,
  ) -> None:
    super().__init__(
      session_id, __name__, logging_queue, logging_level, start_method, failure_slot
    )
    self._completion_queue = completion_queue
    self._input_gate = input_gate
    self._rows_written = rows_written
    # Duration (s) of the file currently being segmented; reported alongside the
    # per-file completion marker so a single-file result can clamp end times.
    self._current_input_duration_s: float = 0.0
    self._end_event = end_event
    self._all_finished = all_finished
    self._prd_ring_access_lock = prd_ring_access_lock
    self._prod_stats_queue = prod_stats_queue
    self._segment_duration_s = segment_duration_s
    self._overlap_duration_s = overlap_duration_s
    self._target_sample_rate = target_sample_rate
    self._speed = speed
    self._batch_size = batch_size
    self._n_slots = n_slots
    self._sem_free_slots = sem_free_slots
    self._sem_filled_slots = sem_filled_slots
    self._input_queue = input_queue
    self._use_bandpass = use_bandpass
    self._max_segment_idx_ptr = max_segment_idx_ptr
    self._prod_done_ptr = prod_done_ptr
    self._n_producers = n_producers
    self._start_signal = start_signal
    self._finish_signal = finish_signal
    self._unprocessable_inputs: set[int] = set()
    # Duration (s) each input decoded to that ended before its announced length.
    self._decoded_durations: dict[int, float] = {}
    self._unprocessed_inputs_queue = unprocessed_inputs_queue

    if use_bandpass:
      assert bandpass_fmin is not None
      assert bandpass_fmax is not None
      assert 0 <= bandpass_fmin < bandpass_fmax <= target_sample_rate // 2
      self.bandpass_fmin = bandpass_fmin
      self.bandpass_fmax = bandpass_fmax
      self.sig_fmin = fmin
      self.sig_fmax = fmax
    else:
      self.bandpass_fmin = None
      self.bandpass_fmax = None
      self.sig_fmin = None
      self.sig_fmax = None

    self.segment_duration_samples = duration_as_samples(
      segment_duration_s, target_sample_rate
    )

    self._rf_file_indices = rf_file_indices
    self._rf_segment_indices = rf_segment_indices
    self._rf_audio_samples = rf_audio_samples
    self._rf_batch_sizes = rf_batch_sizes
    self._rf_flags = rf_flags

    self._shm_file_indices: shared_memory.SharedMemory | None = None
    self._shm_segment_indices: shared_memory.SharedMemory | None = None
    self._shm_audio_samples: shared_memory.SharedMemory | None = None
    self._shm_batch_sizes: shared_memory.SharedMemory | None = None
    self._shm_ring_flags: shared_memory.SharedMemory | None = None

    self._ring_file_indices: np.ndarray | None = None
    self._ring_segment_indices: np.ndarray | None = None
    self._ring_audio_samples: np.ndarray | None = None
    self._ring_batch_sizes: np.ndarray | None = None
    self._ring_flags: np.ndarray | None = None

    self._max_supported_segment_index = (
      max_value_for_uint_dtype(rf_segment_indices.dtype) - 1
    )

    self._cancel_event = cancel_event

    # Same rule the workers follow (see WorkerBase.__init__): only "fork"
    # children inherit parent state, so only then may logging and the ring
    # buffers be set up here in the parent. Attaching them in the child instead
    # is not fork-safe -- SharedMemory(create=False) calls
    # resource_tracker.register(), which takes a module-level threading lock
    # that CPython does not reinitialize after fork. A child that inherits it
    # held by a thread which no longer exists blocks on the attach forever.
    self._lazy_init = start_method != "fork"

    if not self._lazy_init:
      self._init_logging()
      self._load_ring_buffers()

  def _load_ring_buffers(self) -> None:
    self._log("Attaching ring buffers...")
    self._shm_file_indices, self._ring_file_indices = (
      self._rf_file_indices.attach_and_get_array()
    )
    self._shm_segment_indices, self._ring_segment_indices = (
      self._rf_segment_indices.attach_and_get_array()
    )
    self._shm_audio_samples, self._ring_audio_samples = (
      self._rf_audio_samples.attach_and_get_array()
    )
    self._shm_batch_sizes, self._ring_batch_sizes = (
      self._rf_batch_sizes.attach_and_get_array()
    )
    self._shm_ring_flags, self._ring_flags = self._rf_flags.attach_and_get_array()
    self._log("Attached ring buffers.")

  def get_segments_from_input(
    self, input_idx: int, inp_data: Path | tuple[np.ndarray, int]
  ) -> Generator[tuple[int, Float32Array], None, None]:
    audio_n_samples: int = 0
    audio_sample_rate: int = 0
    self._current_input_duration_s = 0.0

    if isinstance(inp_data, Path):
      read_file_successfully = False
      try:
        sf_info = get_sf_info(inp_data)
        audio_n_samples = get_audio_n_samples_from_sf(sf_info)
        audio_sample_rate = get_sample_rate_from_sf(sf_info)
        read_file_successfully = True
      except (
        soundfile.LibsndfileError,
        soundfile.SoundFileRuntimeError,
        soundfile.SoundFileError,
      ) as error:
        self._logger.warning(
          f"FA_{os.getpid()}: "
          f"Could not read audio file #{input_idx} '{inp_data.absolute()}': {error}. "
          f"Skipping file.",
        )
      except Exception as error:
        self._logger.warning(
          f"FA_{os.getpid()}: "
          f"Could not read audio file #{input_idx} '{inp_data.absolute()}': {error}. "
          f"Skipping file.",
          exc_info=error,
          stack_info=True,
        )

      if not read_file_successfully:
        self._unprocessable_inputs.add(input_idx)
        return
    else:
      assert isinstance(inp_data, tuple)
      assert len(inp_data) == 2
      assert isinstance(inp_data[0], np.ndarray)
      assert isinstance(inp_data[1], int)
      audio_array, audio_sample_rate = inp_data
      audio_n_samples = audio_array.shape[0]

    assert audio_sample_rate > 0

    audio_duration_s = audio_n_samples / audio_sample_rate
    self._current_input_duration_s = audio_duration_s

    file_n_segments = get_n_segments(
      audio_n_samples,
      get_hop_samples(
        self._segment_duration_s, self._overlap_duration_s, audio_sample_rate
      ),
      self._speed,
    )
    file_max_segment_index = file_n_segments - 1

    if file_max_segment_index > self._max_segment_idx_ptr.value:
      if file_max_segment_index > self._max_supported_segment_index:
        inp_path = (
          f"#{input_idx} '{inp_data.absolute()}'"
          if isinstance(inp_data, Path)
          else f"<in-memory audio array> at index {input_idx}"
        )
        self._logger.error(
          f"Input {inp_path} has a duration of {audio_duration_s / 60:.2f} min and "
          f"contains {file_n_segments} segments, which exceeds the maximum supported "
          f"amount of segments {self._max_supported_segment_index + 1}. "
          f"Please set maximum audio duration."
        )
        # Same outcome as the input analyzer's check: a bare return would
        # report the input as valid with zero segments.
        self._unprocessable_inputs.add(input_idx)
        self._cancel_event.set()
        return
      self._max_segment_idx_ptr.value = file_max_segment_index

    segments: Generator[Float32Array, None, None]
    if isinstance(inp_data, Path):
      try:
        segments = get_file_segments_with_overlap(
          inp_data,
          audio_n_samples=audio_n_samples,
          sample_rate=audio_sample_rate,
          segment_duration_s=self._segment_duration_s,
          overlap_duration_s=self._overlap_duration_s,
          speed=self._speed,
          target_sample_rate=self._target_sample_rate,
          on_early_end=partial(self._note_early_end, input_idx, audio_sample_rate),
        )
      except (
        soundfile.LibsndfileError,
        soundfile.SoundFileRuntimeError,
        soundfile.SoundFileError,
      ) as error:
        self._logger.warning(
          f"FA_{os.getpid()}: "
          f"Could not read file #{input_idx} '{inp_data.absolute()}': {error}. "
          f"Skipping file.",
        )
        self._unprocessable_inputs.add(input_idx)
        return
      except ValueError as error:
        self._logger.warning(
          f"FA_{os.getpid()}: "
          f"Could not process file #{input_idx} '{inp_data.absolute()}': {error}. "
          f"Skipping file.",
        )
        self._unprocessable_inputs.add(input_idx)
        return
      except Exception as error:
        self._logger.warning(
          f"FA_{os.getpid()}: "
          f"Could not process file #{input_idx} '{inp_data.absolute()}': {error}. "
          f"Skipping file.",
          exc_info=error,
          stack_info=True,
        )
        self._unprocessable_inputs.add(input_idx)
        return
    else:
      assert isinstance(inp_data, tuple)
      assert len(inp_data) == 2
      assert isinstance(inp_data[0], np.ndarray)
      assert isinstance(inp_data[1], int)

      audio_array, audio_sample_rate = inp_data
      try:
        segments = get_data_segments_with_overlap(
          audio_array,
          audio_sample_rate,
          segment_duration_s=self._segment_duration_s,
          overlap_duration_s=self._overlap_duration_s,
          speed=self._speed,
          target_sample_rate=self._target_sample_rate,
        )
      except ValueError as error:
        self._logger.warning(
          f"FA_{os.getpid()}: Could not process data at index {input_idx}: {error}. "
          f"Skipping it.",
        )
        self._unprocessable_inputs.add(input_idx)
        return

    # Pad the last segment with silence to the full segment length.
    segments = (
      fillup_with_silence(segment, self.segment_duration_samples)
      for segment in segments
    )

    if self._use_bandpass:
      assert self.bandpass_fmin is not None
      assert self.bandpass_fmax is not None
      assert self.sig_fmin is not None
      assert self.sig_fmax is not None

      segments = (
        bandpass_signal(
          segment,
          self._target_sample_rate,
          self.bandpass_fmin,
          self.bandpass_fmax,
          self.sig_fmin,
          self.sig_fmax,
        )
        for segment in segments
      )

    n_segments = 0
    for segment in segments:
      yield n_segments, segment
      n_segments += 1

    if n_segments < file_n_segments and isinstance(inp_data, Path):
      self._logger.warning(
        f"FA_{os.getpid()}: "
        f"File #{input_idx} '{inp_data.absolute()}' holds less audio than its "
        f"length of {audio_duration_s:.2f} s says: it ended after {n_segments} of "
        f"{file_n_segments} segments.",
      )

  def _note_early_end(self, input_idx: int, sample_rate: int, n_decoded: int) -> None:
    self._current_input_duration_s = n_decoded / sample_rate
    self._decoded_durations[input_idx] = self._current_input_duration_s

  def get_segments_from_files(
    self,
  ) -> Generator[tuple[int, int, Float32Array], None, None]:
    while True:
      if self._check_cancel_event():
        return

      while True:
        try:
          input_queue_entry = self._input_queue.get(block=True, timeout=1.0)
          break
        except Empty:
          if self._check_cancel_event():
            return

      poison_pill = input_queue_entry is None
      if poison_pill:
        self._log("Received poison pill. Exiting.")
        break
      assert isinstance(input_queue_entry, tuple)
      input_index, inp_data = input_queue_entry

      n_emitted = 0
      for segment_index, segment in self.get_segments_from_input(input_index, inp_data):
        n_emitted += 1
        yield input_index, segment_index, segment

      if self._completion_queue is not None:
        # Emitted after the file's last segment has entered the pipeline. The
        # consumer waits until it has written this many segments before firing
        # the completion callback. Invalid files (n_emitted may be 0 or partial)
        # are reported as such and handled as zero-detection by the consumer.
        is_invalid = input_index in self._unprocessable_inputs
        self._completion_queue.put(
          (input_index, n_emitted, is_invalid, self._current_input_duration_s)
        )

  @property
  def _pid(self) -> int:
    return os.getpid()

  def _iter_files(self) -> None:
    start_time = time.perf_counter()
    buffer_input = self.get_segments_from_files()

    batches = itertools_batched(buffer_input, self._batch_size)

    while True:
      if self._input_gate is not None:
        while not self._input_gate.wait(timeout=1.0):
          if self._check_cancel_event():
            return

      perf_c = time.perf_counter()
      while not self._sem_free_slots.acquire(timeout=1.0):
        if self._check_cancel_event():
          return
      wait_time_for_free_slot = time.perf_counter() - perf_c

      self._log(
        "Producer acquired FREE. Free slots remaining: %s; Filled slots: %s",
        self._sem_free_slots,
        self._sem_filled_slots,
      )

      if self._check_cancel_event():
        return

      perf_c = time.perf_counter()
      try:
        batch = next(batches)
      except StopIteration:
        self._log("No more batches to process. Exiting.")
        self._sem_free_slots.release()
        break
      batch_loading_duration = time.perf_counter() - perf_c

      b_file_indices, b_segment_indices, b_audio_samples = zip(*batch, strict=False)
      max_segment_index = max(b_segment_indices)
      if max_segment_index > self._max_supported_segment_index:
        self._logger.error(
          f"Chunk index {max_segment_index} exceeds maximum supported segment index "
          f"{self._max_supported_segment_index}. Please set maximum audio duration. "
          f"Cancelling proceessing."
        )
        self._cancel_event.set()
        return

      assert self._ring_flags is not None

      claimed_flag = None
      claimed_slot = None

      perf_c = time.perf_counter()
      # Never a plain ``with``: the holder of this lock can be killed mid-scan,
      # and the lock is then held for good on every platform (see
      # acquire_or_give_up_when_cancelled).
      if not acquire_or_give_up_when_cancelled(
        self._prd_ring_access_lock, self._cancel_event
      ):
        self._log("Gave up waiting for the ring lock; the run was cancelled.")
        return
      try:
        for current_slot in range(self._n_slots):
          current_slot_flag = self._ring_flags[current_slot]
          if current_slot_flag == WRITABLE_FLAG:
            claimed_slot = current_slot
            claimed_flag = current_slot_flag
            if claimed_flag == WRITABLE_FLAG:
              self._ring_flags[claimed_slot] = WRITING_FLAG
              break
          else:
            assert current_slot_flag in (
              READABLE_FLAG,
              READING_FLAG,
              WRITING_FLAG,
            )
      finally:
        self._prd_ring_access_lock.release()
      free_slot_search_time = time.perf_counter() - perf_c

      if claimed_slot is None:
        raise AssertionError(
          "No free slot found in the ring buffer but sem_free was available!"
        )
      assert claimed_flag == WRITABLE_FLAG

      self._log("Acquired WRITING_FLAG for slot %s.", claimed_slot)

      if self._check_cancel_event():
        return

      perf_c = time.perf_counter()
      self._write_batch_to_slot(
        claimed_slot, b_file_indices, b_segment_indices, b_audio_samples
      )
      flush_duration = time.perf_counter() - perf_c

      self._ring_flags[claimed_slot] = READABLE_FLAG
      self._sem_filled_slots.release()
      self._rows_written.value += len(b_file_indices)

      self._log(
        "Producer released FILL. Free slots remaining: %s; Filled slots: %s",
        self._sem_free_slots,
        self._sem_filled_slots,
      )

      if self._prod_stats_queue is not None:
        now = time.perf_counter()
        process_total_duration = now - start_time
        n = len(b_file_indices)
        self._prod_stats_queue.put(
          (
            self._pid,
            process_total_duration,
            batch_loading_duration,
            wait_time_for_free_slot,
            free_slot_search_time,
            flush_duration,
            n,
          )
        )

    self._unprocessed_inputs_queue.put(
      (self._unprocessable_inputs, self._decoded_durations), block=True
    )
    self._unprocessable_inputs = set()
    self._decoded_durations = {}

    self._log(
      "Finished processing files. Total time: %.2f seconds.",
      time.perf_counter() - start_time,
    )

  def _check_cancel_event(self) -> bool:
    if self._parent_is_gone():
      return True
    if self._cancel_event.is_set():
      self._log("Received cancel event.")
      return True
    return False

  def _check_end_event(self) -> bool:
    if self._end_event.is_set():
      self._log("Received end event.")
      return True
    return False

  def _write_batch_to_slot(
    self,
    claimed_slot: int,
    batch_file_indices: tuple[int, ...],
    batch_segment_indices: tuple[int, ...],
    batch_audio_samples: tuple[Float32Array, ...],
  ) -> None:
    assert self._ring_audio_samples is not None
    assert self._ring_file_indices is not None
    assert self._ring_segment_indices is not None
    assert self._ring_batch_sizes is not None

    current_batch_size = len(batch_audio_samples)
    assert len(batch_file_indices) == current_batch_size
    assert len(batch_segment_indices) == current_batch_size
    assert 0 <= claimed_slot < self._n_slots
    assert current_batch_size <= self._batch_size
    self._ring_file_indices[claimed_slot, :current_batch_size] = np.asarray(
      batch_file_indices, self._ring_file_indices.dtype
    )
    assert max(batch_segment_indices) < max_value_for_uint_dtype(
      self._ring_segment_indices.dtype
    )
    assert min(batch_segment_indices) >= 0
    self._ring_segment_indices[claimed_slot, :current_batch_size] = np.asarray(
      batch_segment_indices, self._ring_segment_indices.dtype
    )

    np.stack(
      batch_audio_samples,
      0,
      out=self._ring_audio_samples[claimed_slot, :current_batch_size],
    )
    self._ring_batch_sizes[claimed_slot] = current_batch_size

    self._log(
      "Flushed batch to shared memory on slot %s, batch size %s. Chunk indices: %s",
      claimed_slot,
      current_batch_size,
      batch_segment_indices,
    )

  def _log(self, message: str, *args: object) -> None:
    self._logger.debug(f"P_{os.getpid()}: {message}", *args)

  def __call__(self) -> None:
    if self._lazy_init:
      self._init_logging()

    try:
      if self._lazy_init:
        self._load_ring_buffers()

      self._run_main_loop()
    except Exception as e:
      self._logger.exception(
        "Producer encountered an exception.", exc_info=e, stack_info=True
      )
      self._report_failure(e)
      self._cancel_event.set()

    # After a cancel, or once the parent is gone, nothing reads these queues;
    # drop any buffered stats/markers so this process can exit without blocking
    # on its feeder threads (see abandon_queue_feeders).
    if self._parent_is_gone() or self._cancel_event.is_set():
      abandon_queue_feeders(
        self._prod_stats_queue,
        self._unprocessed_inputs_queue,
        self._completion_queue,
      )

    self._uninit_logging()

    # Last, and only now that the handler is gone: see _abandon_logging_feeder.
    self._abandon_logging_feeder()

  def _run_main_loop(self) -> None:
    while True:
      self._log("Waiting for start signal...")
      while True:
        # A wake is not a run start: end() releases every idle wait so the
        # end event is seen at once, and a cancel can land on the same wake.
        started = self._start_signal.acquire(timeout=1.0)
        if self._check_cancel_event():
          return
        if self._check_end_event():
          return
        if started:
          break

      self._log("Received start signal. Starting processing.")
      self._run_main()

      self._log("Set finish signal.")
      self._finish_signal.set()

  def _run_main(self) -> None:
    if self._check_cancel_event():
      return

    self._iter_files()
    self._log("Itered all files.")

    if self._check_cancel_event():
      return

    # Same reasoning as the ring lock: a producer killed inside this counter's
    # lock would leave every other producer here for the rest of the run.
    if not acquire_or_give_up_when_cancelled(
      self._prod_done_ptr.get_lock(), self._cancel_event
    ):
      self._log("Gave up waiting for the producer counter; the run was cancelled.")
      return
    try:
      self._prod_done_ptr.value = self._prod_done_ptr.value + 1
      self._log("Set prod_done_ptr to %s.", self._prod_done_ptr.value)
      is_last_producer = self._prod_done_ptr.value == self._n_producers
    finally:
      self._prod_done_ptr.get_lock().release()

    if is_last_producer:
      self._log("Last producer finished.")
      self._all_finished.set()
      # A parked worker cannot observe this event: a semaphore wait is not
      # interruptible. Hand it a permit instead; each worker passes one on.
      self._sem_filled_slots.release()
      assert_queue_is_empty(self._input_queue)


def get_sf_info(audio_path: Path) -> soundfile._SoundFileInfo:
  """
  Returns the soundfile info of the audio file.
  """
  assert audio_path.is_file()
  assert audio_path.suffix.upper() in SF_FORMATS
  sf_info = soundfile.info(audio_path)
  return sf_info


def get_audio_duration_from_sf(sf_info: soundfile._SoundFileInfo) -> float:
  result = get_audio_n_samples_from_sf(sf_info) / get_sample_rate_from_sf(sf_info)
  return result


def get_audio_n_samples_from_sf(sf_info: soundfile._SoundFileInfo) -> int:
  result = int(sf_info.frames)
  return result


def get_sample_rate_from_sf(sf_info: soundfile._SoundFileInfo) -> int:
  result = int(sf_info.samplerate)
  return result


def get_file_segments_with_overlap(
  audio_path: Path,
  audio_n_samples: int,
  sample_rate: int,
  segment_duration_s: float,
  overlap_duration_s: float,
  speed: float,
  target_sample_rate: int,
  on_early_end: Callable[[int], None] | None = None,
) -> Generator[Float32Array, None, None]:
  """Load audio in overlapping segments with optional speed change.

  speed:
    Speed factor for audio playback. Values < 1.0 slow down the audio,
    values > 1.0 speed it up.

  segment_duration_s, overlap_duration_s:
    Refer to the *speed-adjusted* playback domain. For example, with
    segment_duration_s=3 and target_sample_rate=48000, each yielded
    segment will have 3 * 48000 samples, independent of the speed
    setting. Changing speed only changes how many segments are produced.

  on_early_end:
    Called with the number of samples the file holds when that is below
    audio_n_samples.
  """
  assert audio_path.is_file()
  assert audio_path.suffix.upper() in SF_FORMATS

  with ContinuousSoundFile(audio_path) as audio_file:
    segments = get_segments_with_overlap(
      audio_n_samples,
      sample_rate,
      SequentialFileReader(audio_file),
      segment_duration_s=segment_duration_s,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      target_sample_rate=target_sample_rate,
      on_early_end=on_early_end,
    )

    yield from segments


class ContinuousSoundFile(soundfile.SoundFile):
  """A file opened for reading whose decoder runs on from one read to the next.

  python-soundfile seeks to the position a read has reached after every read.
  An MP3 decoder starts anew on a seek, without the frames before it that the
  next ones build on: with small frames (8 kbit/s at 16 kHz) up to 0.3 s after
  every read then decode wrong.
  """

  def seek(self, frames: int, whence: int = soundfile.SEEK_SET) -> int:
    if whence == soundfile.SEEK_SET and frames == self.tell():
      return frames
    position: int = super().seek(frames, whence)
    return position


class SequentialFileReader:
  """Reads the ``[start, end)`` windows of one open file, front to back.

  Windows arrive in increasing order and may overlap earlier ones; the frames
  still held are reused, so only new frames are decoded. A window that starts
  after them is reached by reading on, as a seek starts an MP3 decoder anew
  (see `ContinuousSoundFile`).
  Reopening the file and seeking to every window instead costs an MP3 a scan
  from the start of the file (libsndfile has no seek index for it): 70 ms per
  3 s window of a 60 min file, i.e. quadratic in the file's duration.
  """

  def __init__(self, audio_file: soundfile.SoundFile) -> None:
    self._file = audio_file
    self._frames: npt.NDArray = np.empty(
      (0, audio_file.channels) if audio_file.channels > 1 else 0, dtype=np.float32
    )
    self._frames_start = 0

  def __call__(self, start_samples: int, end_samples: int) -> Float32Array:
    assert 0 <= start_samples < end_samples
    frames_end = self._frames_start + len(self._frames)
    if not self._frames_start <= start_samples <= frames_end:
      if start_samples > frames_end:
        self._read_on(start_samples - frames_end, end_samples - start_samples)
      else:
        self._file.seek(start_samples)
      self._frames = self._frames[:0]
      self._frames_start = start_samples
      frames_end = start_samples

    kept = self._frames[start_samples - self._frames_start :]
    if end_samples > frames_end:
      new = self._file.read(end_samples - frames_end, dtype="float32")
      kept = np.concatenate((kept, new)) if len(kept) > 0 else new
    self._frames = kept
    self._frames_start = start_samples

    window = kept[: end_samples - start_samples]
    mono = convert_to_mono(window)
    # The buffer is reused for the next window, so hand out a copy.
    return mono.copy() if mono is window else mono

  def _read_on(self, n_frames: int, piece_frames: int) -> None:
    """Decodes the next frames and drops them, a piece at a time."""
    while n_frames > 0:
      n_read = len(self._file.read(min(n_frames, piece_frames), dtype="float32"))
      if n_read == 0:
        # The file has ended.
        return
      n_frames -= n_read


def get_data_segments_with_overlap(
  audio_array: npt.NDArray,
  sample_rate: int,
  segment_duration_s: float,
  overlap_duration_s: float,
  speed: float,
  target_sample_rate: int,
) -> Generator[Float32Array, None, None]:
  audio_n_samples = audio_array.shape[0]
  read_method = partial(read_data_in_mono, audio_data=audio_array)

  segments = get_segments_with_overlap(
    audio_n_samples,
    sample_rate,
    read_method,
    segment_duration_s=segment_duration_s,
    overlap_duration_s=overlap_duration_s,
    speed=speed,
    target_sample_rate=target_sample_rate,
  )

  yield from segments


def get_segments_with_overlap(
  audio_n_samples: int,
  audio_sr: int,
  audio_read_fn: Callable[[int, int], Float32Array],
  segment_duration_s: float,
  overlap_duration_s: float,
  speed: float,
  target_sample_rate: int,
  on_early_end: Callable[[int], None] | None = None,
) -> Generator[Float32Array, None, None]:
  assert audio_sr > 0
  assert audio_n_samples >= 0
  assert target_sample_rate > 0

  if audio_n_samples == 0:
    return

  n_samples_orig_seg = duration_as_samples(segment_duration_s, audio_sr)
  hop_samples = get_hop_samples(segment_duration_s, overlap_duration_s, audio_sr)
  n_samples_target_seg = duration_as_samples(segment_duration_s, target_sample_rate)

  if not 1 / round(segment_duration_s * audio_sr) <= speed:
    raise ValueError(
      f"for sample rate {audio_sr} and segment duration of {segment_duration_s} "
      f"parameter speed must be >= {1 / round(segment_duration_s * audio_sr)}"
    )

  if not speed <= audio_n_samples:
    raise ValueError(
      f"for audio with {audio_n_samples} samples parameter speed must be <= "
      f"{audio_n_samples}"
    )

  # Known once a read returned fewer samples than its window.
  n_decoded: int | None = None
  for segment_index, (
    start_samples_scaled,
    end_samples_scaled,
    target_n_samples,
  ) in enumerate(
    get_segments_with_overlap_samples(
      audio_n_samples,
      segment_samples=n_samples_orig_seg,
      hop_samples=hop_samples,
      speed=speed,
    )
  ):
    if n_decoded is not None and start_samples_scaled >= n_decoded:
      # Not read: the input has ended before this window.
      return
    audio = audio_read_fn(start_samples_scaled, end_samples_scaled)
    assert audio.dtype == np.float32

    if len(audio) < end_samples_scaled - start_samples_scaled:
      # The input holds fewer samples than announced (libsndfile estimates the
      # length of an MP3 without a Xing header from the file size, tags
      # included). From here on it is cut as an input of the length it has.
      n_decoded = start_samples_scaled + len(audio)
      if on_early_end is not None:
        on_early_end(n_decoded)
      target_n_samples = apply_speed_to_samples(
        n_decoded, 1 / speed
      ) - get_segment_start_samples(segment_index, hop_samples)
      if len(audio) == 0 or target_n_samples <= 0:
        return

    audio = resample_array_by_stretching(audio, target_n_samples)
    if target_n_samples == n_samples_orig_seg:
      # Rounded at two sample rates, a full segment can resample a few samples
      # off the model's input width (48001 instead of 48000 from 11025 Hz at
      # 1.5 s); resampling to the width directly keeps it exact.
      audio = resample_array_by_stretching(audio, n_samples_target_seg)
    else:
      audio = resample_array_by_sr(audio, audio_sr, target_sample_rate)
    yield audio


def get_segments_with_overlap_samples(
  n_samples: int,
  segment_samples: int,
  *,
  hop_samples: Fraction | int,
  speed: float = 1.0,
) -> Generator[tuple[int, int, int], None, None]:
  """
  returns tuples of (start_samples_scaled, end_samples_scaled, target_n_samples)
  samples lie in range [0, n_samples]
  target_n_samples is the number of samples after speed adjustment
  hop_samples is the exact hop on the sped-up axis, see get_hop_samples
  """
  assert 1 / segment_samples <= speed <= n_samples
  assert hop_samples > 0

  n_samples_orig = n_samples
  n_samples_orig_scaled = apply_speed_to_samples(n_samples_orig, 1 / speed)

  # Each cut in the file is scaled from its cut on the sped-up axis, which starts
  # at the sample nearest to the segment's reported time. The cuts are the ones
  # get_n_segments counts.
  for segment_index in count():
    start_samples_orig = get_segment_start_samples(segment_index, hop_samples)
    if start_samples_orig >= n_samples_orig_scaled:
      break
    end_samples_orig = min(start_samples_orig + segment_samples, n_samples_orig_scaled)

    start_samples_scaled = min(
      apply_speed_to_samples(start_samples_orig, speed), n_samples_orig - 1
    )
    if end_samples_orig == n_samples_orig_scaled:
      end_samples_scaled = n_samples_orig
    else:
      end_samples_scaled = min(
        apply_speed_to_samples(end_samples_orig, speed), n_samples_orig
      )
    assert start_samples_scaled < end_samples_scaled

    target_n_samples = end_samples_orig - start_samples_orig

    yield start_samples_scaled, end_samples_scaled, target_n_samples


def resample_array_by_sr(
  array: npt.NDArray, sample_rate: int, target_sample_rate: int
) -> npt.NDArray:
  assert len(array.shape) == 1
  assert sample_rate > 0
  assert target_sample_rate > 0

  if sample_rate == target_sample_rate:
    return array

  dur_seconds = len(array) / sample_rate
  target_sample_count = round(dur_seconds * target_sample_rate)

  from scipy.signal import resample

  array_resampled: npt.NDArray = resample(array, target_sample_count)
  assert array_resampled.dtype == array.dtype
  return array_resampled


def resample_array_by_stretching(
  array: npt.NDArray, target_n_samples: int
) -> npt.NDArray:
  assert len(array.shape) == 1

  if len(array) == target_n_samples:
    return array

  from scipy.signal import resample

  array_resampled: npt.NDArray = resample(array, target_n_samples)
  assert array_resampled.dtype == array.dtype
  return array_resampled


def read_data_in_mono(
  start_samples: int,
  end_samples: int,
  audio_data: npt.NDArray,
) -> Float32Array:
  assert 0 <= start_samples < end_samples <= audio_data.shape[0]
  if audio_data.ndim not in (1, 2):
    raise ValueError(
      f"Audio data must be 1-D or 2-D, got {audio_data.ndim} dimensions."
    )
  audio = audio_data[start_samples:end_samples]
  audio = to_float32(audio)
  return convert_to_mono(audio)


def to_float32(audio: IntArray | FloatArray) -> Float32Array:
  """
  Convert integer or floating audio arrays to float32.
  """
  if np.issubdtype(audio.dtype, np.floating):
    return np.asarray(audio, dtype=np.float32)

  if np.issubdtype(audio.dtype, np.integer):
    info = np.iinfo(audio.dtype)  # type: ignore
    # scale e.g., int 16: −32768 ... 32767 -> take 32768
    scale = max(abs(info.min), abs(info.max))
    return audio.astype(np.float32) / float(scale)

  raise ValueError(f"Unsupported dtype: {audio.dtype}")


def read_file_in_mono(
  start_samples: int,
  end_samples: int,
  audio_path: Path,
) -> Float32Array:
  assert audio_path.is_file()
  assert audio_path.suffix.upper() in SF_FORMATS
  assert 0 <= start_samples < end_samples

  audio, _ = soundfile.read(
    audio_path, start=start_samples, stop=end_samples, dtype="float32"
  )

  if audio.ndim not in (1, 2):
    raise ValueError(
      f"Audio read from '{audio_path}' must be 1-D or 2-D, got {audio.ndim} dimensions."
    )

  return convert_to_mono(audio)


def convert_to_mono(
  audio_data: npt.NDArray,
) -> Float32Array:
  if audio_data.ndim == 2:
    n_channels = audio_data.shape[1]
    if not n_channels > 1:
      raise ValueError(
        f"2-D audio data must have more than one channel, got {n_channels}."
      )
    result: Float32Array = np.mean(audio_data, axis=1, dtype=np.float32)
    return result
  else:
    assert audio_data.ndim == 1
    return audio_data


def assert_queue_is_empty(queue: Queue) -> None:
  # qsize() doesn't work on macOS
  try:
    queue.get_nowait()
    raise AssertionError("Queue is not empty!")
  except Empty:
    pass


def itertools_batched(iterable: Iterable, n: int) -> Generator[Any, None, None]:
  # Backport of itertools.batched (Python 3.12+).
  if n < 1:
    raise ValueError("n must be at least one")
  iterator = iter(iterable)
  while batch := tuple(islice(iterator, n)):
    yield batch
