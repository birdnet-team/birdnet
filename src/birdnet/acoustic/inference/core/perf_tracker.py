from __future__ import annotations

import ctypes
import datetime
import math
import os
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import Queue, shared_memory
from multiprocessing.synchronize import Semaphore
from queue import Empty

import numpy as np
import psutil

import birdnet.acoustic.inference.core.logs as bn_logging
from birdnet.acoustic.inference.core.shm import RingField
from birdnet.acoustic.inference.core.sync import (
  ChildSideEvent,
  ChildToParentQueue,
  CountedSemaphore,
  FailureSlot,
  SharedFlag,
  abandon_queue_feeders,
  readable,
)
from birdnet.globals import READABLE_FLAG, READING_FLAG, WRITABLE_FLAG

# Pause between the drains that wait for stats trailing the end-of-run token.
_LATE_STATS_POLL_S = 0.02


@dataclass
class PerformanceTrackingResult:
  worker_speed_xrt: float
  worker_speed_xrt_max: float
  worker_avg_wall_time_s: float
  total_segments_processed: int
  total_batches_processed: int
  n_usage_recordings: int

  max_memory_usages_MiB: float
  avg_memory_usages_MiB: float

  max_cpu_usages_pct: float
  avg_cpu_usages_pct: float

  avg_free_slots: float
  avg_busy_slots: float
  avg_preloaded_slots: float
  avg_busy_workers: float

  avg_wait_time_ms: float


class ValueTracker:
  def __init__(self, n_last: int) -> None:
    self._values = deque(maxlen=n_last)
    self._avg_val = 0
    self._max_val = 0
    self._n_vals = 0

  def add_value(self, val: float | np.floating) -> None:
    val = float(val)
    self._values.append(val)
    self._max_val = max(self._max_val, val) if self._n_vals > 0 else val
    self._avg_val = (
      (self._avg_val * self._n_vals + val) / (self._n_vals + 1)
      if self._n_vals > 0
      else val
    )

    self._n_vals += 1

  def reset(self) -> None:
    self._values.clear()
    self._avg_val = 0
    self._max_val = 0
    self._n_vals = 0

  @property
  def avg_val(self) -> float:
    return self._avg_val

  @property
  def max_val(self) -> float:
    return self._max_val

  @property
  def n_vals(self) -> int:
    return self._n_vals

  @property
  def last_val(self) -> float:
    assert len(self._values) > 0
    return self._values[-1]

  @property
  def median_val(self) -> float:
    if len(self._values) == 0:
      return np.nan
    return float(np.median(self._values))


class PerformanceTracker(bn_logging.LogableProcessBase):
  def __init__(
    self,
    session_id: str,
    pred_dur_queue: Queue,
    prod_stats_queue: Queue,
    callback_queue: ChildToParentQueue | None,
    processing_finished: Semaphore,
    update_interval: float,
    n_workers: int,
    logging_queue: Queue,
    logging_level: int,
    perf_res: ChildToParentQueue,
    sem_active_workers: CountedSemaphore,
    sem_filled_slots: CountedSemaphore,
    segment_size_s: float,
    parent_process_id: int,
    rf_flags: RingField,
    tot_n_segments_ptr: ctypes.c_uint64,
    cancel_event: ChildSideEvent,
    end_event: ChildSideEvent,
    start_signal: Semaphore,
    finish_signal: ChildSideEvent,
    start: float,
    start_method: str,
    failure_slot: FailureSlot | None = None,
  ) -> None:
    super().__init__(
      session_id, __name__, logging_queue, logging_level, start_method, failure_slot
    )

    n_last_batch_stats = 10
    n_last_seconds_live_stats = 5.0
    n_last_live_stats = math.ceil(n_last_seconds_live_stats / update_interval)

    self._sem_filled_slots = sem_filled_slots
    self._processing_finished = processing_finished
    self._n_workers = n_workers
    self._prd_stats_queue = prod_stats_queue
    self._perf_res = perf_res
    self._wkr_stats_queue = pred_dur_queue
    self._callback_queue = callback_queue

    self._sem_active_workers = sem_active_workers
    self._update_every = update_interval
    self._segment_size_s = segment_size_s

    self._parent_process_id = parent_process_id
    self._parent_process: psutil.Process | None = None
    self._rf_flags = rf_flags
    self._shm_ring_flags: shared_memory.SharedMemory | None = None
    self._ring_flags: np.ndarray | None = None
    self._tot_n_segments_ptr = tot_n_segments_ptr
    self._cancel_event = cancel_event

    self._wkr_wall_times = {}
    self._wkr_total_segments_processed = 0
    self._wkr_1_wait_dur_for_filled_slot_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_2_search_dur_for_filled_slot_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_3_get_job_dur_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_4_copy_to_device_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_5_inference_dur_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_6_add_to_queue_dur_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_busy_tracker = ValueTracker(n_last_live_stats)
    self._wkr_speed_xrt_tracker = ValueTracker(n_last_live_stats)
    self._wkr_speed_seg_per_s_tracker = ValueTracker(n_last_live_stats)

    self._prd_wall_times = {}
    self._prd_total_segments_processed = 0
    self._prd_1_batch_loading_dur_tracker = ValueTracker(n_last_batch_stats)
    self._prd_2_wait_dur_free_slot_tracker = ValueTracker(n_last_batch_stats)
    self._prd_3_free_slot_search_dur_tracker = ValueTracker(n_last_batch_stats)
    self._prd_4_flush_dur_tracker = ValueTracker(n_last_batch_stats)
    self._prd_speed_xrt_tracker = ValueTracker(n_last_live_stats)
    self._prd_speed_seg_per_s_tracker = ValueTracker(n_last_live_stats)

    self._cpu_usage_tracker = ValueTracker(n_last_live_stats)
    self._memory_usage_MiB_tracker = ValueTracker(n_last_live_stats)

    self._rng_free_slots_tracker = ValueTracker(n_last_live_stats)
    self._rng_busy_slots_tracker = ValueTracker(n_last_live_stats)
    self._rng_preloaded_slots_tracker = ValueTracker(n_last_live_stats)

    self._sem_filled_tracker = ValueTracker(n_last_live_stats)
    self._end_event = end_event
    self._start_signal = start_signal
    self._finish_signal = finish_signal
    self._start = start

    # Same rule the producers and workers follow: only "fork" children inherit
    # parent state, so only then may logging and the ring flags be set up here
    # in the parent. Attaching in the child instead is not fork-safe -- see
    # Producer.__init__ for why resource_tracker.register() can wedge it.
    self._lazy_init = start_method != "fork"

    if not self._lazy_init:
      self._init_logging()
      self._load_ring_buffers()

  def _load_ring_buffers(self) -> None:
    self._log("Attaching ring flags...")
    self._shm_ring_flags, self._ring_flags = self._rf_flags.attach_and_get_array()
    self._log("Attached ring flags.")

  def _log(self, message: str, *args: object) -> None:
    self._logger.debug(f"PT_{os.getpid()}: {message}", *args)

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

  def __call__(self) -> None:
    if self._lazy_init:
      self._init_logging()

    try:
      if self._lazy_init:
        self._load_ring_buffers()
      self.run_main_loop()
    except Exception as e:
      self._logger.exception(
        "PerformanceTracker encountered an exception.", exc_info=e, stack_info=True
      )
      self._report_failure(e)
      self._cancel_event.set()

    # After a cancel, or once the parent is gone, nothing reads these queues;
    # drop any buffered results/stats so this process can exit without blocking
    # on its feeder threads (see abandon_queue_feeders).
    if self._parent_is_gone() or self._cancel_event.is_set():
      abandon_queue_feeders(
        self._perf_res,
        self._callback_queue,
        self._wkr_stats_queue,
        self._prd_stats_queue,
      )

    self._uninit_logging()

    # Last, and only now that the handler is gone: see _abandon_logging_feeder.
    self._abandon_logging_feeder()

  def run_main_loop(self) -> None:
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

      self.run_main()

      self._log("Set finish signal.")
      self._finish_signal.set()

  def reset(self) -> None:
    # TODO: take the start time from StatisticsResources.start (no issue yet).
    self._start = time.perf_counter()

    self._memory_usage_MiB_tracker.reset()
    self._cpu_usage_tracker.reset()
    self._rng_free_slots_tracker.reset()
    self._rng_busy_slots_tracker.reset()
    self._rng_preloaded_slots_tracker.reset()
    self._wkr_busy_tracker.reset()

    self._sem_filled_tracker.reset()

    self._wkr_wall_times.clear()
    self._wkr_total_segments_processed = 0
    self._wkr_1_wait_dur_for_filled_slot_tracker.reset()
    self._wkr_2_search_dur_for_filled_slot_tracker.reset()
    self._wkr_3_get_job_dur_tracker.reset()
    self._wkr_4_copy_to_device_tracker.reset()
    self._wkr_5_inference_dur_tracker.reset()
    self._wkr_6_add_to_queue_dur_tracker.reset()
    self._wkr_speed_xrt_tracker.reset()
    self._wkr_speed_seg_per_s_tracker.reset()

    self._prd_wall_times.clear()
    self._prd_total_segments_processed = 0
    self._prd_1_batch_loading_dur_tracker.reset()
    self._prd_2_wait_dur_free_slot_tracker.reset()
    self._prd_3_free_slot_search_dur_tracker.reset()
    self._prd_4_flush_dur_tracker.reset()
    self._prd_speed_xrt_tracker.reset()
    self._prd_speed_seg_per_s_tracker.reset()

  @staticmethod
  def _safe_proc_memory(proc: psutil.Process) -> float | None:
    try:
      return float(proc.memory_full_info().uss)
    except (psutil.AccessDenied, PermissionError):
      pass
    except psutil.NoSuchProcess:
      return None
    try:
      return float(proc.memory_info().rss)
    except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
      return None

  def _track_memory_usage(self) -> None:
    if self._parent_process is None:
      try:
        self._parent_process = psutil.Process(self._parent_process_id)
      except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
        return

    parent_mem = self._safe_proc_memory(self._parent_process)
    if parent_mem is None:
      return

    total = parent_mem
    try:
      children = self._parent_process.children(recursive=True)
    except (psutil.AccessDenied, PermissionError, psutil.NoSuchProcess):
      children = []

    for child in children:
      child_mem = self._safe_proc_memory(child)
      if child_mem is not None:
        total += child_mem

    self._memory_usage_MiB_tracker.add_value(total / 1024**2)

  @property
  def wall_time(self) -> float:
    return time.perf_counter() - self._start

  def run_main(self) -> None:
    self.reset()

    finished = False
    while True:
      if self._check_cancel_event():
        return

      # One token per run: once taken, the remaining passes only drain the
      # queues, without waiting.
      if not finished:
        finished = self._processing_finished.acquire(timeout=self._update_every)
      # Before the drain: after a cancel the parent drains these queues too, and
      # a drainer that takes this drain's end marker would block it for good.
      if self._check_cancel_event():
        return

      # Collected after the wait, so an update reports what the workers had
      # sent by the time it is built. Once the token is taken, the first drain
      # that finds nothing new closes the run.
      was_empty = self._track_stats()
      if finished and was_empty:
        # The token can overtake the last batch's stats (a worker puts its
        # result before its stats), so a short count drains again for up to one
        # interval. Segments the producers fail to deliver stay in the total:
        # a run with such inputs waits out the whole window.
        if self._wkr_total_segments_processed < self._tot_n_segments_ptr.value:
          window_end = time.perf_counter() + self._update_every
          while self._wkr_total_segments_processed < self._tot_n_segments_ptr.value:
            remaining = window_end - time.perf_counter()
            if remaining <= 0:
              break
            time.sleep(min(_LATE_STATS_POLL_S, remaining))
            # Before each drain, as above.
            if self._check_cancel_event():
              return
            # Batch stats only: live samples this often would skew the run's
            # averages.
            self._track_batch_stats()
        self._log("Processing finished and queues empty.")
        self._callback_stats(finished=True)
        break
      self._callback_stats(finished=False)

    stats = PerformanceTrackingResult(
      worker_speed_xrt=(self._wkr_total_segments_processed * self._segment_size_s)
      / sum(self._wkr_wall_times.values())
      * len(self._wkr_wall_times)
      if len(self._wkr_wall_times) > 0
      else 0,
      worker_avg_wall_time_s=(
        sum(self._wkr_wall_times.values()) / len(self._wkr_wall_times)
        if len(self._wkr_wall_times) > 0
        else 0
      ),
      worker_speed_xrt_max=self._wkr_speed_xrt_tracker.max_val,
      total_segments_processed=self._wkr_total_segments_processed,
      total_batches_processed=self._wkr_6_add_to_queue_dur_tracker.n_vals,
      n_usage_recordings=self._memory_usage_MiB_tracker.n_vals,
      max_memory_usages_MiB=self._memory_usage_MiB_tracker.max_val,
      avg_memory_usages_MiB=self._memory_usage_MiB_tracker.avg_val,
      max_cpu_usages_pct=self._cpu_usage_tracker.max_val,
      avg_cpu_usages_pct=self._cpu_usage_tracker.avg_val,
      avg_free_slots=self._rng_free_slots_tracker.avg_val,
      avg_busy_slots=self._rng_busy_slots_tracker.avg_val,
      avg_preloaded_slots=self._rng_preloaded_slots_tracker.avg_val,
      avg_busy_workers=self._wkr_busy_tracker.avg_val,
      avg_wait_time_ms=self._wkr_1_wait_dur_for_filled_slot_tracker.avg_val * 1000,
    )

    self._log("Putting performance tracking result into queue.")
    self._perf_res.put(stats, block=True)
    self._log("Done putting performance tracking result into queue.")

  def _track_stats(self) -> bool:
    was_empty = self._track_batch_stats()
    self._track_live_stats()
    return was_empty

  def _track_batch_stats(self) -> bool:
    prod_queue_is_empty = self._track_producer_stats()
    worker_queue_is_empty = self._track_worker_stats()
    was_empty = prod_queue_is_empty and worker_queue_is_empty
    return was_empty

  def _track_live_stats(self) -> None:
    self._track_memory_usage()
    self._track_cpu_usage()
    self._track_ring_buffer_stats()
    self._track_semaphore_stats()
    self._track_producer_speed()
    self._track_worker_speed()

  def _track_semaphore_stats(self) -> None:
    self._wkr_busy_tracker.add_value(self._sem_active_workers.get_value())
    # Not strictly the number of occupied ring slots: the shutdown wake-up
    # travels as one extra permit on this semaphore (released by the last
    # producer, relayed by each exiting worker), so this gauge reads one high
    # from producer completion until the permit is consumed or drained.
    self._sem_filled_tracker.add_value(self._sem_filled_slots.get_value())

  def _track_ring_buffer_stats(self) -> None:
    c = Counter(self._ring_flags)
    n_free = c.get(WRITABLE_FLAG, 0)
    n_preloaded = c.get(READABLE_FLAG, 0)
    n_busy = c.get(READING_FLAG, 0)
    self._rng_free_slots_tracker.add_value(n_free)
    self._rng_busy_slots_tracker.add_value(n_busy)
    self._rng_preloaded_slots_tracker.add_value(n_preloaded)

  def _track_cpu_usage(self) -> None:
    cpu_usage = psutil.cpu_percent()
    self._cpu_usage_tracker.add_value(cpu_usage)

  def _track_producer_speed(self) -> None:
    prd_proc_audio_duration_s = (
      self._prd_total_segments_processed * self._segment_size_s
    )
    _summed_prd_duration = sum(self._prd_wall_times.values())
    prd_speed_xrt = float(
      prd_proc_audio_duration_s / _summed_prd_duration * len(self._prd_wall_times)
      if _summed_prd_duration > 0
      else 0
    )
    prd_speed_segments_per_s = float(
      self._prd_total_segments_processed
      / _summed_prd_duration
      * len(self._prd_wall_times)
      if _summed_prd_duration > 0
      else 0
    )
    self._prd_speed_xrt_tracker.add_value(prd_speed_xrt)
    self._prd_speed_seg_per_s_tracker.add_value(prd_speed_segments_per_s)

  def _track_worker_speed(self) -> None:
    wkr_proc_audio_duration_s = (
      self._wkr_total_segments_processed * self._segment_size_s
    )
    _summed_wkr_duration = sum(self._wkr_wall_times.values())
    wkr_speed_segments_per_s = float(
      self._wkr_total_segments_processed
      / _summed_wkr_duration
      * len(self._wkr_wall_times)
      if _summed_wkr_duration > 0
      else 0
    )
    wkr_speed_xrt = float(
      wkr_proc_audio_duration_s / _summed_wkr_duration * len(self._wkr_wall_times)
      if _summed_wkr_duration > 0
      else 0
    )
    self._wkr_speed_xrt_tracker.add_value(wkr_speed_xrt)
    self._wkr_speed_seg_per_s_tracker.add_value(wkr_speed_segments_per_s)

  def _track_worker_stats(self) -> bool:
    # get entries until the marker, entries added in the meanwhile are ignored
    # fix for queue.qsize() which is not supported on macOS
    end_marker = None
    self._wkr_stats_queue.put(end_marker)
    is_empty = True
    n_received = 0
    receive_duration_start = time.perf_counter()

    while True:
      queue_entry = self._wkr_stats_queue.get(block=True)
      if queue_entry is end_marker:
        break
      is_empty = False
      n_received += 1

      stats: tuple[int, float, float, float, float, float, float, float, int] = (
        queue_entry
      )
      (
        worker_pid,
        wall_time,
        dur_wait_for_filled_slot,
        dur_search_for_filled_slot,
        dur_get_job,
        dur_copy_to_device,
        dur_inference,
        dur_add_to_queue,
        batch_size,
      ) = stats
      self._wkr_wall_times[worker_pid] = wall_time
      self._wkr_total_segments_processed += batch_size

      self._wkr_1_wait_dur_for_filled_slot_tracker.add_value(dur_wait_for_filled_slot)
      self._wkr_2_search_dur_for_filled_slot_tracker.add_value(
        dur_search_for_filled_slot
      )
      self._wkr_3_get_job_dur_tracker.add_value(dur_get_job)
      self._wkr_4_copy_to_device_tracker.add_value(dur_copy_to_device)
      self._wkr_5_inference_dur_tracker.add_value(dur_inference)
      self._wkr_6_add_to_queue_dur_tracker.add_value(dur_add_to_queue)
    self._log(
      "Received %s worker stats entries in %.3f ms.",
      n_received,
      1000 * (time.perf_counter() - receive_duration_start),
    )
    return is_empty

  def _track_producer_stats(self) -> bool:
    end_marker = None
    self._prd_stats_queue.put(end_marker)
    is_empty = True
    n_received = 0
    receive_duration_start = time.perf_counter()

    while True:
      queue_entry = self._prd_stats_queue.get(block=True)
      if queue_entry is end_marker:
        break
      is_empty = False
      n_received += 1
      stats: tuple[int, float, float, float, float, float, int] = queue_entry
      (
        prod_pid,
        process_total_duration,
        batch_loading_duration,
        wait_time_for_free_slot,
        free_slot_search_time,
        flush_duration,
        n,
      ) = stats
      self._prd_wall_times[prod_pid] = process_total_duration
      self._prd_total_segments_processed += n

      self._prd_1_batch_loading_dur_tracker.add_value(batch_loading_duration)
      self._prd_2_wait_dur_free_slot_tracker.add_value(wait_time_for_free_slot)
      self._prd_3_free_slot_search_dur_tracker.add_value(free_slot_search_time)
      self._prd_4_flush_dur_tracker.add_value(flush_duration)
    self._log(
      "Received %s producer stats entries in %.3f ms.",
      n_received,
      1000 * (time.perf_counter() - receive_duration_start),
    )
    return is_empty

  def _callback_stats(self, finished: bool) -> None:
    received_at_least_one_prediction = len(self._wkr_wall_times) > 0
    # The final stats are always published, even with nothing to report. The
    # progress dispatcher only stops once it sees them, so skipping them left
    # it looping forever and its finish signal never set -- the parent then
    # waited on that signal for good (issue #75). Intermediate updates are
    # still skipped while there is nothing to say.
    if not received_at_least_one_prediction and not finished:
      return

    p_stats = ProducerStats(
      speed_xrt=self._prd_speed_xrt_tracker.last_val,
      speed_seg_per_s=self._prd_speed_seg_per_s_tracker.last_val,
      wait_ms=self._prd_2_wait_dur_free_slot_tracker.median_val * 1000,
      batch_ms=self._prd_1_batch_loading_dur_tracker.median_val * 1000,
      search_ms=self._prd_3_free_slot_search_dur_tracker.median_val * 1000,
      flush_ms=self._prd_4_flush_dur_tracker.median_val * 1000,
    )

    assert self._ring_flags is not None
    b_stats = BufferStats(
      slots=self._ring_flags.shape[0],
      busy_slots=self._rng_busy_slots_tracker.median_val,
      preloaded_slots=self._rng_preloaded_slots_tracker.median_val,
      free_slots=self._rng_free_slots_tracker.median_val,
    )
    w_stats: WorkerStats | None = None

    processed_batches = 0

    if received_at_least_one_prediction:
      processed_batches = self._wkr_6_add_to_queue_dur_tracker.n_vals

      w_stats = WorkerStats(
        speed_xrt=self._wkr_speed_xrt_tracker.last_val,
        speed_seg_per_s=self._wkr_speed_seg_per_s_tracker.last_val,
        wait_ms=self._wkr_1_wait_dur_for_filled_slot_tracker.median_val * 1000,
        search_ms=self._wkr_2_search_dur_for_filled_slot_tracker.median_val * 1000,
        job_ms=self._wkr_3_get_job_dur_tracker.median_val * 1000,
        copy_ms=self._wkr_4_copy_to_device_tracker.median_val * 1000,
        inference_ms=self._wkr_5_inference_dur_tracker.median_val * 1000,
        add_ms=self._wkr_6_add_to_queue_dur_tracker.median_val * 1000,
        workers=self._n_workers,
        busy=self._wkr_busy_tracker.median_val,
      )

    progress_pct = 0.0
    processed_segments = 0
    total_segments = None
    est_remaining_time_s = None
    wall_time = self.wall_time
    speed_xrt = None
    speed_seg_per_s = None
    if self._tot_n_segments_ptr.value > 0 and self._wkr_total_segments_processed > 0:
      progress_pct = (
        self._wkr_total_segments_processed / self._tot_n_segments_ptr.value * 100
      )
      processed_segments = self._wkr_total_segments_processed
      total_segments = self._tot_n_segments_ptr.value

      est_remaining_time_s = (
        wall_time
        * (self._tot_n_segments_ptr.value - self._wkr_total_segments_processed)
        / self._wkr_total_segments_processed
      )

      speed_xrt = (
        self._wkr_total_segments_processed * self._segment_size_s
      ) / wall_time
      speed_seg_per_s = self._wkr_total_segments_processed / wall_time

    if self._callback_queue is not None:
      stats = AcousticProgressStats(
        finished=finished,
        buffer_stats=b_stats,
        producer_stats=p_stats,
        worker_stats=w_stats,
        wall_time_s=self.wall_time,
        est_remaining_time_s=est_remaining_time_s,
        progress_pct=progress_pct,
        processed_segments=processed_segments,
        total_segments=total_segments,
        processed_batches=processed_batches,
        memory_usage_MiB=self._memory_usage_MiB_tracker.median_val,
        memory_usage_max_MiB=self._memory_usage_MiB_tracker.max_val,
        cpu_usage_pct=self._cpu_usage_tracker.median_val,
        cpu_usage_max_pct=self._cpu_usage_tracker.max_val,
        speed_xrt=speed_xrt,
        speed_seg_per_s=speed_seg_per_s,
      )
      self._callback_queue.put_nowait(stats)


@dataclass
class WorkerStats:
  """The workers' part of an :class:`~birdnet.AcousticProgressStats`.

  Attributes:
    speed_xrt: The workers' combined speed, as a multiple of real time, with every
      segment counted as in ``speed_xrt`` of the
      :class:`~birdnet.AcousticProgressStats`.
    speed_seg_per_s: The workers' combined speed, in segments per second.
    wait_ms: Median time a worker waits for a filled slot, in milliseconds, over
      the last ten batches, as every ``*_ms`` value here.
    search_ms: Median time a worker takes to claim a filled slot.
    job_ms: Median time a worker takes to read the batch's indices from its slot.
    copy_ms: Median time a worker takes to copy a batch to the device.
    inference_ms: Median time the model takes for a batch.
    add_ms: Median time a worker takes to turn the model's output into a result
      block and put it on the queue to the calling process.
    workers: The number of workers.
    busy: The median number of workers busy with a batch, over the last five
      samples.
  """

  speed_xrt: float

  speed_seg_per_s: float

  wait_ms: float

  search_ms: float

  job_ms: float
  copy_ms: float
  inference_ms: float
  add_ms: float

  workers: int

  busy: float


@dataclass(frozen=True)
class ProducerStats:
  """The producers' part of an :class:`~birdnet.AcousticProgressStats`.

  Attributes:
    speed_xrt: The producers' combined speed, as a multiple of real time, with every
      segment counted as in ``speed_xrt`` of the
      :class:`~birdnet.AcousticProgressStats`.
    speed_seg_per_s: The producers' combined speed, in segments per second.
    wait_ms: Median time a producer waits for a free slot, in milliseconds, over
      the last ten batches, as every ``*_ms`` value here.
    batch_ms: Median time a producer takes to read and cut a batch of audio.
    search_ms: Median time a producer takes to claim a free slot.
    flush_ms: Median time a producer takes to write a batch into its slot.
  """

  speed_xrt: float

  speed_seg_per_s: float

  wait_ms: float

  batch_ms: float

  search_ms: float

  flush_ms: float


@dataclass(frozen=True)
class BufferStats:
  """The slots' part of an :class:`~birdnet.AcousticProgressStats`.

  The slots carry batches from the producers to the workers. The three medians
  are taken over the last five samples.

  Attributes:
    slots: The number of slots, ``n_workers * (1 + prefetch_ratio)``.
    free_slots: The median number of slots ready to be filled.
    busy_slots: The median number of slots a worker is reading.
    preloaded_slots: The median number of filled slots that wait for a worker.
  """

  slots: int

  free_slots: float

  busy_slots: float

  preloaded_slots: float

  @property
  def filled_slots(self) -> float:
    """``slots`` minus ``free_slots``."""
    return self.slots - self.free_slots


@dataclass(frozen=True)
class AcousticProgressStats:
  """A progress update of a run, passed to a session's ``progress_callback``.

  The session calls the callback on a background thread of the calling process:
  about once a second during a run, starting when a worker has finished its first
  batch, and once more with ``finished`` set when the run completes, also for a
  run with nothing to analyze; a run that is cancelled or fails can end without
  that update. Updates that arrive together reach it as the newest one only.

  Counts, speeds and maxima cover the current run; a median is taken over
  the last five samples, which are taken about once a second, or over the last
  ten batches. A median is NaN while it has no sample, such as the producers'
  medians in the closing update of a run in which no audio could be read.

  Attributes:
    finished: True on the update that closes a completed run, False on every
      update before it.
    buffer_stats: The use of the shared-memory slots that carry batches from the
      producers to the workers.
    producer_stats: The producers' speed and the time their steps take.
    worker_stats: The workers' speed and the time their steps take, or ``None``
      until a worker has finished a batch in this run.
    wall_time_s: Seconds since the run started.
    memory_usage_MiB: Memory in use by the calling process and all its descendant
      processes, in MiB, as the median over the last five samples. A process
      counts with its unique set size (USS) where the system allows reading it,
      with its resident set size (RSS) otherwise; the update does not record which.
    memory_usage_max_MiB: The largest of those samples in this run, in MiB.
    cpu_usage_pct: CPU usage of the whole system, every process included, in
      percent from 0 to 100, as the median over the last five samples.
    cpu_usage_max_pct: The largest of those samples in this run, in percent.
    progress_pct: ``processed_segments`` as a percentage of ``total_segments``,
      from 0 to 100; 0.0 while ``total_segments`` is ``None``.
    est_remaining_time_s: Estimated seconds until the run is done, from its
      average speed so far, or ``None`` while ``total_segments`` is ``None``.
    processed_segments: Segments the workers have finished in this run; 0 while
      ``total_segments`` is ``None``.
    processed_batches: Batches the workers have finished in this run.
    total_segments: Segments in the run, or ``None`` until the length of every
      input is known and a worker has finished a batch.
    speed_xrt: Seconds of segments analyzed per second of ``wall_time_s``, or
      ``None`` while ``total_segments`` is ``None``. Every segment counts with
      the segment length of the run (``segment_size_s`` of a 3.0 model),
      whatever ``overlap_duration_s`` and ``speed`` are.
    speed_seg_per_s: Segments analyzed per second of ``wall_time_s``, or ``None``
      while ``total_segments`` is ``None``.
  """

  finished: bool

  buffer_stats: BufferStats

  producer_stats: ProducerStats

  worker_stats: WorkerStats | None

  wall_time_s: float

  memory_usage_MiB: float

  memory_usage_max_MiB: float

  cpu_usage_pct: float

  cpu_usage_max_pct: float

  progress_pct: float

  est_remaining_time_s: float | None

  @property
  def est_remaining_time_hhmmss(self) -> str | None:
    """``est_remaining_time_s`` rounded up to whole seconds, as text.

    In the form ``H:MM:SS``, such as ``0:02:05``, and from 24 hours on with the
    days in front, such as ``1 day, 1:01:01``; ``None`` while the estimate is
    unknown.
    """
    if self.est_remaining_time_s is None:
      return None
    return str(datetime.timedelta(seconds=math.ceil(self.est_remaining_time_s)))

  processed_segments: int

  processed_batches: int

  total_segments: int | None

  speed_xrt: float | None

  speed_seg_per_s: float | None


class ProgressDispatcher:
  def __init__(
    self,
    session_id: str,
    callback_queue: ChildToParentQueue,
    callback_fn: Callable[[AcousticProgressStats], None],
    cancel_event: SharedFlag,
    end_event: SharedFlag,
    start_signal: threading.Event,
    finish_signal: threading.Event,
    last_update_signal: threading.Event,
    busy_signal: threading.Event,
    processing_finished_event: threading.Event,
    check_interval: float,
    report_error: Callable[[BaseException], None] | None = None,
  ) -> None:
    self._report_error = report_error
    self._session_id = session_id
    # Read on this dispatcher thread: a torn frame parks the thread, and
    # teardown's join of it is bounded. A final update the tracker promised
    # but never flushed fails the run at the parent's deadline for it.
    self._callback_queue = readable(callback_queue)
    self._cancel_event = cancel_event
    self._end_event = end_event
    self._start_signal = start_signal
    self._finish_signal = finish_signal
    self._last_update_signal = last_update_signal
    self._busy_signal = busy_signal
    self._callback_fn = callback_fn
    self._processing_finished_event = processing_finished_event
    self._check_interval = check_interval
    self._logger = bn_logging.get_logger_from_session(session_id, __name__)

  def _log(self, message: str, *args: object) -> None:
    self._logger.debug(f"PD_{os.getpid()}: {message}", *args)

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

  def __call__(self) -> None:
    try:
      self.run_main_loop()
    except Exception as e:
      self._logger.exception(
        "ProgressDispatcher encountered an exception.", exc_info=e, stack_info=True
      )
      if self._report_error is not None:
        self._report_error(e)
      self._cancel_event.set()
    except BaseException as e:
      # Reported and cancelled like an Exception, so the run fails at once;
      # re-raised rather than swallowed.
      self._logger.exception(
        "ProgressDispatcher ended by %s.", type(e).__name__, exc_info=e
      )
      if self._report_error is not None:
        self._report_error(e)
      self._cancel_event.set()
      raise

  def run_main_loop(self) -> None:
    while True:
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
      self.run_main()

      self._log("Set finish signal.")
      self._finish_signal.set()

  def get_last_stats(self) -> AcousticProgressStats | None:
    latest: AcousticProgressStats
    try:
      latest = self._callback_queue.get(block=True, timeout=self._check_interval)
    except Empty:
      return None
    # A burst collapses into its newest update; waiting for more would hold a
    # lone update back.
    while True:
      try:
        latest = self._callback_queue.get_nowait()
      except Empty:
        return latest

  def run_main(self) -> None:
    while True:
      latest = self.get_last_stats()

      if latest is None:
        if self._check_cancel_event():
          return
        # Also stop when the session is closing. Without this the only exits
        # are a cancel or stats flagged finished, so a dispatcher that fell out
        # of step with the runs (see the finish-signal reset) could never end
        # and `ProcessManager.join()` would block on it for good.
        if self._check_end_event():
          return
      else:
        closing = latest.finished and self._processing_finished_event.is_set()
        # Before the callback: the parent's deadline is for the message, not
        # for the user's code.
        if closing:
          self._last_update_signal.set()
        self._log("Received stats. Call callback function.")
        # This thread cannot read the queue meanwhile, so the parent's deadline
        # does not count while this is set.
        self._busy_signal.set()
        try:
          self._callback_fn(latest)
        finally:
          self._busy_signal.clear()

        if closing:
          self._log("Processing finished event is set. Exiting loop.")
          return
