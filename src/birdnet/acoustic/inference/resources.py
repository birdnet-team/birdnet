from __future__ import annotations

import ctypes
import multiprocessing as mp
import multiprocessing.synchronize
import queue
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from logging.handlers import QueueHandler
from multiprocessing import Queue, shared_memory
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from typing import Self, final

import numpy as np

from birdnet.acoustic.inference.configs import InferenceConfig
from birdnet.acoustic.inference.core.file_completion import (
  HOLD_INPUT_BYTES,
  DispatchQueue,
)
from birdnet.acoustic.inference.core.logs import add_session_queue_handler
from birdnet.acoustic.inference.core.perf_tracker import (
  AcousticProgressStats,
  PerformanceTrackingResult,
)
from birdnet.acoustic.inference.core.shm import RingField, create_shm_ring
from birdnet.acoustic.inference.core.sync import (
  ChildToParentQueue,
  CountedSemaphore,
  FailureSlot,
  FinishSignal,
  SharedFlag,
  clear_failure,
  create_failure_slot,
  readable,
)
from birdnet.core.backends import (
  CPU_THREADS_ARG,
  BackendLoader,
  OnnxBackend,
  PBBackend,
  TorchBackend,
  cpu_threads_per_worker,
)
from birdnet.core.base import get_session_id_hash, get_session_tag
from birdnet.globals import MODEL_TYPE_ACOUSTIC, PKG_NAME, WRITABLE_FLAG
from birdnet.utils.dtypes import (
  UIntCType,
  get_float_dtype,
  get_uint_dtype,
  uint_ctype_from_dtype,
)
from birdnet.utils.local_data import get_benchmark_dir
from birdnet.utils.logging_utils import get_package_logging_level
from birdnet.utils.segments import get_n_segments_speed


def drain_signal(signal: multiprocessing.synchronize.Semaphore) -> None:
  while signal.acquire(block=False):
    pass


@dataclass(frozen=True)
class PipelineResources:
  stats_resources: StatisticsResources
  logging_resources: LoggingResources
  processing_resources: ProcessingResources
  analyzer_resources: InputAnalyzerResources
  producer_resources: ProducerResources
  worker_resources: WorkerResources
  ring_buffer_resources: RingBufferResources
  file_completion_resources: FileCompletionResources

  def reset(self) -> None:
    self.processing_resources.reset()
    self.analyzer_resources.reset()
    self.producer_resources.reset()
    self.worker_resources.reset()
    self.stats_resources.reset()
    self.logging_resources.reset()
    self.ring_buffer_resources.reset()
    self.file_completion_resources.reset()


class ResourceManager:
  def __init__(self, conf: InferenceConfig) -> None:
    self.conf = conf
    self._resources: PipelineResources | None = None

  def create_resources(
    self, session_id: str, benchmark_dir_name: str
  ) -> PipelineResources:
    assert self._resources is None
    stats_resources = StatisticsResources.create(
      session_id, self.conf, benchmark_dir_name
    )
    logging_resources = LoggingResources.create(session_id, self.conf, stats_resources)
    processing_resources = ProcessingResources.create(self.conf)
    analyzer_resources = InputAnalyzerResources.create(self.conf)
    producer_resources = ProducerResources.create(self.conf)
    worker_resources = WorkerResources.create(self.conf)
    buf_resources = RingBufferResources.create(
      session_id, self.conf, analyzer_resources
    )
    file_completion_resources = FileCompletionResources.create(self.conf)

    self._resources = PipelineResources(
      stats_resources=stats_resources,
      logging_resources=logging_resources,
      processing_resources=processing_resources,
      analyzer_resources=analyzer_resources,
      producer_resources=producer_resources,
      worker_resources=worker_resources,
      ring_buffer_resources=buf_resources,
      file_completion_resources=file_completion_resources,
    )
    return self.resources

  @property
  @final
  def resources(self) -> PipelineResources:
    assert self._resources is not None
    return self._resources


@dataclass(frozen=True)
class RingBufferResources:
  rf_file_indices: RingField
  rf_segment_indices: RingField
  rf_audio_samples: RingField
  rf_batch_sizes: RingField
  rf_flags: RingField
  sem_free_slots: multiprocessing.synchronize.Semaphore
  sem_filled_slots: CountedSemaphore

  _rf_flags_memory: shared_memory.SharedMemory | None = None

  @classmethod
  def _create(
    cls,
    session_id: str,
    n_slots: int,
    batch_size: int,
    segment_size_samples: int,
    segments_dtype: np.dtype,
    max_n_files: int,
    start_method: str,
  ) -> Self:
    # The session id keeps parallel sessions' shared-memory names apart.

    ctx = mp.get_context(start_method)
    tag = get_session_tag(session_id)

    rf_file_indices = RingField(
      f"bn_file_idx_{tag}",
      dtype=get_uint_dtype(max(0, max_n_files - 1)),
      shape=(n_slots, batch_size),
    )

    rf_segment_indices = RingField(
      f"bn_seg_idx_{tag}",
      dtype=segments_dtype,
      shape=(n_slots, batch_size),
    )

    rf_audio_samples = RingField(
      f"bn_samples_{tag}",
      dtype=np.dtype(np.float32),
      shape=(
        n_slots,
        batch_size,
        segment_size_samples,
      ),
    )

    rf_batch_sizes = RingField(
      f"bn_bs_{tag}",
      dtype=get_uint_dtype(batch_size),
      shape=(n_slots,),
    )

    rf_flags = RingField(
      f"bn_flags_{tag}",
      dtype=np.dtype(np.uint8),
      shape=(n_slots,),
    )

    return cls(
      rf_file_indices=rf_file_indices,
      rf_segment_indices=rf_segment_indices,
      rf_audio_samples=rf_audio_samples,
      rf_batch_sizes=rf_batch_sizes,
      rf_flags=rf_flags,
      sem_free_slots=ctx.Semaphore(n_slots),
      sem_filled_slots=CountedSemaphore(0, ctx=ctx),
    )

  @classmethod
  def create(
    cls,
    session_id: str,
    conf: InferenceConfig,
    analyzer_resources: InputAnalyzerResources,
  ) -> RingBufferResources:
    return cls._create(
      session_id=session_id,
      n_slots=conf.processing_conf.n_slots,
      batch_size=conf.processing_conf.batch_size,
      segment_size_samples=conf.model_conf.segment_size_samples,
      segments_dtype=analyzer_resources.segments_dtype,
      max_n_files=conf.processing_conf.max_n_files,
      start_method=conf.start_method,
    )

  def reset(self) -> None:
    # Every run starts with an empty ring, so a wake-up permit left over from
    # the last one is stale and would send a worker to scan it and assert.
    while self.sem_filled_slots.acquire(block=False):
      pass

  def set_all_flags_writeable(self) -> None:
    assert self._rf_flags_memory is not None
    flags = self.rf_flags.get_array(self._rf_flags_memory)
    flags[:] = WRITABLE_FLAG

  @contextmanager
  def shared_memory_context(self, session_id: str) -> Iterator[None]:
    with (
      create_shm_ring(session_id, self.rf_file_indices),
      create_shm_ring(session_id, self.rf_segment_indices),
      create_shm_ring(session_id, self.rf_audio_samples),
      create_shm_ring(session_id, self.rf_batch_sizes),
      create_shm_ring(session_id, self.rf_flags) as shm_ring_flags,
    ):
      object.__setattr__(self, "_rf_flags_memory", shm_ring_flags)
      yield

  def delete_ring_variables(self) -> None:
    object.__setattr__(self, "_rf_flags_memory", None)


@dataclass(frozen=True)
class ProducerResources:
  n_producers: int
  n_finished_pointer: Synchronized[int]
  all_finished: SharedFlag
  ring_access_lock: multiprocessing.synchronize.Lock
  input_queue: Queue
  unprocessed_inputs_queue: ChildToParentQueue
  start_signals: list[multiprocessing.synchronize.Semaphore]
  finish_signals: list[FinishSignal]
  failure_slots: list[FailureSlot]
  # Rows each producer published into the ring this run, written by that
  # producer alone. No lock, so a producer killed mid-write wedges nothing.
  rows_written: list[ctypes.c_uint64]

  _unprocessed_inputs: set[int] | None = None
  _decoded_durations: dict[int, float] | None = None

  @property
  def unprocessed_inputs(self) -> set[int]:
    assert self._unprocessed_inputs is not None
    return self._unprocessed_inputs

  @property
  def decoded_durations(self) -> dict[int, float]:
    """Duration (s) of each input that ended before its announced length."""
    assert self._decoded_durations is not None
    return self._decoded_durations

  def reset(self) -> None:
    object.__setattr__(self, "_unprocessed_inputs", None)
    object.__setattr__(self, "_decoded_durations", None)
    self.n_finished_pointer.value = 0
    self.all_finished.clear()
    for start_signal in self.start_signals:
      drain_signal(start_signal)
    for finish_signal in self.finish_signals:
      finish_signal.clear()
    for slot in self.failure_slots:
      clear_failure(slot)
    for rows in self.rows_written:
      rows.value = 0

  @classmethod
  def create(cls, conf: InferenceConfig) -> ProducerResources:
    ctx = mp.get_context(conf.start_method)
    n_producers = conf.processing_conf.producers
    n_finished_pointer = ctx.Value(
      uint_ctype_from_dtype(get_uint_dtype(n_producers)),
      0,
      lock=True,
    )

    return ProducerResources(
      n_producers=n_producers,
      n_finished_pointer=n_finished_pointer,
      input_queue=ctx.Queue(),
      ring_access_lock=ctx.Lock(),
      all_finished=SharedFlag(ctx),
      start_signals=[ctx.Semaphore(0) for _ in range(n_producers)],
      finish_signals=[FinishSignal(ctx) for _ in range(n_producers)],
      failure_slots=[create_failure_slot(ctx) for _ in range(n_producers)],
      rows_written=[ctx.RawValue(ctypes.c_uint64, 0) for _ in range(n_producers)],
      unprocessed_inputs_queue=ctx.Queue(),
    )

  def store_unprocessed_inputs(self, reports: list[object]) -> None:
    """Keep the producers' reports, one per producer.

    A report is the set of inputs the producer could not process and the
    duration of each input that ended before its announced length.

    The reading happens in ``ProcessManager.read_promised``, not here: a plain
    blocking ``get`` would wait forever on a producer that was killed after
    setting its finish signal but before its feeder flushed the message.
    """
    # A real check, not an assert: under ``python -O`` an assert vanishes, and
    # a malformed report would then silently corrupt the unprocessable-input
    # set.
    unprocessed_inputs: set[int] = set()
    decoded_durations: dict[int, float] = {}
    for report in reports:
      if not (
        isinstance(report, tuple)
        and len(report) == 2
        and isinstance(report[0], set)
        and isinstance(report[1], dict)
      ):
        raise RuntimeError(
          f"Unprocessed-input report has type {type(report).__name__}, "
          f"expected a tuple of a set and a dict. The queue delivered something "
          f"else's message."
        )
      unprocessed_inputs.update(report[0])
      decoded_durations.update(report[1])
    object.__setattr__(self, "_unprocessed_inputs", unprocessed_inputs)
    object.__setattr__(self, "_decoded_durations", decoded_durations)


@dataclass(frozen=True)
class WorkerResources:
  results_queue: ChildToParentQueue
  ring_access_lock: multiprocessing.synchronize.Lock
  devices: list[str]
  backend_loader: BackendLoader
  start_signals: list[multiprocessing.synchronize.Semaphore]
  finish_signals: list[FinishSignal]
  failure_slots: list[FailureSlot]

  @classmethod
  def create(cls, config: InferenceConfig) -> WorkerResources:
    ctx = mp.get_context(config.start_method)
    n_workers = config.processing_conf.workers
    devices = (
      config.processing_conf.device
      if isinstance(config.processing_conf.device, list)
      else [config.processing_conf.device] * n_workers
    )

    backend_kwargs = config.model_conf.backend_kwargs
    n_cpu_workers = sum("CPU" in device for device in devices)
    if n_cpu_workers > 0 and issubclass(
      config.model_conf.backend_type, (OnnxBackend, PBBackend, TorchBackend)
    ):
      backend_kwargs = {
        **backend_kwargs,
        CPU_THREADS_ARG: cpu_threads_per_worker(n_cpu_workers),
      }

    backend_loader = BackendLoader(
      model_path=config.model_conf.path,
      backend_type=config.model_conf.backend_type,
      backend_kwargs=backend_kwargs,
    )

    return WorkerResources(
      results_queue=ctx.Queue(),
      ring_access_lock=ctx.Lock(),
      devices=devices,
      backend_loader=backend_loader,
      start_signals=[ctx.Semaphore(0) for _ in range(n_workers)],
      finish_signals=[FinishSignal(ctx) for _ in range(n_workers)],
      failure_slots=[create_failure_slot(ctx) for _ in range(n_workers)],
    )

  def reset(self) -> None:
    for start_signal in self.start_signals:
      drain_signal(start_signal)
    for finish_signal in self.finish_signals:
      finish_signal.clear()
    for slot in self.failure_slots:
      clear_failure(slot)


@dataclass(frozen=True)
class InputAnalyzerResources:
  input_queue: queue.Queue
  analyzer_queue: queue.Queue
  tot_n_segments_ptr: ctypes.c_uint64
  max_segment_idx_ptr: UIntCType
  max_segment_idx_init_value: int
  # each resource needs own start signal to allow resetting it individually
  start_signal: threading.Event
  finish_signal: threading.Event
  segments_dtype: np.dtype

  _input_durations: np.ndarray | None = None

  @property
  def input_durations(self) -> np.ndarray:
    assert self._input_durations is not None
    return self._input_durations

  def collect_input_durations(self) -> None:
    durations: list[float] = self.analyzer_queue.get(block=True, timeout=None)
    # At least float32: float16 rounds lengths to 0.5 s from 512 s on, which
    # clips the last segment's end time, down to a zero-length segment.
    dtype = np.result_type(get_float_dtype(max(durations)), np.float32)
    file_durations = np.array(durations, dtype=dtype)
    object.__setattr__(self, "_input_durations", file_durations)

  def shorten_input_durations(self, decoded_durations: dict[int, float]) -> None:
    """Give each of these inputs the duration it decoded to, below its announced one."""
    durations = self.input_durations
    for input_idx, duration_s in decoded_durations.items():
      durations[input_idx] = duration_s

  def reset(self) -> None:
    object.__setattr__(self, "_input_durations", None)
    self.tot_n_segments_ptr.value = 0
    self.max_segment_idx_ptr.value = self.max_segment_idx_init_value
    self.start_signal.clear()
    self.finish_signal.clear()

  @classmethod
  def create(cls, conf: InferenceConfig) -> InputAnalyzerResources:
    ctx = mp.get_context(conf.start_method)
    reserve_n_segments = 0

    if conf.processing_conf.max_audio_duration_min is not None:
      reserve_n_segments = get_n_segments_speed(
        conf.processing_conf.max_audio_duration_min * 60,
        conf.model_conf.segment_size_s,
        conf.processing_conf.overlap_duration_s,
        conf.processing_conf.speed,
      )

    if reserve_n_segments > 0:
      max_segment_index = reserve_n_segments - 1
      assert max_segment_index >= 0
      segments_dtype = get_uint_dtype(max_segment_index)
      max_segment_ptr_value = max_segment_index
    else:
      segments_dtype = np.dtype(np.uint32)
      max_segment_ptr_value = 0

    segments_code_type = uint_ctype_from_dtype(segments_dtype)
    max_segment_idx_ptr = ctx.RawValue(segments_code_type, max_segment_ptr_value)

    return InputAnalyzerResources(
      analyzer_queue=queue.Queue(),
      input_queue=queue.Queue(),
      tot_n_segments_ptr=ctx.RawValue(ctypes.c_uint64, 0),
      max_segment_idx_ptr=max_segment_idx_ptr,
      segments_dtype=segments_dtype,
      max_segment_idx_init_value=max_segment_ptr_value,
      start_signal=threading.Event(),
      finish_signal=threading.Event(),
    )


@dataclass(frozen=True)
class ProcessingResources:
  @property
  def update_interval(self) -> float:
    return 1.0

  # Read by the progress dispatcher, a thread of this process; no child may
  # wait on it, and a threading.Event cannot even be handed to one.
  processing_finished_event: threading.Event
  # The same signal for the performance tracker, which waits on it from a
  # child process: a release never blocks, while a cross-process Event.set()
  # blocks until every waiter confirms it woke, forever if that waiter was
  # killed inside its wait. One token per run with a tracker.
  processing_finished_sem: multiprocessing.synchronize.Semaphore
  cancel_event: SharedFlag

  # end listening for new files
  end_event: SharedFlag

  current_run_nr: int

  @property
  def is_first_run(self) -> bool:
    return self.current_run_nr == 1

  def reset(self) -> None:
    self.processing_finished_event.clear()
    self.cancel_event.clear()
    self.end_event.clear()

  def increment_run_nr(self) -> None:
    object.__setattr__(self, "current_run_nr", self.current_run_nr + 1)

  @classmethod
  def create(cls, conf: InferenceConfig) -> ProcessingResources:
    ctx = mp.get_context(conf.start_method)
    return ProcessingResources(
      cancel_event=SharedFlag(ctx),
      processing_finished_event=threading.Event(),
      processing_finished_sem=ctx.Semaphore(0),
      end_event=SharedFlag(ctx),
      current_run_nr=1,
    )


@dataclass(frozen=True)
class StatisticsResources:
  start: float
  start_time: float
  start_timepoint: datetime

  @property
  def stop(self) -> float | None:
    return self._stop

  @property
  def end_timepoint(self) -> datetime | None:
    return self._end_timepoint

  @property
  def tracking_result(self) -> PerformanceTrackingResult | None:
    return self._tracking_result

  @property
  def start_iso_time(self) -> str:
    return get_iso_time(self.start_timepoint)

  track_performance: bool
  wkr_stats_queue: Queue | None
  prd_stats_queue: Queue | None
  sem_active_workers: CountedSemaphore | None
  perf_res_queue: ChildToParentQueue | None
  perf_res_start_signal: multiprocessing.synchronize.Semaphore | None
  perf_res_finish_signal: FinishSignal | None
  perf_failure_slot: FailureSlot | None

  use_callback: bool
  callback_fn: Callable[[AcousticProgressStats], None] | None
  callback_queue: ChildToParentQueue | None
  callback_start_signal: threading.Event | None
  callback_finish_signal: threading.Event | None
  # Set by the dispatcher once it has read the tracker's closing update, before
  # it calls back with it: the parent bounds its wait for that message alone.
  callback_last_update_signal: threading.Event | None
  # Set while the dispatcher is inside the progress callback and cannot read
  # the queue; the parent's deadline for the closing update does not count then.
  callback_busy_signal: threading.Event | None

  benchmarking: bool
  benchmark_dir: Path | None
  benchmark_session_dir: Path | None

  _stop: float | None = None
  _end_timepoint: datetime | None = None
  _tracking_result: PerformanceTrackingResult | None = None

  def save_end_time(self) -> None:
    object.__setattr__(self, "_stop", time.perf_counter())
    object.__setattr__(self, "_end_timepoint", datetime.now())

  def store_performance_result(self, result: object) -> None:
    """Keep the tracker's summary; read via ``ProcessManager.read_promised``."""
    # Same real check as the producer reports: the queue could deliver another
    # message's payload, and a blind cast would store it silently.
    if not isinstance(result, PerformanceTrackingResult):
      raise RuntimeError(
        f"Performance summary has type {type(result).__name__}; the queue "
        f"delivered something else's message."
      )
    object.__setattr__(self, "_tracking_result", result)

  @classmethod
  def create(
    cls,
    session_id: str,
    conf: InferenceConfig,
    benchmark_dir_name: str,
  ) -> StatisticsResources:
    ctx = mp.get_context(conf.start_method)
    start = time.perf_counter()
    start_time = time.time()
    start_timepoint = datetime.now()

    track_performance = conf.output_conf.show_stats in ("progress", "benchmark")
    benchmarking = conf.output_conf.show_stats == "benchmark"
    use_callback = track_performance and conf.output_conf.progress_callback is not None

    perf_res_queue = None
    perf_res_start_signal = None
    perf_res_finish_signal = None
    perf_failure_slot = None
    wkr_stats_queue = None
    prd_stats_queue = None
    sem_active_workers = None

    if track_performance:
      perf_res_queue = ctx.Queue()
      perf_res_start_signal = ctx.Semaphore(0)
      perf_res_finish_signal = FinishSignal(ctx)
      perf_failure_slot = create_failure_slot(ctx)
      wkr_stats_queue = ctx.Queue()
      prd_stats_queue = ctx.Queue()
      sem_active_workers = CountedSemaphore(0, ctx=ctx)

    callback_start_signal = None
    callback_finish_signal = None
    callback_last_update_signal = None
    callback_busy_signal = None
    callback_queue = None
    callback_fn = None

    if use_callback:
      callback_start_signal = threading.Event()
      callback_finish_signal = threading.Event()
      callback_last_update_signal = threading.Event()
      callback_busy_signal = threading.Event()
      callback_queue = ctx.Queue()
      callback_fn = conf.output_conf.progress_callback

    benchmark_dir = None
    benchmark_session_dir = None
    if benchmarking:
      benchmark_dir = get_benchmark_dir(
        model=MODEL_TYPE_ACOUSTIC, dir_name=benchmark_dir_name
      )
      start_iso_time = get_iso_time(start_timepoint)
      # Holds the session's log and run outputs, so its name has to be its own.
      benchmark_session_dir = (
        benchmark_dir / f"{start_iso_time}-session-{get_session_tag(session_id)}"
      )
      benchmark_session_dir.mkdir(parents=True, exist_ok=True)

    return StatisticsResources(
      start=start,
      start_time=start_time,
      start_timepoint=start_timepoint,
      track_performance=track_performance,
      prd_stats_queue=prd_stats_queue,
      wkr_stats_queue=wkr_stats_queue,
      perf_res_queue=perf_res_queue,
      sem_active_workers=sem_active_workers,
      benchmarking=benchmarking,
      benchmark_dir=benchmark_dir,
      benchmark_session_dir=benchmark_session_dir,
      perf_res_start_signal=perf_res_start_signal,
      perf_res_finish_signal=perf_res_finish_signal,
      perf_failure_slot=perf_failure_slot,
      use_callback=use_callback,
      callback_queue=callback_queue,
      callback_start_signal=callback_start_signal,
      callback_fn=callback_fn,
      callback_finish_signal=callback_finish_signal,
      callback_last_update_signal=callback_last_update_signal,
      callback_busy_signal=callback_busy_signal,
    )

  def reset(self) -> None:
    start = time.perf_counter()
    start_time = time.time()
    start_timepoint = datetime.now()

    if self.perf_res_start_signal is not None:
      drain_signal(self.perf_res_start_signal)
    object.__setattr__(self, "_stop", None)
    object.__setattr__(self, "_end_timepoint", None)
    object.__setattr__(self, "_tracking_result", None)
    object.__setattr__(self, "start", start)
    object.__setattr__(self, "start_time", start_time)
    object.__setattr__(self, "start_timepoint", start_timepoint)

    # PerformanceTracker re-sets this on every run, so leaving it set would
    # make the parent's wait return instantly on every run after the first --
    # the run would proceed while the tracker was still working, and the
    # liveness check on that wait would never execute.
    if self.perf_res_finish_signal is not None:
      self.perf_res_finish_signal.clear()
    if self.perf_failure_slot is not None:
      clear_failure(self.perf_failure_slot)

    # Cleared for the same reason: left set, the parent would never actually
    # wait for the dispatcher on runs 2+, so those runs would get no closing
    # callback and the dispatcher could drift a run behind (#75).
    if self.callback_finish_signal is not None:
      self.callback_finish_signal.clear()
    # Left set, either would end or suspend the next run's deadline for the
    # tracker's closing update.
    if self.callback_last_update_signal is not None:
      self.callback_last_update_signal.clear()
    if self.callback_busy_signal is not None:
      self.callback_busy_signal.clear()


@dataclass(frozen=True)
class FileCompletionResources:
  """Resources backing the per-file completion callback (``on_file_complete``).

  When enabled, producers push a completion marker per file onto
  ``marker_queue`` (cross-process); the consumer turns those into per-file
  results and hands them to the dispatcher thread via the in-process
  ``dispatch_queue``. All fields are ``None`` when the feature is disabled, so
  the pipeline pays no cost.
  """

  enabled: bool
  callback_fn: Callable[[object], None] | None
  marker_queue: ChildToParentQueue | None
  dispatch_queue: queue.Queue | None
  input_gate: FinishSignal | None
  start_signal: threading.Event | None
  finish_signal: threading.Event | None

  @classmethod
  def create(cls, conf: InferenceConfig) -> FileCompletionResources:
    enabled = conf.output_conf.file_completion_callback is not None
    if not enabled:
      return FileCompletionResources(
        enabled=False,
        callback_fn=None,
        marker_queue=None,
        dispatch_queue=None,
        input_gate=None,
        start_signal=None,
        finish_signal=None,
      )
    ctx = mp.get_context(conf.start_method)
    input_gate = FinishSignal(ctx)
    return FileCompletionResources(
      enabled=True,
      callback_fn=conf.output_conf.file_completion_callback,
      marker_queue=ctx.Queue(),
      dispatch_queue=DispatchQueue(input_gate, HOLD_INPUT_BYTES),
      input_gate=input_gate,
      start_signal=threading.Event(),
      finish_signal=threading.Event(),
    )

  def reset(self) -> None:
    if not self.enabled:
      return
    assert self.dispatch_queue is not None
    assert self.marker_queue is not None
    assert self.start_signal is not None
    assert self.finish_signal is not None
    # Drain any stragglers (e.g. after a cancelled run) so a reused session
    # starts clean and never mixes markers/items across runs. The marker queue
    # is read on the calling thread: a marker is a four-field tuple of under
    # 200 bytes, below PIPE_BUF on every platform, so its write is atomic and
    # a killed producer cannot leave a torn frame here.
    while True:
      try:
        self.dispatch_queue.get_nowait()
      except queue.Empty:
        break
    markers = readable(self.marker_queue)
    while True:
      try:
        markers.get_nowait()
      except queue.Empty:
        break
    self.start_signal.clear()
    self.finish_signal.clear()


def get_iso_time(timepoint: datetime) -> str:
  return timepoint.strftime("%Y%m%dT%H%M%S")


@dataclass(frozen=True)
class LoggingResources:
  session_log_file: Path
  global_log_file: Path
  logging_level: int
  logging_queue: Queue
  queue_handler: QueueHandler
  stop_logging_event: threading.Event

  def reset(self) -> None:
    pass

  @classmethod
  def create(
    cls,
    session_id: str,
    conf: InferenceConfig,
    stats_resources: StatisticsResources,
  ) -> LoggingResources:
    session_id_hash = get_session_id_hash(session_id)
    if stats_resources.benchmarking:
      assert stats_resources.benchmark_session_dir is not None
      assert stats_resources.start_iso_time is not None

      session_log_file = (
        stats_resources.benchmark_session_dir / f"{session_id_hash}.log"
      )
      session_log_file.write_text("", encoding="utf-8")
      print(f"Writing logs to: {session_log_file.absolute()}")
    else:
      session_log_file = (
        Path(tempfile.gettempdir())
        / f"{PKG_NAME}_session_{get_session_tag(session_id)}.log"
      )

    global_log_file = (
      Path(tempfile.gettempdir()) / f"{PKG_NAME}_session_{session_id}.log"
    )

    logging_queue = mp.get_context(conf.start_method).Queue()
    queue_handler = add_session_queue_handler(session_id, logging_queue)

    return LoggingResources(
      session_log_file=session_log_file,
      global_log_file=global_log_file,
      logging_level=get_package_logging_level(),
      logging_queue=logging_queue,
      queue_handler=queue_handler,
      stop_logging_event=threading.Event(),
    )
