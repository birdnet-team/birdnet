from __future__ import annotations

import shutil
import sys
from abc import ABC
from collections.abc import Callable, Collection, Iterable
from contextlib import AbstractContextManager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Generic, Literal, Self, cast

import numpy as np
import numpy.typing as npt
from ordered_set import OrderedSet

from birdnet.acoustic.inference.benchmarking import handle_statistics
from birdnet.acoustic.inference.configs import (
  ConfigType,
  EncodingConfig,
  FilteringConfig,
  InferenceConfig,
  ModelConfig,
  OutputConfig,
  PredictionConfig,
  ProcessingConfig,
  ResultType,
  TensorType,
  _plain_number,
)
from birdnet.acoustic.inference.core.encoding.encoding_result import (
  AcousticDataEncodingResult,
  AcousticEncodingResultBase,
  AcousticFileEncodingResult,
)
from birdnet.acoustic.inference.core.encoding.encoding_tensor import (
  AcousticEncodingTensor,
)
from birdnet.acoustic.inference.core.logs import (
  get_logger_from_session,
  remove_session_queue_handler,
)
from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats
from birdnet.acoustic.inference.core.prediction.prediction_result import (
  AcousticDataPredictionResult,
  AcousticFilePredictionResult,
  AcousticPredictionResultBase,
)
from birdnet.acoustic.inference.core.prediction.prediction_tensor import (
  AcousticPredictionTensor,
)
from birdnet.acoustic.inference.core.tensor import AcousticPerFileTensor
from birdnet.acoustic.inference.encoding_strategy import (
  EncodingStrategy,
)
from birdnet.acoustic.inference.memory import default_batch_size, default_n_workers
from birdnet.acoustic.inference.prediction_strategy import (
  PredictionStrategy,
)
from birdnet.acoustic.inference.process_manager import (
  PipelineThreadError,
  ProcessManager,
)
from birdnet.acoustic.inference.resources import (
  PipelineResources,
  ResourceManager,
)
from birdnet.acoustic.inference.strategy import InferenceStrategyBase
from birdnet.core import coreml
from birdnet.core.backends import (
  COREML_ARG,
  OnnxBackend,
  VersionedAcousticBackendProtocol,
  uses_mac_gpu,
)
from birdnet.core.base import SessionBase
from birdnet.core.start_method import raise_if_importing_main, resolve_start_method
from birdnet.globals import ACOUSTIC_MODEL_VERSIONS
from birdnet.utils.segments import duration_as_samples


def _page_file_hint(failure_text: str) -> str:
  """What to do when a child failed at the Windows commit limit, else ``""``."""
  if sys.platform != "win32":
    return ""
  # An OSError carries the code; an extension module that failed to load
  # (numpy, scipy, a runtime) carries only Windows' own text for it.
  if (
    "[WinError 1455]" not in failure_text
    and _windows_error_text(1455) not in failure_text
  ):
    return ""
  # The commit limit is RAM plus page file, so free RAM does not prevent it.
  return (
    " WinError 1455 means the page file is too small for this run: enlarge it "
    "or let Windows manage its size, or lower 'n_workers'."
  )


def _prepared_for_mac_gpu(conf: InferenceConfig) -> InferenceConfig:
  """`conf` with the model prepared for CoreML, where a worker runs on a Mac's GPU.

  The workers load the model as `coreml.prepare` found it to start.
  """
  model_conf, processing_conf = conf.model_conf, conf.processing_conf
  if not uses_mac_gpu(processing_conf.device) or not issubclass(
    model_conf.backend_type, OnnxBackend
  ):
    return conf
  prepared = coreml.prepare(
    model_conf.path, processing_conf.batch_size, model_conf.segment_size_samples
  )
  backend_kwargs = {**model_conf.backend_kwargs, COREML_ARG: prepared}
  return replace(conf, model_conf=replace(model_conf, backend_kwargs=backend_kwargs))


def _windows_error_text(code: int) -> str:
  """Windows' own message for an error code, in the system language."""
  if sys.platform != "win32":
    raise RuntimeError("Windows only")
  import ctypes

  return ctypes.FormatError(code).strip()


class AcousticSessionBase(
  Generic[ResultType, ConfigType, TensorType], SessionBase, ABC
):
  """Base class of the acoustic prediction and encoding sessions.

  Use it in type annotations of code that accepts either session and only cancels or
  ends it. It holds what both share, :meth:`cancel` and :meth:`end`; what a session
  is and how to use one is described on :class:`birdnet.AcousticPredictionSession`
  and :class:`birdnet.AcousticEncodingSession`.

  .. versionadded:: 1.4.0
  """

  def __init__(
    self,
    conf: InferenceConfig,
    strategy: InferenceStrategyBase[ResultType, ConfigType, TensorType],
    specific_config: ConfigType,
  ) -> None:
    self._conf = conf
    self._strategy = strategy
    self._specific_config = specific_config
    self._resource_manager: ResourceManager | None = None
    self._process_manager: ProcessManager | None = None
    self._shm_context: AbstractContextManager | None = None
    self._is_initialized = False
    super().__init__()

  @staticmethod
  def _build_config(
    *,
    species_list: OrderedSet[str],
    model_path: Path,
    model_segment_size_s: float,
    model_sample_rate: int,
    model_is_custom: bool,
    model_sig_fmin: int,
    model_sig_fmax: int,
    model_version: ACOUSTIC_MODEL_VERSIONS,
    model_backend_type: type[VersionedAcousticBackendProtocol],
    model_backend_custom_kwargs: dict[str, Any],
    n_producers: int,
    n_workers: int | None,
    batch_size: int | None,
    prefetch_ratio: int,
    overlap_duration_s: float,
    speed: float,
    bandpass_fmin: int,
    bandpass_fmax: int,
    half_precision: bool,
    max_audio_duration_min: float | None,
    show_stats: None | Literal["minimal", "progress", "benchmark"],
    progress_callback: Callable[[AcousticProgressStats], None] | None,
    device: str | list[str],
    max_n_files: int,
    on_file_complete: Callable[[Any], None] | None,
    keep_result: bool,
  ) -> InferenceConfig:
    assert len(species_list) > 0
    assert model_path.exists()
    assert model_segment_size_s > 0
    assert model_sample_rate > 0
    assert 0 <= model_sig_fmin < model_sig_fmax
    assert model_backend_custom_kwargs is not None

    if on_file_complete is not None and not callable(on_file_complete):
      raise TypeError("on_file_complete must be callable")
    if not isinstance(keep_result, bool):
      raise TypeError("keep_result must be a bool")
    if not keep_result and on_file_complete is None:
      raise ValueError(
        "keep_result=False needs on_file_complete: without it nothing would "
        "receive the results of the run."
      )

    n_producers = ProcessingConfig.validate_n_producers(n_producers)
    if batch_size is not None:
      batch_size = ProcessingConfig.validate_batch_size(batch_size)
    prefetch_ratio = ProcessingConfig.validate_prefetch_ratio(prefetch_ratio)
    overlap_duration_s = ProcessingConfig.validate_overlap_duration(
      overlap_duration_s, model_segment_size_s
    )

    speed = ProcessingConfig.validate_speed(speed)

    bandpass_fmin, bandpass_fmax = FilteringConfig.validate_bandpass_frequencies(
      bandpass_fmin, bandpass_fmax, model_sig_fmin, model_sig_fmax
    )

    half_precision = ProcessingConfig.validate_half_precision(half_precision)

    if max_audio_duration_min is not None:
      max_audio_duration_min = ProcessingConfig.validate_max_audio_duration_min(
        max_audio_duration_min
      )

    if show_stats is not None:
      show_stats = OutputConfig.validate_show_stats(show_stats)

    if progress_callback is not None and show_stats not in ("progress", "benchmark"):
      raise ValueError(
        "Progress callback can only be used when 'show_stats' is set to "
        "'progress' or 'benchmark'."
      )

    max_n_files = ProcessingConfig.validate_max_n_files(max_n_files)
    device = ProcessingConfig.validate_device_names(device)
    ProcessingConfig.validate_device_for_backend(device, model_backend_type)
    start_method = resolve_start_method()
    ProcessingConfig.validate_mac_gpu(
      device,
      model_backend_type,
      model_segment_size_s,
      model_sample_rate,
      model_is_custom,
      start_method,
    )
    if batch_size is None:
      batch_size = default_batch_size(model_backend_type, device)

    # Last, after every other check: it reads the host and logs its decision.
    if n_workers is None:
      n_workers = default_n_workers(
        backend_type=model_backend_type,
        backend_kwargs=model_backend_custom_kwargs,
        model_path=model_path,
        n_producers=n_producers,
        batch_size=batch_size,
        prefetch_ratio=prefetch_ratio,
        segment_samples=duration_as_samples(model_segment_size_s, model_sample_rate),
        device=device,
      )
    else:
      n_workers = ProcessingConfig.validate_n_workers(n_workers)
    device = ProcessingConfig.validate_device(device, n_workers)

    return InferenceConfig(
      model_conf=ModelConfig(
        species_list=species_list,
        path=model_path,
        is_custom=model_is_custom,
        version=model_version,
        segment_size_s=model_segment_size_s,
        sample_rate=model_sample_rate,
        sig_fmin=model_sig_fmin,
        sig_fmax=model_sig_fmax,
        backend_type=model_backend_type,
        backend_kwargs=model_backend_custom_kwargs,
      ),
      processing_conf=ProcessingConfig(
        producers=n_producers,
        workers=n_workers,
        batch_size=batch_size,
        prefetch_ratio=prefetch_ratio,
        overlap_duration_s=overlap_duration_s,
        half_precision=half_precision,
        max_audio_duration_min=max_audio_duration_min,
        device=device,
        max_n_files=max_n_files,
        speed=speed,
      ),
      filtering_conf=FilteringConfig(
        bandpass_fmin=bandpass_fmin,
        bandpass_fmax=bandpass_fmax,
      ),
      output_conf=OutputConfig(
        show_stats=show_stats,
        progress_callback=progress_callback,
        file_completion_callback=on_file_complete,
        keep_result=keep_result,
      ),
      start_method=start_method,
    )

  def __enter__(self) -> Self:
    if self._is_initialized:
      raise RuntimeError(
        "This session is already open: 'with session:' cannot be nested. Use the "
        "open session, or create another one with predict_session(..) or "
        "encode_session(..)."
      )
    raise_if_importing_main(self._conf.start_method)
    # Before anything is set up: it can fail, and leaves nothing to tear down.
    self._conf = _prepared_for_mac_gpu(self._conf)
    self._resource_manager = ResourceManager(self._conf)
    res = self._resource_manager.create_resources(
      self._session_id, self._strategy.get_benchmark_dir_name()
    )

    self._process_manager = ProcessManager(
      self._session_id, self._conf, self._strategy, self._specific_config, res
    )
    self._process_manager.start_file_logging_thread()

    self._shm_context = res.ring_buffer_resources.shared_memory_context(
      self._session_id
    )
    self._shm_context.__enter__()

    self._process_manager.start()

    self._is_initialized = True
    self._logger = get_logger_from_session(self._session_id, __name__)
    return self

  @property
  def _resources(self) -> PipelineResources:
    assert self._is_initialized
    assert self._resource_manager is not None
    assert self._resource_manager.resources is not None
    return self._resource_manager.resources

  def _run_files(self, inputs: Path | str | Iterable[Path | str]) -> ResultType:
    inputs = InferenceConfig.validate_input_files(inputs)

    if len(inputs) > self._conf.processing_conf.max_n_files:
      raise RuntimeError(
        f"Number of input files ({len(inputs)}) exceeds the maximum "
        f"allowed ({self._conf.processing_conf.max_n_files})."
      )

    return self._run(inputs)

  def _run_arrays(
    self, inputs: tuple[npt.NDArray, int] | Iterable[tuple[npt.NDArray, int]]
  ) -> ResultType:
    if self._conf.output_conf.file_completion_callback is not None:
      raise RuntimeError(
        "on_file_complete is only supported for file inputs (run), not run_arrays."
      )
    data = InferenceConfig.validate_input_audio(inputs)
    return self._run(data)

  def _run(self, inputs: list[Path] | list[tuple[np.ndarray, int]]) -> ResultType:
    if not self._is_initialized:
      raise RuntimeError(
        "This session is not open: call run() and run_arrays() inside a "
        "'with session:' block."
      )
    assert self._process_manager is not None
    assert self._logger is not None

    # Before anything touches the queues: the previous run's queue readers
    # were asked to stop but not waited for, and one still alive could take
    # this run's first message. Usually all long gone, so this is free.
    self._process_manager.reap_stopped_readers()
    self._resources.ring_buffer_resources.set_all_flags_writeable()
    # Drained unconditionally, unlike the full reset below: the shutdown hand-off
    # leaves one wake-up permit outstanding after every run, while `is_first_run`
    # only flips at the very end of `_run`. A first run that raises would leave
    # the permit in place forever, and it would reach a worker on a run whose
    # producers have not finished -- the "sem_fill was available" abort.
    # The drain is only reliable once the workers are known to be done. On the
    # cancel path the parent gets here without `wait_until_all_finished()`, and
    # `CountedSemaphore.release` bumps its counter before releasing the
    # semaphore, so a non-blocking drain can miss a permit still on its way.
    self._resources.ring_buffer_resources.reset()
    if not self._resources.processing_resources.is_first_run:
      self._resources.reset()

    # Per-file completion callback (``on_file_complete``) is only wired for file
    # inputs; array inputs have no path to report and are rejected earlier.
    inputs_are_files = len(inputs) > 0 and isinstance(inputs[0], Path)
    completion_active = (
      self._conf.output_conf.file_completion_callback is not None and inputs_are_files
    )
    if completion_active:
      assert self._resources.file_completion_resources.start_signal is not None
      self._resources.file_completion_resources.start_signal.set()

    self._logger.info(f"Got {len(inputs)} inputs for analysis.")
    self._process_manager.start_processing(inputs)

    per_file_only = completion_active and not self._conf.output_conf.keep_result
    result_tensor = None if per_file_only else self._tensor(len(inputs))

    rows_received = self._process_manager.run_consumer(
      AcousticPerFileTensor(partial(self._tensor, 1), len(inputs))
      if result_tensor is None
      else result_tensor,
      cast(list[Path], inputs) if inputs_are_files else None,
      completion_active=completion_active,
    )

    self._raise_if_cancelled()

    self._resources.stats_resources.save_end_time()

    # The end of the run, for the two that have no other way to see it: the
    # progress dispatcher (a thread) and the performance tracker (a process).
    processing = self._resources.processing_resources
    processing.processing_finished_event.set()
    if self._resources.stats_resources.track_performance:
      processing.processing_finished_sem.release()
    self._process_manager.wait_until_all_finished()

    # A child dying or a dispatcher callback raising during the waits above
    # only sets the cancel event; without this the run would carry on into the
    # collect_* calls below, which block on queues the dead child never fills.
    self._raise_if_cancelled()

    # Ensure every per-file callback has fired before returning the aggregate
    # result, so the caller can rely on all files being persisted.
    if completion_active:
      assert self._resources.file_completion_resources.finish_signal is not None
      self._process_manager.wait_for_completion_dispatcher(
        self._resources.file_completion_resources.finish_signal
      )

      # The completion dispatcher runs on a background thread, so a callback
      # that raises can set cancel_event only now — after the check above, while
      # it was still draining. Re-check so a late callback failure fails the run.
      self._raise_if_cancelled()

    # Collect only if no cancellation occurred, otherwise result queues might be empty
    # (the analyzer read is an in-process queue from a thread of this process;
    # it cannot be torn by a killed child the way the two below can).
    self._resources.analyzer_resources.collect_input_durations()
    # Both cross-process reads go through the process manager so they are
    # bounded: the senders have set their finish signals by now, so the
    # liveness check can no longer flag one killed on its way out, mid-delivery.
    producer_res = self._resources.producer_resources
    producer_res.store_unprocessed_inputs(
      self._process_manager.read_promised(
        producer_res.unprocessed_inputs_queue,
        producer_res.n_producers,
        "unprocessed-input reports",
      )
    )
    self._resources.analyzer_resources.shorten_input_durations(
      producer_res.decoded_durations
    )
    self._process_manager.check_all_rows_arrived(rows_received)
    self._raise_if_cancelled()
    stats_res = self._resources.stats_resources
    if stats_res.track_performance:
      assert stats_res.perf_res_queue is not None
      stats_res.store_performance_result(
        self._process_manager.read_promised(
          stats_res.perf_res_queue, 1, "performance summaries"
        )[0]
      )

    if result_tensor is None:
      result_tensor = self._tensor(len(inputs), n_segments=0)
    result_tensor.set_unprocessable_inputs(
      self._resources.producer_resources.unprocessed_inputs
    )

    if any(isinstance(inp, Path) for inp in inputs):
      assert all(isinstance(inp, Path) for inp in inputs)
      inputs = cast(list[Path], inputs)
      result = self._strategy.create_files_result(
        result_tensor, self._conf, self._resources, inputs
      )
    else:
      result = self._strategy.create_array_result(
        result_tensor, self._conf, self._resources
      )

    handle_statistics(
      self._session_id,
      self._conf,
      self._strategy,
      self._specific_config,
      result,
      self._resources,
    )

    self._resources.processing_resources.increment_run_nr()

    return result

  def _tensor(self, n_inputs: int, n_segments: int | None = None) -> TensorType:
    return self._strategy.create_tensor(
      self._session_id,
      self._conf,
      self._specific_config,
      self._resources,
      n_inputs,
      n_segments=n_segments,
    )

  def _raise_if_cancelled(self) -> None:
    if not self._resources.processing_resources.cancel_event.is_set():
      return

    message = (
      f"Analysis was cancelled. "
      f"Please check the logs: "
      f"{self._resources.logging_resources.session_log_file.absolute()}"
    )
    # A child dying is detected deep inside the consumer, whose broad
    # ``except Exception`` turns every failure into "cancelled". Without this
    # the process name and exit code -- the only actionable part -- would reach
    # the log but never the caller. The same holds for an exception a thread of
    # this process caught; a child's own exception only reaches the log.
    pm = self._process_manager
    if pm is not None and pm.child_death_error is not None:
      cause = pm.child_death_error
      raise RuntimeError(f"{cause}\n\n{message}") from cause
    failure = pm.child_failure() if pm is not None else None
    if failure is not None:
      name, text = failure
      raise RuntimeError(
        f"Pipeline process '{name}' failed: {text}{_page_file_hint(text)}\n\n{message}"
      )
    if pm is not None and pm.run_error is not None:
      error = pm.run_error
      if isinstance(error, PipelineThreadError):
        raise RuntimeError(f"{error}\n\n{message}") from error
      raise RuntimeError(f"{type(error).__name__}: {error}\n\n{message}") from error
    raise RuntimeError(message)

  def cancel(self) -> None:
    """Cancel the run in progress and stop the session's processes.

    Sets a flag that the session's processes watch, and returns at once, without
    waiting for them to stop. A run in progress then raises :exc:`RuntimeError`,
    unless it was past its last check for a cancel. Do not run the session again inside
    the same ``with`` block afterwards, also when no run was in progress when this
    was called: leave the block and enter the session again to run more. Can be
    called from any thread, for example from a progress callback or a user
    interface.

    Raises:
      RuntimeError: The session is not open, that is, this is called outside its
        ``with`` block.
    """
    if not self._is_initialized:
      raise RuntimeError("Pipeline is not initialized.")
    assert self._resources is not None

    self._resources.processing_resources.cancel_event.set()

  def end(self) -> None:
    """Tell the session's processes to exit; leaving the ``with`` block does this.

    Returns at once, without waiting for the processes. Leaving the block calls it
    and then waits for them, so there is rarely a reason to call it directly. Do
    not run the session again inside the same block afterwards: leave the block
    and enter the session again to run more.

    Raises:
      RuntimeError: The session is not open, that is, this is called outside its
        ``with`` block.
    """
    if not self._is_initialized:
      raise RuntimeError("Pipeline is not initialized.")

    assert self._resources is not None
    self._resources.processing_resources.end_event.set()
    # Also after a cancel: a child's last log records get a bounded drain
    # before it exits (_abandon_logging_feeder), not a wait on its poll.
    assert self._process_manager is not None
    self._process_manager.wake_idle_children()

  def __exit__(self, *args) -> None:  # noqa: ANN002
    assert self._is_initialized

    assert self._resources is not None
    assert self._process_manager is not None
    assert self._shm_context is not None

    self.end()
    self._process_manager.join()

    self._resources.ring_buffer_resources.delete_ring_variables()
    self._shm_context.__exit__(*args)
    self._shm_context = None

    self._resources.logging_resources.stop_logging_event.set()

    self._process_manager.join_logging()
    self._process_manager.close_queues()
    # Not before close_queues: a warning it logs would then find no handler and
    # reach stderr through logging.lastResort.
    remove_session_queue_handler(
      self._session_id, self._resources.logging_resources.queue_handler
    )
    self._process_manager = None

    shutil.copyfile(
      self._resources.logging_resources.session_log_file,
      self._resources.logging_resources.global_log_file,
    )

    self._resource_manager = None
    self._is_initialized = False
    self._logger = None


class AcousticEncodingSession(
  AcousticSessionBase[
    AcousticEncodingResultBase, EncodingConfig, AcousticEncodingTensor
  ]
):
  """An encoding pipeline whose processes stay running across any number of runs.

  A session starts the processes that read the audio and run the model when its
  ``with`` block is entered, and keeps them for every run until the block ends, so
  the time to start them and load the model is spent once per session, not once
  per run. Obtain it from the
  ``encode_session(..)`` method of an acoustic model
  (:class:`birdnet.AcousticModelV2_4`, :class:`birdnet.AcousticModelV3_0` or
  :class:`birdnet.AcousticModelPerchV2`); its constructor is internal. Its
  settings are fixed when it is created, and only the inputs change from run to
  run.

  The life of a session:

  - Creating it validates every setting and raises on an invalid one; no process
    starts yet.
  - Entering ``with session:`` starts ``n_producers`` producer processes, which
    read and cut the audio, ``n_workers`` worker processes, which run the model,
    and, with ``show_stats`` set to ``"progress"`` or ``"benchmark"``, one process
    that tracks performance. Under the default ``spawn`` start method every
    process birdnet starts imports the main script again, so in a script this has
    to happen under ``if __name__ == "__main__":``.
  - Inside the block, :meth:`run` and :meth:`run_arrays` can be called any number
    of times, in any order. An error raised while the inputs are checked, before
    the run starts, leaves the session ready for the next call.
  - A run that is cancelled with :meth:`~birdnet.AcousticSessionBase.cancel` or
    fails while processing raises :exc:`RuntimeError`, and the processes exit. Do
    not run the session again in the same block after that: leave the block, and
    enter the session again to start new processes.
  - Leaving the block stops the processes and frees the memory they shared, in at
    most about 30 seconds: a process that does not exit in time is terminated.
    The session can be entered again later, which starts new processes.

  Example:
    Embeddings of the files in a folder and of audio already in memory::

      import birdnet
      import soundfile

      if __name__ == "__main__":
        model = birdnet.load("acoustic", "3.0", "onnx")
        audio, sample_rate = soundfile.read("soundscape.wav", dtype="float32")
        with model.encode_session() as session:
          files = session.run("recordings")
          array = session.run_arrays((audio, sample_rate))
        print(files.embeddings.shape, array.embeddings.shape)
  """

  def __init__(
    self,
    species_list: OrderedSet[str],
    model_path: Path,
    model_segment_size_s: float,
    model_sample_rate: int,
    model_is_custom: bool,
    model_sig_fmin: int,
    model_sig_fmax: int,
    model_version: ACOUSTIC_MODEL_VERSIONS,
    model_backend_type: type[VersionedAcousticBackendProtocol],
    model_backend_custom_kwargs: dict[str, Any],
    model_emb_dim: int,
    *,
    n_producers: int,
    n_workers: int | None,
    batch_size: int | None,
    prefetch_ratio: int,
    overlap_duration_s: float,
    speed: float,
    bandpass_fmin: int,
    bandpass_fmax: int,
    half_precision: bool,
    max_audio_duration_min: float | None,
    show_stats: None | Literal["minimal", "progress", "benchmark"],
    progress_callback: Callable[[AcousticProgressStats], None] | None,
    device: str | list[str],
    max_n_files: int,  # Limit to avoid excessive memory usage
    on_file_complete: Callable[[AcousticFileEncodingResult], None] | None = None,
    keep_result: bool = True,
  ) -> None:
    conf = self._build_config(
      species_list=species_list,
      model_path=model_path,
      model_segment_size_s=model_segment_size_s,
      model_sample_rate=model_sample_rate,
      model_is_custom=model_is_custom,
      model_sig_fmin=model_sig_fmin,
      model_sig_fmax=model_sig_fmax,
      model_version=model_version,
      model_backend_type=model_backend_type,
      model_backend_custom_kwargs=model_backend_custom_kwargs,
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      show_stats=show_stats,
      progress_callback=progress_callback,
      device=device,
      max_n_files=max_n_files,
      on_file_complete=on_file_complete,
      keep_result=keep_result,
    )

    assert model_emb_dim > 0
    ModelConfig.validate_backend_supports_embeddings(model_backend_type)

    super().__init__(
      conf=conf,
      strategy=EncodingStrategy(),
      specific_config=EncodingConfig(
        emb_dim=model_emb_dim,
      ),
    )

  def run(
    self, inputs: Path | str | Iterable[Path | str]
  ) -> AcousticFileEncodingResult:
    """Compute the embedding of every segment of audio files.

    Blocks until the run is done, including every call of the session's callbacks
    for it.

    Args:
      inputs: A path to an audio file or to a folder, or an iterable of such
        paths, each a ``str`` or a :class:`~pathlib.Path`. A folder is searched
        recursively for files with a supported audio suffix, and a file named
        directly must have one. At most ``max_n_files`` files per run, the limit
        the session was created with.

    Returns:
      The embedding of every segment of every file, one row per file. The rows
      follow the files' sorted absolute paths, not the order given, and the same
      path given twice counts once. A file that cannot be opened as audio does not
      fail the run: the result marks it as unprocessable. In a session with
      ``keep_result=False`` the result has no segments: the embeddings went to
      ``on_file_complete``.

    Raises:
      ValueError: A path does not exist, a file has no supported audio suffix, no
        audio file was found, or an input is not a ``str`` or path.
      RuntimeError: More than ``max_n_files`` files were given, or the session is
        not open, that is, this is called outside its ``with`` block. Also when the
        run was cancelled or failed while processing, after which the session must
        not run again in this block; the message names the cause where it is
        known, and usually the session's log file.
    """
    return cast(AcousticFileEncodingResult, self._run_files(inputs))

  def run_arrays(
    self, inputs: tuple[npt.NDArray, int] | Iterable[tuple[npt.NDArray, int]]
  ) -> AcousticDataEncodingResult:
    """Compute the embedding of every segment of audio held in memory.

    Blocks until the run is done, including every call of the session's callbacks
    for it.

    Args:
      inputs: One ``(samples, sample_rate)`` tuple, or a list or other iterable of
        such tuples; a tuple is always read as a single input. ``samples`` is a
        NumPy array of an integer or floating-point dtype, either 1-D or 2-D as
        ``(n_samples, n_channels)`` with at least two channels, which are
        averaged. The first axis is always read as time, so transpose a
        ``(n_channels, n_samples)`` array first. Integer samples are scaled by the
        largest magnitude of their dtype. ``sample_rate`` is a positive Python
        ``int``, in Hz; the audio is resampled to the model's rate. The session's
        ``max_n_files`` is not checked, but more arrays than that are not supported
        and can make the run fail.

    Returns:
      The embedding of every segment of every array, one row per array, in the
      order given.

    Raises:
      ValueError: An input is not such a tuple, a sample rate is not a positive
        ``int``, an array's dtype is neither integer nor floating-point, or no
        input was given.
      RuntimeError: The session was created with ``on_file_complete``, which works
        with files only, or the session is not open, that is, this is called
        outside its ``with`` block. Also when the run was cancelled or failed
        while processing, after which the session must not run again in this
        block; the message names the cause where it is known, and usually the
        session's log file.
    """
    return cast(AcousticDataEncodingResult, self._run_arrays(inputs))


class AcousticPredictionSession(
  AcousticSessionBase[
    AcousticPredictionResultBase, PredictionConfig, AcousticPredictionTensor
  ]
):
  """A prediction pipeline whose processes stay running across any number of runs.

  A session starts the processes that read the audio and run the model when its
  ``with`` block is entered, and keeps them for every run until the block ends, so
  the time to start them and load the model is spent once per session, not once
  per run. Obtain it from the
  ``predict_session(..)`` method of an acoustic model
  (:class:`birdnet.AcousticModelV2_4`, :class:`birdnet.AcousticModelV3_0` or
  :class:`birdnet.AcousticModelPerchV2`); its constructor is internal. Its
  settings are fixed when it is created, and only the inputs change from run to
  run.

  The life of a session:

  - Creating it validates every setting and raises on an invalid one; no process
    starts yet.
  - Entering ``with session:`` starts ``n_producers`` producer processes, which
    read and cut the audio, ``n_workers`` worker processes, which run the model,
    and, with ``show_stats`` set to ``"progress"`` or ``"benchmark"``, one process
    that tracks performance. Under the default ``spawn`` start method every
    process birdnet starts imports the main script again, so in a script this has
    to happen under ``if __name__ == "__main__":``.
  - Inside the block, :meth:`run` and :meth:`run_arrays` can be called any number
    of times, in any order. An error raised while the inputs are checked, before
    the run starts, leaves the session ready for the next call.
  - A run that is cancelled with :meth:`~birdnet.AcousticSessionBase.cancel` or
    fails while processing raises :exc:`RuntimeError`, and the processes exit. Do
    not run the session again in the same block after that: leave the block, and
    enter the session again to start new processes.
  - Leaving the block stops the processes and frees the memory they shared, in at
    most about 30 seconds: a process that does not exit in time is terminated.
    The session can be entered again later, which starts new processes.

  Example:
    A folder and a single file analyzed by the same processes::

      from pathlib import Path

      import birdnet

      if __name__ == "__main__":
        model = birdnet.load("acoustic", "3.0", "onnx")
        with model.predict_session(top_k=3) as session:
          folder = session.run("recordings")
          single = session.run("soundscape.wav")
        Path("results").mkdir(exist_ok=True)
        folder.to_csv("results/recordings.csv")
  """

  def __init__(
    self,
    species_list: OrderedSet[str],
    model_path: Path,
    model_segment_size_s: float,
    model_sample_rate: int,
    model_is_custom: bool,
    model_sig_fmin: int,
    model_sig_fmax: int,
    model_version: ACOUSTIC_MODEL_VERSIONS,
    model_backend_type: type[VersionedAcousticBackendProtocol],
    model_backend_custom_kwargs: dict[str, Any],
    *,
    top_k: int | None,
    n_producers: int,
    n_workers: int | None,
    batch_size: int | None = None,
    prefetch_ratio: int = 1,
    overlap_duration_s: float,
    speed: float,
    bandpass_fmin: int,
    bandpass_fmax: int,
    apply_sigmoid: bool,
    apply_softmax: bool,
    sigmoid_sensitivity: float | None,
    default_confidence_threshold: float | None,
    custom_confidence_thresholds: dict[str, float] | None,
    custom_species_list: str | Path | Collection[str] | None,
    half_precision: bool = True,
    max_audio_duration_min: float | None,
    show_stats: Literal["minimal", "progress", "benchmark"] | None,
    progress_callback: Callable[[AcousticProgressStats], None] | None,
    device: str | list[str],
    max_n_files: int,
    on_file_complete: Callable[[AcousticFilePredictionResult], None] | None = None,
    keep_result: bool = True,
  ) -> None:
    conf = self._build_config(
      species_list=species_list,
      model_path=model_path,
      model_segment_size_s=model_segment_size_s,
      model_sample_rate=model_sample_rate,
      model_is_custom=model_is_custom,
      model_sig_fmin=model_sig_fmin,
      model_sig_fmax=model_sig_fmax,
      model_version=model_version,
      model_backend_type=model_backend_type,
      model_backend_custom_kwargs=model_backend_custom_kwargs,
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      show_stats=show_stats,
      progress_callback=progress_callback,
      device=device,
      max_n_files=max_n_files,
      on_file_complete=on_file_complete,
      keep_result=keep_result,
    )

    if top_k is not None:
      top_k = PredictionConfig.validate_top_k(top_k, len(species_list))

    if apply_sigmoid and apply_softmax:
      raise ValueError("apply_sigmoid and apply_softmax cannot both be True")

    if default_confidence_threshold is not None:
      PredictionConfig.validate_default_confidence_threshold(
        default_confidence_threshold
      )
      # Written to the run metadata as given; the validator would make it a float.
      default_confidence_threshold = _plain_number(default_confidence_threshold)

    if custom_confidence_thresholds is not None:
      custom_confidence_thresholds = (
        PredictionConfig.validate_custom_confidence_thresholds(
          custom_confidence_thresholds, species_list
        )
      )

    if custom_species_list is not None:
      custom_species_list = PredictionConfig.validate_custom_species_list(
        custom_species_list, species_list
      )

    if apply_sigmoid:
      sigmoid_sensitivity = PredictionConfig.validate_sigmoid_sensitivity(
        sigmoid_sensitivity
      )

    super().__init__(
      conf=conf,
      strategy=PredictionStrategy(),
      specific_config=PredictionConfig(
        top_k=top_k,
        default_confidence_threshold=default_confidence_threshold,
        custom_confidence_thresholds=custom_confidence_thresholds,
        apply_softmax=apply_softmax,
        apply_sigmoid=apply_sigmoid,
        sigmoid_sensitivity=sigmoid_sensitivity,
        custom_species_list=custom_species_list,
      ),
    )

  def run(
    self, inputs: Path | str | Iterable[Path | str]
  ) -> AcousticFilePredictionResult:
    """Analyze audio files and return the values of every segment.

    Blocks until the run is done, including every call of the session's callbacks
    for it.

    Args:
      inputs: A path to an audio file or to a folder, or an iterable of such
        paths, each a ``str`` or a :class:`~pathlib.Path`. A folder is searched
        recursively for files with a supported audio suffix, and a file named
        directly must have one. At most ``max_n_files`` files per run, the limit
        the session was created with.

    Returns:
      The values of every segment of every file, scores by default and logits for
      Perch v2, as the session's ``top_k``, thresholds and species list select them,
      one row per file. The rows follow the files' sorted absolute paths, not the
      order given, and the same path given twice counts once. A file that cannot be
      opened as audio does not fail the run: the result marks it as unprocessable. In
      a session with ``keep_result=False`` the result has no segments: the values
      went to ``on_file_complete``.

    Raises:
      ValueError: A path does not exist, a file has no supported audio suffix, no
        audio file was found, or an input is not a ``str`` or path.
      RuntimeError: More than ``max_n_files`` files were given, or the session is
        not open, that is, this is called outside its ``with`` block. Also when the
        run was cancelled or failed while processing, after which the session must
        not run again in this block; the message names the cause where it is
        known, and usually the session's log file.
    """
    return cast(AcousticFilePredictionResult, self._run_files(inputs))

  def run_arrays(
    self, inputs: tuple[npt.NDArray, int] | Iterable[tuple[npt.NDArray, int]]
  ) -> AcousticDataPredictionResult:
    """Analyze audio held in memory and return the values of every segment.

    Blocks until the run is done, including every call of the session's callbacks
    for it.

    Args:
      inputs: One ``(samples, sample_rate)`` tuple, or a list or other iterable of
        such tuples; a tuple is always read as a single input. ``samples`` is a
        NumPy array of an integer or floating-point dtype, either 1-D or 2-D as
        ``(n_samples, n_channels)`` with at least two channels, which are
        averaged. The first axis is always read as time, so transpose a
        ``(n_channels, n_samples)`` array first. Integer samples are scaled by the
        largest magnitude of their dtype. ``sample_rate`` is a positive Python
        ``int``, in Hz; the audio is resampled to the model's rate. The session's
        ``max_n_files`` is not checked, but more arrays than that are not supported
        and can make the run fail.

    Returns:
      The values of every segment of every array, scores by default and logits for
      Perch v2, as the session's ``top_k``, thresholds and species list select them,
      one row per array, in the order given.

    Raises:
      ValueError: An input is not such a tuple, a sample rate is not a positive
        ``int``, an array's dtype is neither integer nor floating-point, or no
        input was given.
      RuntimeError: The session was created with ``on_file_complete``, which works
        with files only, or the session is not open, that is, this is called
        outside its ``with`` block. Also when the run was cancelled or failed
        while processing, after which the session must not run again in this
        block; the message names the cause where it is known, and usually the
        session's log file.
    """
    return cast(AcousticDataPredictionResult, self._run_arrays(inputs))
