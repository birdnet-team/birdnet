from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from pathlib import Path
from typing import Literal, final

import numpy.typing as npt
from ordered_set import OrderedSet

from birdnet.acoustic.inference.configs import InferenceConfig
from birdnet.acoustic.inference.core.encoding.encoding_result import (
  AcousticDataEncodingResult,
  AcousticFileEncodingResult,
)
from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats
from birdnet.acoustic.inference.core.prediction.prediction_result import (
  AcousticDataPredictionResult,
  AcousticFilePredictionResult,
)
from birdnet.acoustic.inference.session import (
  AcousticEncodingSession,
  AcousticPredictionSession,
)
from birdnet.acoustic.models.base import (
  AcousticModelBase,
  resolve_in_graph_sigmoid_options,
  validate_batch_size_for_backend,
)
from birdnet.globals import ACOUSTIC_MODEL_VERSION_V2_4, ACOUSTIC_MODEL_VERSIONS


class AcousticDownloaderBaseV2_4:
  AVAILABLE_LANGUAGES: OrderedSet[str] = OrderedSet(
    (
      "af",
      "ar",
      "cs",
      "da",
      "de",
      "en_uk",
      "en_us",
      "es",
      "fi",
      "fr",
      "hu",
      "it",
      "ja",
      "ko",
      "nl",
      "no",
      "pl",
      "pt",
      "ro",
      "ru",
      "sk",
      "sl",
      "sv",
      "th",
      "tr",
      "uk",
      "zh",
    )
  )


class AcousticModelV2_4(AcousticModelBase):
  """The BirdNET 2.4 acoustic model.

  It identifies 6,522 classes: species, and 11 sound classes that are not species, such
  as Dog, Engine and Noise. It analyzes audio in segments of 3.0 s at 48 kHz, resampling
  every input to that rate, and its embeddings are 1,024 values wide. The classmethods
  ``get_n_classes()``, ``get_segment_size_s()``, ``get_sample_rate()`` and
  ``get_embeddings_dim()`` return these values without loading the model.

  Get an instance from :func:`birdnet.load`, for example
  ``birdnet.load("acoustic", "2.4", "tf")``, with the ``tf`` or ``pb`` backend. A custom
  classifier trained on BirdNET 2.4 loads into this class with
  :func:`birdnet.load_custom`: it brings its own labels, and its class count is then
  ``n_species``, not ``get_n_classes()``.

  The model outputs logits, which ``predict`` turns into scores between 0 and 1 by
  default; a Raven export of a custom classifier applies the sigmoid itself.
  """

  @classmethod
  @final
  def get_version(cls) -> ACOUSTIC_MODEL_VERSIONS:
    """Return ``"2.4"``, the version of BirdNET 2.4.

    The results of the model record it as ``model_version``.
    """
    return ACOUSTIC_MODEL_VERSION_V2_4

  @classmethod
  @final
  def get_sig_fmin(cls) -> int:
    return 0

  @classmethod
  @final
  def get_sig_fmax(cls) -> int:
    return 15_000

  @classmethod
  @final
  def get_sample_rate(cls) -> int:
    return 48_000

  @classmethod
  @final
  def get_segment_size_s(cls) -> float:
    return 3.0

  @classmethod
  @final
  def get_segment_size_samples(cls) -> int:
    return 144_000  # 3.0 * 48_000

  @classmethod
  @final
  def get_embeddings_dim(cls) -> int:
    return 1024

  @classmethod
  @final
  def get_n_classes(cls) -> int:
    """Return the number of classes of the official 2.4 output, 6,522.

    Species, plus 11 classes that are not: Dog, Engine, Environmental, Fireworks, Gun,
    Human non-vocal, Human vocal, Human whistle, Noise, Power tools and Siren.

    .. versionadded:: 1.4.0
    """
    return 6522

  def encode_session(
    self,
    /,
    *,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int = 1,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    speed: float = 1.0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
    max_n_files: int = 65_536,  # Limit to avoid excessive memory usage
    on_file_complete: Callable[[AcousticFileEncodingResult], None] | None = None,
    keep_result: bool = True,
  ) -> AcousticEncodingSession:
    """Create an encoding session that keeps its processes running across analyses.

    Creating the session checks every parameter and settles the worker count, but starts
    no process. Use it in a ``with`` block: entering it starts the producer and worker
    processes, each worker with its own copy of the model, and leaving it stops them.
    Inside the block, the session's ``run`` analyzes files and its ``run_arrays``
    arrays, as often as needed, with the settings given here. Under the default
    ``spawn`` start method every process imports the main script again, so a script that
    uses the session needs the ``if __name__ == "__main__":`` guard.

    Args:
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. Fewer workers or a smaller ``batch_size``
        lower the peak memory and so the chance that the operating system kills a
        worker, which the pipeline then reports as an error naming it, in the cases it
        guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time. The
        shared memory between producers and workers and the memory of each worker grow
        with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. On ``pb``, TensorFlow looks for a GPU only when a
        worker loads the model, so a GPU it does not list fails the run with a
        :exc:`RuntimeError`.
      max_n_files: Most files one call of the session's ``run`` takes; it sizes the
        input indices in shared memory, and ``run`` raises a :exc:`RuntimeError` for
        more. ``run_arrays`` does not check it, but more arrays than that are not
        supported and can make the run fail.
      on_file_complete: Function called once per input file, as soon as all its segments
        are processed, with a single-file :class:`birdnet.AcousticFileEncodingResult` (a
        file that cannot be opened as audio is reported too, marked unprocessable), for
        example to save the result of each file for an analysis that can resume. Calls
        come in the order the files finish, on a background thread of the calling
        process with a copy of the ``contextvars`` of the thread that starts the
        session; ``run`` returns only after the last call has returned, and a callback
        that raises an :exc:`Exception` cancels the run. File inputs only: with it set,
        ``run_arrays`` raises a :exc:`RuntimeError`.
      keep_result: Whether the result of ``run`` holds the segments of every file.
        ``False`` needs ``on_file_complete``: the segments of a file then exist only in
        the result its call receives, and ``run`` returns a result that names the
        files, their durations and the unprocessable ones but has no segments. The
        run then holds the files in progress in memory, where it otherwise holds
        every file, each padded to the longest.

    Returns:
      The session, not started yet.

    Raises:
      ValueError: A parameter is out of range, or conflicts with another parameter or
        with the backend, such as a ``device`` other than ``"CPU"`` on the ``tf``
        backend. Also when the model has no embeddings: a Raven export, or a custom
        classifier file that :func:`birdnet.load_custom` inspected and found without
        them.
      TypeError: A parameter has the wrong type.
    """
    validate_batch_size_for_backend(batch_size, self.backend_type)
    return AcousticEncodingSession(
      species_list=self.species_list,
      model_path=self.model_path,
      model_segment_size_s=self.get_segment_size_s(),
      model_sample_rate=self.get_sample_rate(),
      model_is_custom=self.is_custom_model,
      model_sig_fmin=self.get_sig_fmin(),
      model_sig_fmax=self.get_sig_fmax(),
      model_version=self.get_version(),
      model_backend_type=self.backend_type,
      model_backend_custom_kwargs=self.backend_kwargs,
      model_emb_dim=self.get_embeddings_dim(),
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

  def predict_session(
    self,
    /,
    *,
    top_k: int | None = 5,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int = 1,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    speed: float = 1.0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    apply_sigmoid: bool = True,
    sigmoid_sensitivity: float | None = 1.0,
    default_confidence_threshold: float | None = 0.1,
    custom_confidence_thresholds: dict[str, float] | None = None,
    custom_species_list: str | Path | Collection[str] | None = None,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
    max_n_files: int = 65_536,  # Limit to avoid excessive memory usage
    on_file_complete: Callable[[AcousticFilePredictionResult], None] | None = None,
    keep_result: bool = True,
    apply_softmax: bool = False,
  ) -> AcousticPredictionSession:
    """Create a prediction session that keeps its processes running across analyses.

    Creating the session checks every parameter and settles the worker count, but starts
    no process. Use it in a ``with`` block: entering it starts the producer and worker
    processes, each worker with its own copy of the model, and leaving it stops them.
    Inside the block, the session's ``run`` analyzes files and its ``run_arrays``
    arrays, as often as needed, with the settings given here. Under the default
    ``spawn`` start method every process imports the main script again, so a script that
    uses the session needs the ``if __name__ == "__main__":`` guard.

    Scores: the model outputs logits, and the default ``apply_sigmoid=True`` turns them
    into scores between 0 and 1 before the thresholds apply. A Raven export, which
    :func:`birdnet.load_custom` loads for the ``pb`` backend unless ``is_raven=False``,
    applies the sigmoid inside its graph instead: ``apply_sigmoid=True`` returns its
    scores as they are, a ``sigmoid_sensitivity`` other than 1.0 is applied on logits
    recovered from them, ``apply_sigmoid=False`` returns the raw scores and ignores the
    sensitivity, and ``apply_softmax=True`` raises a :exc:`ValueError`.

    Args:
      top_k: Number of classes kept per segment, those with the highest scores among the
        classes that pass the thresholds and ``custom_species_list``; ``None`` keeps
        all. A number must lie between 1 and the model's number of classes, so the
        default 5 raises a :exc:`ValueError` for a custom classifier with fewer. The
        slots along the last axis of the result are in no particular order, also with
        ``None``, and slots without a class that passes are masked.
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. Fewer workers or a smaller ``batch_size``
        lower the peak memory and so the chance that the operating system kills a
        worker, which the pipeline then reports as an error naming it, in the cases it
        guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time. The
        shared memory between producers and workers and the memory of each worker grow
        with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      apply_sigmoid: Turn the model's logits into scores between 0 and 1 with a sigmoid
        before the thresholds apply. ``False`` returns the logits, and the thresholds
        are then logits too, except on a Raven export, which returns its scores (see
        Scores above).
      sigmoid_sensitivity: A number from 0.5 to 1.5 that shifts each logit by
        ``10 * (sigmoid_sensitivity - 1)`` before the sigmoid: values above 1.0 raise
        the scores, values below lower them, and ``None`` means 1.0. Ignored with
        ``apply_sigmoid=False``.
      default_confidence_threshold: Lowest score a class needs in a segment to be kept;
        a score equal to it is kept, and ``None`` keeps every score. It applies after
        the sigmoid or softmax, so it is a score between 0 and 1 by default, and a logit
        with ``apply_sigmoid=False`` and ``apply_softmax=False``, except on a Raven
        export, where it is always a score.
      custom_confidence_thresholds: Thresholds for single classes, which replace
        ``default_confidence_threshold`` for them: a dict from label, as in the model's
        ``species_list``, to threshold, in the units of the default threshold. They
        apply also when ``default_confidence_threshold`` is ``None``; a label the model
        does not have raises a :exc:`ValueError`.
      custom_species_list: Classes to keep in the result, the others masked: a ``str``
        or ``Path`` is always the path of a UTF-8 text file with one label per line (a
        file named ``label_names.csv`` is read as a Raven label file), any other
        collection holds the labels. Each label must match one in the model's
        ``species_list`` exactly, or a :exc:`ValueError` is raised. An empty collection
        keeps every class; an empty file raises a :exc:`ValueError`.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. On ``pb``, TensorFlow looks for a GPU only when a
        worker loads the model, so a GPU it does not list fails the run with a
        :exc:`RuntimeError`.
      max_n_files: Most files one call of the session's ``run`` takes; it sizes the
        input indices in shared memory, and ``run`` raises a :exc:`RuntimeError` for
        more. ``run_arrays`` does not check it, but more arrays than that are not
        supported and can make the run fail.
      on_file_complete: Function called once per input file, as soon as all its segments
        are processed, with a single-file :class:`birdnet.AcousticFilePredictionResult`
        (a file that cannot be opened as audio is reported too, marked unprocessable),
        for example to save the result of each file for an analysis that can resume.
        Calls come in the order the files finish, on a background thread of the calling
        process with a copy of the ``contextvars`` of the thread that starts the
        session; ``run`` returns only after the last call has returned, and a callback
        that raises an :exc:`Exception` cancels the run. File inputs only: with it set,
        ``run_arrays`` raises a :exc:`RuntimeError`.
      keep_result: Whether the result of ``run`` holds the segments of every file.
        ``False`` needs ``on_file_complete``: the segments of a file then exist only in
        the result its call receives, and ``run`` returns a result that names the
        files, their durations and the unprocessable ones but has no segments. The
        run then holds the files in progress in memory, where it otherwise holds
        every file, each padded to the longest.
      apply_softmax: Turn the logits of each segment into a softmax across all classes
        of the model, before ``custom_species_list`` applies, so that the scores of all
        classes of a segment sum to 1. Needs ``apply_sigmoid=False``; with both
        ``True``, or on a Raven export, a :exc:`ValueError` is raised.

    Returns:
      The session, not started yet.

    Raises:
      ValueError: A parameter is out of range, or conflicts with another parameter or
        with the backend, such as a ``device`` other than ``"CPU"`` on the ``tf``
        backend.
      TypeError: A parameter has the wrong type.
    """
    validate_batch_size_for_backend(batch_size, self.backend_type)
    if self.backend_type.applies_sigmoid():
      apply_sigmoid, sigmoid_sensitivity = resolve_in_graph_sigmoid_options(
        apply_sigmoid,
        apply_softmax,
        sigmoid_sensitivity,
        f"a custom classifier on the '{self.backend_type.name()}' backend",
      )
    return AcousticPredictionSession(
      species_list=self.species_list,
      model_path=self.model_path,
      model_segment_size_s=self.get_segment_size_s(),
      model_sample_rate=self.get_sample_rate(),
      model_is_custom=self.is_custom_model,
      model_sig_fmin=self.get_sig_fmin(),
      model_sig_fmax=self.get_sig_fmax(),
      model_version=self.get_version(),
      model_backend_type=self.backend_type,
      model_backend_custom_kwargs=self.backend_kwargs,
      top_k=top_k,
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      apply_sigmoid=apply_sigmoid,
      apply_softmax=apply_softmax,
      sigmoid_sensitivity=sigmoid_sensitivity,
      default_confidence_threshold=default_confidence_threshold,
      custom_confidence_thresholds=custom_confidence_thresholds,
      custom_species_list=custom_species_list,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      show_stats=show_stats,
      progress_callback=progress_callback,
      device=device,
      max_n_files=max_n_files,
      on_file_complete=on_file_complete,
      keep_result=keep_result,
    )

  def encode(
    self,
    inp: Path | str | Iterable[Path | str],
    /,
    *,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int = 1,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    speed: float = 1.0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
    on_file_complete: Callable[[AcousticFileEncodingResult], None] | None = None,
    keep_result: bool = True,
  ) -> AcousticFileEncodingResult:
    """Compute the embeddings of every segment of audio files.

    The call opens one session: it starts ``n_producers`` producer processes and
    ``n_workers`` worker processes, each worker with its own copy of the model, analyzes
    the inputs, and shuts down the processes before it returns, also when it raises.
    Under the default ``spawn`` start method every process imports the main script
    again, so a script that calls it needs the ``if __name__ == "__main__":`` guard.
    ``encode_session`` keeps the processes running for several analyses.

    Args:
      inp: An audio file, a folder, or an iterable of them, as ``str`` or ``Path``.
        Folders are searched recursively for files with a supported extension (WAV,
        FLAC, MP3, OGG and the other formats libsndfile reads; not AAC, M4A or WMA), and
        a file given directly must have one. The result lists each path once, made
        absolute and sorted, whatever the order of the inputs.
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. Fewer workers or a smaller ``batch_size``
        lower the peak memory and so the chance that the operating system kills a
        worker, which the pipeline then reports as an error naming it, in the cases it
        guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time. The
        shared memory between producers and workers and the memory of each worker grow
        with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. On ``pb``, TensorFlow looks for a GPU only when a
        worker loads the model, so a GPU it does not list fails the run with a
        :exc:`RuntimeError`.
      on_file_complete: Function called once per input file, as soon as all its segments
        are processed, with a single-file :class:`birdnet.AcousticFileEncodingResult` (a
        file that cannot be opened as audio is reported too, marked unprocessable), for
        example to save the result of each file for an analysis that can resume. Calls
        come in the order the files finish, on a background thread of the calling
        process with a copy of the ``contextvars`` of the thread that starts the
        session; the method returns only after the last call has returned, and a
        callback that raises an :exc:`Exception` cancels the run.
      keep_result: Whether the returned result holds the segments of every file.
        ``False`` needs ``on_file_complete``: the segments of a file then exist only in
        the result its call receives, and the returned result names the files, their
        durations and the unprocessable ones but has no segments. The run then holds
        the files in progress in memory, where it otherwise holds every file, each
        padded to the longest.

    Returns:
      One embedding of ``get_embeddings_dim()`` values per segment of every file; the
      files in the order described under ``inp``. A file that cannot be opened as audio
      is marked unprocessable.

    Raises:
      ValueError: An input is not a ``str`` or ``Path``, does not exist or is not a
        supported audio file, no audio file is found, or a parameter is out of range, or
        conflicts with another parameter or with the backend, such as a ``device`` other
        than ``"CPU"`` on the ``tf`` backend. Also when the model has no embeddings: a
        Raven export, or a custom classifier file that :func:`birdnet.load_custom`
        inspected and found without them.
      TypeError: A parameter has the wrong type.
      RuntimeError: The run failed or was cancelled: a pipeline process or a callback
        raised or died, also for a GPU that TensorFlow does not list. The message names
        the cause where it is known and points to the session log.
    """
    input_files = InferenceConfig.validate_input_files(inp)
    max_n_files = len(input_files)

    with self.encode_session(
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
      max_n_files=max_n_files,
      device=device,
      progress_callback=progress_callback,
      on_file_complete=on_file_complete,
      keep_result=keep_result,
    ) as session:
      return session.run(input_files)

  def encode_arrays(
    self,
    inp: tuple[npt.NDArray, int] | Iterable[tuple[npt.NDArray, int]],
    /,
    *,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int = 1,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    speed: float = 1.0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
  ) -> AcousticDataEncodingResult:
    """Compute the embeddings of every segment of audio arrays in memory.

    The call opens one session: it starts ``n_producers`` producer processes and
    ``n_workers`` worker processes, each worker with its own copy of the model, analyzes
    the inputs, and shuts down the processes before it returns, also when it raises.
    Under the default ``spawn`` start method every process imports the main script
    again, so a script that calls it needs the ``if __name__ == "__main__":`` guard.
    ``encode_session`` keeps the processes running for several analyses.

    Args:
      inp: One ``(audio, sample_rate)`` tuple, or a list or other iterable of them; a
        tuple is always read as a single input. The result keeps the order of the
        inputs. ``audio`` is a NumPy array of integers or floats with time on its first
        axis: 1-D, or 2-D as ``(samples, channels)`` with two or more channels, which
        are averaged. Integers are divided by the largest magnitude of their type
        (32,768 for ``int16``). ``sample_rate`` is a Python ``int`` in Hz, not a NumPy
        integer, and the audio is resampled to the model's sample rate.
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. Fewer workers or a smaller ``batch_size``
        lower the peak memory and so the chance that the operating system kills a
        worker, which the pipeline then reports as an error naming it, in the cases it
        guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time. The
        shared memory between producers and workers and the memory of each worker grow
        with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. On ``pb``, TensorFlow looks for a GPU only when a
        worker loads the model, so a GPU it does not list fails the run with a
        :exc:`RuntimeError`.

    Returns:
      One embedding of ``get_embeddings_dim()`` values per segment of every array; the
      arrays in the order given.

    Raises:
      ValueError: An input is not an ``(audio, sample_rate)`` tuple, ``audio`` is not a
        NumPy array of integers or floats, ``sample_rate`` is not a positive ``int``, no
        input is given, or a parameter is out of range, or conflicts with another
        parameter or with the backend, such as a ``device`` other than ``"CPU"`` on the
        ``tf`` backend. Also when the model has no embeddings: a Raven export, or a
        custom classifier file that :func:`birdnet.load_custom` inspected and found
        without them.
      TypeError: A parameter has the wrong type.
      RuntimeError: The run failed or was cancelled: a pipeline process or a callback
        raised or died, also for a GPU that TensorFlow does not list and for an array
        with more than two dimensions or with a single channel on its second axis. The
        message names the cause where it is known and points to the session log.
    """
    input_arrays = InferenceConfig.validate_input_audio(inp)
    max_n_arrays = len(input_arrays)

    with self.encode_session(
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
      max_n_files=max_n_arrays,
      device=device,
      progress_callback=progress_callback,
    ) as session:
      return session.run_arrays(input_arrays)

  def predict(
    self,
    inp: Path | str | Iterable[Path | str],
    /,
    *,
    top_k: int | None = 5,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int = 1,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    speed: float = 1.0,
    apply_sigmoid: bool = True,
    sigmoid_sensitivity: float | None = 1.0,
    default_confidence_threshold: float | None = 0.1,
    custom_confidence_thresholds: dict[str, float] | None = None,
    custom_species_list: str | Path | Collection[str] | None = None,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    device: str | list[str] = "CPU",
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    on_file_complete: Callable[[AcousticFilePredictionResult], None] | None = None,
    keep_result: bool = True,
    apply_softmax: bool = False,
  ) -> AcousticFilePredictionResult:
    """Analyze audio files and return the best-scoring classes of each segment.

    The call opens one session: it starts ``n_producers`` producer processes and
    ``n_workers`` worker processes, each worker with its own copy of the model, analyzes
    the inputs, and shuts down the processes before it returns, also when it raises.
    Under the default ``spawn`` start method every process imports the main script
    again, so a script that calls it needs the ``if __name__ == "__main__":`` guard.
    ``predict_session`` keeps the processes running for several analyses.

    Scores: the model outputs logits, and the default ``apply_sigmoid=True`` turns them
    into scores between 0 and 1 before the thresholds apply. A Raven export, which
    :func:`birdnet.load_custom` loads for the ``pb`` backend unless ``is_raven=False``,
    applies the sigmoid inside its graph instead: ``apply_sigmoid=True`` returns its
    scores as they are, a ``sigmoid_sensitivity`` other than 1.0 is applied on logits
    recovered from them, ``apply_sigmoid=False`` returns the raw scores and ignores the
    sensitivity, and ``apply_softmax=True`` raises a :exc:`ValueError`.

    Args:
      inp: An audio file, a folder, or an iterable of them, as ``str`` or ``Path``.
        Folders are searched recursively for files with a supported extension (WAV,
        FLAC, MP3, OGG and the other formats libsndfile reads; not AAC, M4A or WMA), and
        a file given directly must have one. The result lists each path once, made
        absolute and sorted, whatever the order of the inputs.
      top_k: Number of classes kept per segment, those with the highest scores among the
        classes that pass the thresholds and ``custom_species_list``; ``None`` keeps
        all. A number must lie between 1 and the model's number of classes, so the
        default 5 raises a :exc:`ValueError` for a custom classifier with fewer. The
        slots along the last axis of the result are in no particular order, also with
        ``None``, and slots without a class that passes are masked.
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. Fewer workers or a smaller ``batch_size``
        lower the peak memory and so the chance that the operating system kills a
        worker, which the pipeline then reports as an error naming it, in the cases it
        guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time. The
        shared memory between producers and workers and the memory of each worker grow
        with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      apply_sigmoid: Turn the model's logits into scores between 0 and 1 with a sigmoid
        before the thresholds apply. ``False`` returns the logits, and the thresholds
        are then logits too, except on a Raven export, which returns its scores (see
        Scores above).
      sigmoid_sensitivity: A number from 0.5 to 1.5 that shifts each logit by
        ``10 * (sigmoid_sensitivity - 1)`` before the sigmoid: values above 1.0 raise
        the scores, values below lower them, and ``None`` means 1.0. Ignored with
        ``apply_sigmoid=False``.
      default_confidence_threshold: Lowest score a class needs in a segment to be kept;
        a score equal to it is kept, and ``None`` keeps every score. It applies after
        the sigmoid or softmax, so it is a score between 0 and 1 by default, and a logit
        with ``apply_sigmoid=False`` and ``apply_softmax=False``, except on a Raven
        export, where it is always a score.
      custom_confidence_thresholds: Thresholds for single classes, which replace
        ``default_confidence_threshold`` for them: a dict from label, as in the model's
        ``species_list``, to threshold, in the units of the default threshold. They
        apply also when ``default_confidence_threshold`` is ``None``; a label the model
        does not have raises a :exc:`ValueError`.
      custom_species_list: Classes to keep in the result, the others masked: a ``str``
        or ``Path`` is always the path of a UTF-8 text file with one label per line (a
        file named ``label_names.csv`` is read as a Raven label file), any other
        collection holds the labels. Each label must match one in the model's
        ``species_list`` exactly, or a :exc:`ValueError` is raised. An empty collection
        keeps every class; an empty file raises a :exc:`ValueError`.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. On ``pb``, TensorFlow looks for a GPU only when a
        worker loads the model, so a GPU it does not list fails the run with a
        :exc:`RuntimeError`.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      on_file_complete: Function called once per input file, as soon as all its segments
        are processed, with a single-file :class:`birdnet.AcousticFilePredictionResult`
        (a file that cannot be opened as audio is reported too, marked unprocessable),
        for example to save the result of each file for an analysis that can resume.
        Calls come in the order the files finish, on a background thread of the calling
        process with a copy of the ``contextvars`` of the thread that starts the
        session; the method returns only after the last call has returned, and a
        callback that raises an :exc:`Exception` cancels the run.
      keep_result: Whether the returned result holds the segments of every file.
        ``False`` needs ``on_file_complete``: the segments of a file then exist only in
        the result its call receives, and the returned result names the files, their
        durations and the unprocessable ones but has no segments. The run then holds
        the files in progress in memory, where it otherwise holds every file, each
        padded to the longest.
      apply_softmax: Turn the logits of each segment into a softmax across all classes
        of the model, before ``custom_species_list`` applies, so that the scores of all
        classes of a segment sum to 1. Needs ``apply_sigmoid=False``; with both
        ``True``, or on a Raven export, a :exc:`ValueError` is raised.

    Returns:
      For every file and segment, up to ``top_k`` classes with their scores; the files
      in the order described under ``inp``. A file that cannot be opened as audio is
      marked unprocessable.

    Raises:
      ValueError: An input is not a ``str`` or ``Path``, does not exist or is not a
        supported audio file, no audio file is found, or a parameter is out of range, or
        conflicts with another parameter or with the backend, such as a ``device`` other
        than ``"CPU"`` on the ``tf`` backend.
      TypeError: A parameter has the wrong type.
      RuntimeError: The run failed or was cancelled: a pipeline process or a callback
        raised or died, also for a GPU that TensorFlow does not list. The message names
        the cause where it is known and points to the session log.
    """
    input_files = InferenceConfig.validate_input_files(inp)
    max_n_files = len(input_files)

    with self.predict_session(
      top_k=top_k,
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      apply_sigmoid=apply_sigmoid,
      apply_softmax=apply_softmax,
      sigmoid_sensitivity=sigmoid_sensitivity,
      default_confidence_threshold=default_confidence_threshold,
      custom_confidence_thresholds=custom_confidence_thresholds,
      custom_species_list=custom_species_list,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      show_stats=show_stats,
      progress_callback=progress_callback,
      max_n_files=max_n_files,
      device=device,
      on_file_complete=on_file_complete,
      keep_result=keep_result,
    ) as session:
      return session.run(input_files)

  def predict_arrays(
    self,
    inp: tuple[npt.NDArray, int] | Iterable[tuple[npt.NDArray, int]],
    /,
    *,
    top_k: int | None = 5,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int = 1,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    speed: float = 1.0,
    apply_sigmoid: bool = True,
    sigmoid_sensitivity: float | None = 1.0,
    default_confidence_threshold: float | None = 0.1,
    custom_confidence_thresholds: dict[str, float] | None = None,
    custom_species_list: str | Path | Collection[str] | None = None,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    device: str | list[str] = "CPU",
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    apply_softmax: bool = False,
  ) -> AcousticDataPredictionResult:
    """Analyze audio arrays and return the best-scoring classes of each segment.

    The call opens one session: it starts ``n_producers`` producer processes and
    ``n_workers`` worker processes, each worker with its own copy of the model, analyzes
    the inputs, and shuts down the processes before it returns, also when it raises.
    Under the default ``spawn`` start method every process imports the main script
    again, so a script that calls it needs the ``if __name__ == "__main__":`` guard.
    ``predict_session`` keeps the processes running for several analyses.

    Scores: the model outputs logits, and the default ``apply_sigmoid=True`` turns them
    into scores between 0 and 1 before the thresholds apply. A Raven export, which
    :func:`birdnet.load_custom` loads for the ``pb`` backend unless ``is_raven=False``,
    applies the sigmoid inside its graph instead: ``apply_sigmoid=True`` returns its
    scores as they are, a ``sigmoid_sensitivity`` other than 1.0 is applied on logits
    recovered from them, ``apply_sigmoid=False`` returns the raw scores and ignores the
    sensitivity, and ``apply_softmax=True`` raises a :exc:`ValueError`.

    Args:
      inp: One ``(audio, sample_rate)`` tuple, or a list or other iterable of them; a
        tuple is always read as a single input. The result keeps the order of the
        inputs. ``audio`` is a NumPy array of integers or floats with time on its first
        axis: 1-D, or 2-D as ``(samples, channels)`` with two or more channels, which
        are averaged. Integers are divided by the largest magnitude of their type
        (32,768 for ``int16``). ``sample_rate`` is a Python ``int`` in Hz, not a NumPy
        integer, and the audio is resampled to the model's sample rate.
      top_k: Number of classes kept per segment, those with the highest scores among the
        classes that pass the thresholds and ``custom_species_list``; ``None`` keeps
        all. A number must lie between 1 and the model's number of classes, so the
        default 5 raises a :exc:`ValueError` for a custom classifier with fewer. The
        slots along the last axis of the result are in no particular order, also with
        ``None``, and slots without a class that passes are masked.
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. Fewer workers or a smaller ``batch_size``
        lower the peak memory and so the chance that the operating system kills a
        worker, which the pipeline then reports as an error naming it, in the cases it
        guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time. The
        shared memory between producers and workers and the memory of each worker grow
        with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      apply_sigmoid: Turn the model's logits into scores between 0 and 1 with a sigmoid
        before the thresholds apply. ``False`` returns the logits, and the thresholds
        are then logits too, except on a Raven export, which returns its scores (see
        Scores above).
      sigmoid_sensitivity: A number from 0.5 to 1.5 that shifts each logit by
        ``10 * (sigmoid_sensitivity - 1)`` before the sigmoid: values above 1.0 raise
        the scores, values below lower them, and ``None`` means 1.0. Ignored with
        ``apply_sigmoid=False``.
      default_confidence_threshold: Lowest score a class needs in a segment to be kept;
        a score equal to it is kept, and ``None`` keeps every score. It applies after
        the sigmoid or softmax, so it is a score between 0 and 1 by default, and a logit
        with ``apply_sigmoid=False`` and ``apply_softmax=False``, except on a Raven
        export, where it is always a score.
      custom_confidence_thresholds: Thresholds for single classes, which replace
        ``default_confidence_threshold`` for them: a dict from label, as in the model's
        ``species_list``, to threshold, in the units of the default threshold. They
        apply also when ``default_confidence_threshold`` is ``None``; a label the model
        does not have raises a :exc:`ValueError`.
      custom_species_list: Classes to keep in the result, the others masked: a ``str``
        or ``Path`` is always the path of a UTF-8 text file with one label per line (a
        file named ``label_names.csv`` is read as a Raven label file), any other
        collection holds the labels. Each label must match one in the model's
        ``species_list`` exactly, or a :exc:`ValueError` is raised. An empty collection
        keeps every class; an empty file raises a :exc:`ValueError`.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. On ``pb``, TensorFlow looks for a GPU only when a
        worker loads the model, so a GPU it does not list fails the run with a
        :exc:`RuntimeError`.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      apply_softmax: Turn the logits of each segment into a softmax across all classes
        of the model, before ``custom_species_list`` applies, so that the scores of all
        classes of a segment sum to 1. Needs ``apply_sigmoid=False``; with both
        ``True``, or on a Raven export, a :exc:`ValueError` is raised.

    Returns:
      For every array and segment, up to ``top_k`` classes with their scores; the arrays
      in the order given.

    Raises:
      ValueError: An input is not an ``(audio, sample_rate)`` tuple, ``audio`` is not a
        NumPy array of integers or floats, ``sample_rate`` is not a positive ``int``, no
        input is given, or a parameter is out of range, or conflicts with another
        parameter or with the backend, such as a ``device`` other than ``"CPU"`` on the
        ``tf`` backend.
      TypeError: A parameter has the wrong type.
      RuntimeError: The run failed or was cancelled: a pipeline process or a callback
        raised or died, also for a GPU that TensorFlow does not list and for an array
        with more than two dimensions or with a single channel on its second axis. The
        message names the cause where it is known and points to the session log.
    """
    input_arrays = InferenceConfig.validate_input_audio(inp)
    max_n_arrays = len(input_arrays)

    with self.predict_session(
      top_k=top_k,
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      apply_sigmoid=apply_sigmoid,
      apply_softmax=apply_softmax,
      sigmoid_sensitivity=sigmoid_sensitivity,
      default_confidence_threshold=default_confidence_threshold,
      custom_confidence_thresholds=custom_confidence_thresholds,
      custom_species_list=custom_species_list,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      show_stats=show_stats,
      progress_callback=progress_callback,
      max_n_files=max_n_arrays,
      device=device,
    ) as session:
      return session.run_arrays(input_arrays)
