from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from pathlib import Path
from typing import Literal, final

import numpy.typing as npt
from ordered_set import OrderedSet

from birdnet.acoustic.inference.configs import InferenceConfig
from birdnet.acoustic.inference.core.encoding.encoding_result import (
  AcousticEncodingResultBase,
  AcousticFileEncodingResult,
)
from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats
from birdnet.acoustic.inference.core.prediction.prediction_result import (
  AcousticFilePredictionResult,
  AcousticPredictionResultBase,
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
  @classmethod
  @final
  def get_version(cls) -> ACOUSTIC_MODEL_VERSIONS:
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
    """Return the 6,522 classes of the official 2.4 output.

    Species, plus 11 classes that are not: Dog, Engine, Environmental,
    Fireworks, Gun, Human non-vocal, Human vocal, Human whistle, Noise, Power
    tools and Siren.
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
    show_stats: None | Literal["minimal", "progress", "benchmark"] = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
    max_n_files: int = 65_536,  # Limit to avoid excessive memory usage
    on_file_complete: Callable[[AcousticFileEncodingResult], None] | None = None,
  ) -> AcousticEncodingSession:
    """Create an encoding session with explicit resource configuration.

    Args:
      n_producers: Processes tasked with producing audio batches.
      n_workers: Optional worker count for backend processing.
      batch_size: Number of records evaluated per inference call.
      prefetch_ratio: How many batches to decode ahead of processing.
      overlap_duration_s: Seconds of overlap between sliding windows.
      speed: Resampling multiplier to accommodate different recording speeds.
      bandpass_fmin: Lower bound for the bandpass filter in Hz.
      bandpass_fmax: Upper bound for the bandpass filter in Hz.
      half_precision: Cast the model's outputs to float16 after inference;
        inference itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment
        indices are sized for; ``None`` sizes them for any length. An input with
        more segments than they can hold raises an error.
      show_stats: Level of statistics logging to emit.
      progress_callback: Optional callback to report progress. Invoked from a
        background worker thread, inheriting a copy of the caller's context
        (contextvars) as captured when the call starts.
      device: Target device(s) for running the backend.
      max_n_files: Upper bound on files to limit resource consumption.
      on_file_complete: Optional callback fired once per input file as soon as
        that file is fully processed, receiving a single-file
        AcousticFileEncodingResult (invalid files are reported with their input
        marked unprocessable). Enables streaming per-file persistence. Invoked
        from a background thread with a copy of the caller's context; file
        inputs only (not run_arrays). A callback that raises cancels the run.

    Returns:
      AcousticEncodingSession: Session capable of running encodings.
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
    apply_softmax: bool = False,
  ) -> AcousticPredictionSession:
    """Create a prediction session allowing manual control over the inference lifecycle.

    Args:
      top_k: Number of highest-confidence results to return per segment.
      n_producers: Processes tasked with producing audio batches.
      n_workers: Optional worker count for backend processing.
      batch_size: Number of records evaluated per inference call.
      prefetch_ratio: How many batches to decode ahead of processing.
      overlap_duration_s: Seconds of overlap between sliding windows.
      bandpass_fmin: Lower bound for the bandpass filter in Hz.
      bandpass_fmax: Upper bound for the bandpass filter in Hz.
      speed: Resampling multiplier to accommodate different recording speeds.
      apply_sigmoid: Whether to transform logits with a sigmoid. When False, output
        scores are raw logits and thresholds are interpreted in logit space rather than
        as sigmoid scores.
      apply_softmax: Whether to transform logits with a softmax. When False, output
        scores are raw logits unless apply_sigmoid=True.
      sigmoid_sensitivity: Shifts the logits by ``10 * (sigmoid_sensitivity - 1)``
        before the sigmoid, so values above 1.0 raise the scores and values below
        lower them; between 0.5 and 1.5, ``None`` means 1.0. Ignored with
        ``apply_sigmoid=False``.
      default_confidence_threshold: Base threshold to emit a detection.
        When apply_sigmoid=True this is a sigmoid score (range 0 to 1);
        when apply_sigmoid=False it is a logit value.
      custom_confidence_thresholds: Species-specific override thresholds.
      custom_species_list: Path or iterable defining a subset of species.
      half_precision: Cast the model's outputs to float16 after inference;
        inference itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment
        indices are sized for; ``None`` sizes them for any length. An input with
        more segments than they can hold raises an error.
      show_stats: Level of statistics logging to emit.
      progress_callback: Optional callback to report progress. Invoked from a
        background worker thread, inheriting a copy of the caller's context
        (contextvars) as captured when the call starts.
      device: Target device(s) for running the backend.
      max_n_files: Upper bound on files to limit resource consumption.
      on_file_complete: Optional callback fired once per input file as soon as
        that file is fully processed, receiving a single-file
        AcousticFilePredictionResult (invalid files are reported with their
        input marked unprocessable). Enables streaming per-file persistence
        (e.g. resumable analysis). Invoked from a background thread with a copy
        of the caller's context; file inputs only (not run_arrays). A callback
        that raises cancels the run.

    A Raven export (``load_custom(.., "pb", .., is_raven=True)``) applies the
    sigmoid inside its graph, so ``apply_sigmoid=True`` returns its scores as
    they are. A ``sigmoid_sensitivity`` other than ``1.0`` is applied on logits
    recovered from those scores; ``apply_sigmoid=False`` returns the raw scores
    and ignores the sensitivity, as for a TFLite export. ``apply_softmax=True``
    raises a ``ValueError``, as for the V3.0 models.

    Returns:
      AcousticPredictionSession: Session capable of running predictions.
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
    show_stats: None | Literal["minimal", "progress", "benchmark"] = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
    on_file_complete: Callable[[AcousticFileEncodingResult], None] | None = None,
  ) -> AcousticEncodingResultBase:
    """Run encoding with the BirdNET 2.4 model on files or paths to obtain embeddings.

    Args:
      inp: Path(s) or string(s) pointing to audio files to encode.
      n_producers: Processes tasked with producing audio batches.
      n_workers: Optional worker count for backend processing.
      batch_size: Number of records evaluated per inference call.
      prefetch_ratio: How many batches to decode ahead of processing.
      overlap_duration_s: Seconds of overlap between sliding windows.
      speed: Resampling multiplier to accommodate different recording speeds.
      bandpass_fmin: Lower bound for the bandpass filter in Hz.
      bandpass_fmax: Upper bound for the bandpass filter in Hz.
      half_precision: Cast the model's outputs to float16 after inference;
        inference itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment
        indices are sized for; ``None`` sizes them for any length. An input with
        more segments than they can hold raises an error.
      show_stats: Level of statistics logging to emit.
      progress_callback: Optional callback to report progress. Invoked from a
        background worker thread, inheriting a copy of the caller's context
        (contextvars) as captured when the call starts.
      device: Target device(s) for running the backend.
      on_file_complete: Optional callback fired once per input file as soon as
        that file is fully processed, receiving a single-file
        AcousticFileEncodingResult (invalid files are reported with their input
        marked unprocessable). Enables streaming per-file persistence. Invoked
        from a background thread with a copy of the caller's context; file
        inputs only (not encode_arrays). A callback that raises cancels the run.

    Returns:
      AcousticEncodingResultBase: Object containing embeddings for each file.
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
    show_stats: None | Literal["minimal", "progress", "benchmark"] = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
  ) -> AcousticEncodingResultBase:
    """Run encoding with the BirdNET 2.4 model directly on in-memory audio arrays.

    Args:
      inp: Tuple(s) of (audio ndarray, sampling rate).
      n_producers: Processes generating batches from the arrays.
      n_workers: Optional worker count for backend processing.
      batch_size: Number of records evaluated per inference call.
      prefetch_ratio: How many batches to decode ahead of processing.
      overlap_duration_s: Seconds of overlap between sliding windows.
      speed: Resampling multiplier to accommodate different recording speeds.
      bandpass_fmin: Lower bound for the bandpass filter in Hz.
      bandpass_fmax: Upper bound for the bandpass filter in Hz.
      half_precision: Cast the model's outputs to float16 after inference;
        inference itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment
        indices are sized for; ``None`` sizes them for any length. An input with
        more segments than they can hold raises an error.
      show_stats: Level of statistics logging to emit.
      progress_callback: Optional callback to report progress. Invoked from a
        background worker thread, inheriting a copy of the caller's context
        (contextvars) as captured when the call starts.
      device: Target device(s) for running the backend.

    Returns:
      AcousticEncodingResultBase: Object containing embeddings for each input array.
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
    apply_softmax: bool = False,
  ) -> AcousticPredictionResultBase:
    """Run prediction with the BirdNET 2.4 model on files or paths with configurable
    inference options.

    This method creates one prediction session for the call. The session shuts down
    its producer and worker processes before this method returns, including when
    inference raises an exception.

    Args:
      inp: Path(s) or string(s) pointing to audio files to analyze.
      top_k: Number of highest-confidence results to return per segment.
      n_producers: Processes tasked with producing audio batches.
      n_workers: Number of inference worker processes. ``None`` starts as many
        as there are physical CPU cores, or fewer when the memory available to
        this process (a cgroup limit included) would not hold that many: each
        worker holds its own copy of the model, so peak memory grows with the
        count. With a list of devices ``None`` starts one worker for each entry,
        and with a Mac's GPU one worker.
        The decision and its estimate are logged at INFO. Pass a fixed integer
        to meet a scheduler or container process limit, to override the
        estimate, or for a GPU, whose memory the estimate does not know: every
        worker loads the model into it. In the cases the pipeline guards against, a
        worker killed by the operating system to reclaim memory, including while
        it is processing a batch, is reported as an error naming the dead worker
        rather than hanging the call (see issue #73). Lowering ``n_workers`` or
        ``batch_size`` reduces peak memory and with it how likely such a kill is,
        but cannot rule it out.
      batch_size: Number of records evaluated per inference call.
      prefetch_ratio: How many batches to decode ahead of processing.
      overlap_duration_s: Seconds of overlap between sliding windows.
      bandpass_fmin: Lower bound for the bandpass filter in Hz.
      bandpass_fmax: Upper bound for the bandpass filter in Hz.
      speed: Resampling multiplier to accommodate different recording speeds.
      apply_sigmoid: Whether to transform logits with a sigmoid.
        When False, output scores are raw logits and thresholds are interpreted in logit
        space rather than as sigmoid scores.
      apply_softmax: Whether to transform logits with a softmax. When False, output
        scores are raw logits unless apply_sigmoid=True.
      sigmoid_sensitivity: Shifts the logits by ``10 * (sigmoid_sensitivity - 1)``
        before the sigmoid, so values above 1.0 raise the scores and values below
        lower them; between 0.5 and 1.5, ``None`` means 1.0. Ignored with
        ``apply_sigmoid=False``.
      default_confidence_threshold: Base threshold to emit a detection.
        When apply_sigmoid=True this is a sigmoid score (range 0 to 1);
        when apply_sigmoid=False it is a logit value.
      custom_confidence_thresholds: Species-specific override thresholds.
      custom_species_list: Path or iterable defining a subset of species.
      half_precision: Cast the model's outputs to float16 after inference;
        inference itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment
        indices are sized for; ``None`` sizes them for any length. An input with
        more segments than they can hold raises an error.
      device: Target device(s) for running the backend.
      show_stats: Level of statistics logging to emit.
      progress_callback: Optional callback to report progress. Invoked from a
        background worker thread, inheriting a copy of the caller's context
        (contextvars) as captured when the call starts.
      on_file_complete: Optional callback fired once per input file as soon as
        that file is fully processed, receiving a single-file
        AcousticFilePredictionResult (invalid files are reported with their
        input marked unprocessable). Enables streaming per-file persistence
        (e.g. resumable analysis). Invoked from a background thread with a copy
        of the caller's context; file inputs only (not predict_arrays). A callback
        that raises cancels the run.

    A Raven export (``load_custom(.., "pb", .., is_raven=True)``) applies the
    sigmoid inside its graph, so ``apply_sigmoid=True`` returns its scores as
    they are. A ``sigmoid_sensitivity`` other than ``1.0`` is applied on logits
    recovered from those scores; ``apply_sigmoid=False`` returns the raw scores
    and ignores the sensitivity, as for a TFLite export. ``apply_softmax=True``
    raises a ``ValueError``, as for the V3.0 models.

    Returns:
      AcousticPredictionResultBase: Object containing detected species and confidence
        scores.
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
  ) -> AcousticPredictionResultBase:
    """Run prediction with the BirdNET 2.4 model directly on in-memory audio arrays.

    Args:
      inp: Tuple(s) of (audio ndarray, sampling rate).
      top_k: Number of highest-confidence results to return per segment.
      n_producers: Processes generating batches from the arrays.
      n_workers: Optional worker count for backend processing.
      batch_size: Number of records evaluated per inference call.
      prefetch_ratio: How many batches to decode ahead of processing.
      overlap_duration_s: Seconds of overlap between sliding windows.
      bandpass_fmin: Lower bound for the bandpass filter in Hz.
      bandpass_fmax: Upper bound for the bandpass filter in Hz.
      speed: Resampling multiplier to accommodate different recording speeds.
      apply_sigmoid: Whether to transform logits with a sigmoid.
        When False, output scores are raw logits and thresholds are interpreted in
        logit space rather than as sigmoid scores.
      apply_softmax: Whether to transform logits with a softmax. When False, output
        scores are raw logits unless apply_sigmoid=True.
      sigmoid_sensitivity: Shifts the logits by ``10 * (sigmoid_sensitivity - 1)``
        before the sigmoid, so values above 1.0 raise the scores and values below
        lower them; between 0.5 and 1.5, ``None`` means 1.0. Ignored with
        ``apply_sigmoid=False``.
      default_confidence_threshold: Base threshold to emit a detection.
        When apply_sigmoid=True this is a sigmoid score (range 0 to 1);
        when apply_sigmoid=False it is a logit value.
      custom_confidence_thresholds: Species-specific override thresholds.
      custom_species_list: Path or iterable defining a subset of species.
      half_precision: Cast the model's outputs to float16 after inference;
        inference itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment
        indices are sized for; ``None`` sizes them for any length. An input with
        more segments than they can hold raises an error.
      device: Target device(s) for running the backend.
      show_stats: Level of statistics logging to emit.
      progress_callback: Optional callback to report progress. Invoked from a
        background worker thread, inheriting a copy of the caller's context
        (contextvars) as captured when the call starts.

    A Raven export (``load_custom(.., "pb", .., is_raven=True)``) applies the
    sigmoid inside its graph, so ``apply_sigmoid=True`` returns its scores as
    they are. A ``sigmoid_sensitivity`` other than ``1.0`` is applied on logits
    recovered from those scores; ``apply_sigmoid=False`` returns the raw scores
    and ignores the sensitivity, as for a TFLite export. ``apply_softmax=True``
    raises a ``ValueError``, as for the V3.0 models.

    Returns:
      AcousticPredictionResultBase: Object containing detected species and confidence
        scores.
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
