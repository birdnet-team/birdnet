from __future__ import annotations

import multiprocessing
import numbers
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
import numpy.typing as npt
import psutil
from ordered_set import OrderedSet

from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats
from birdnet.acoustic.inference.core.tensor import AcousticTensorBase
from birdnet.core.backends import (
  OnnxBackend,
  TFBackend,
  VersionedAcousticBackendProtocol,
  VersionedBackendProtocol,
  on_apple_silicon,
  uses_mac_gpu,
)
from birdnet.core.base import ResultBase
from birdnet.core.coreml import COREML_PROVIDER
from birdnet.core.start_method import resolve_start_method
from birdnet.globals import ACOUSTIC_MODEL_VERSIONS
from birdnet.utils.audio_files import (
  SF_FORMATS,
  get_supported_audio_files_recursive,
  is_supported_audio_file,
)
from birdnet.utils.segments import duration_as_samples
from birdnet.utils.species_lists import validate_species_list

ResultType = TypeVar("ResultType", bound="ResultBase")
ConfigType = TypeVar("ConfigType", bound="SpecificConfigBase")
TensorType = TypeVar("TensorType", bound="AcousticTensorBase")


def _plain_number(value: numbers.Real | float) -> int | float:
  # A NumPy scalar becomes the Python number it stands for, so it serializes
  # like one; builtin ints and floats are returned unchanged.
  if isinstance(value, int | float):
    return value
  return int(value) if isinstance(value, numbers.Integral) else float(value)


@dataclass(frozen=True)
class ModelConfig:
  species_list: OrderedSet[str]
  path: Path
  version: ACOUSTIC_MODEL_VERSIONS
  segment_size_s: float
  sample_rate: int
  sig_fmin: int
  sig_fmax: int
  is_custom: bool
  backend_type: type[VersionedAcousticBackendProtocol]
  backend_kwargs: dict[str, Any]

  @property
  def segment_size_samples(self) -> int:
    return duration_as_samples(self.segment_size_s, self.sample_rate)

  @property
  def n_species(self) -> int:
    return len(self.species_list)

  @classmethod
  def validate_backend_supports_embeddings(
    cls, backend: type[VersionedBackendProtocol]
  ) -> None:
    if not backend.supports_encoding():
      raise ValueError("loaded backend does not support embeddings")


@dataclass(frozen=True)
class ProcessingConfig:
  producers: int
  workers: int
  batch_size: int
  prefetch_ratio: int
  overlap_duration_s: float
  speed: float
  half_precision: bool
  max_audio_duration_min: float | None
  device: str | list[str]
  max_n_files: int

  @property
  def n_slots(self) -> int:
    n_slots = self.workers + (self.workers * self.prefetch_ratio)
    return n_slots

  @classmethod
  def validate_max_n_files(cls, max_n_files: Any) -> int:  # noqa: ANN401
    if not isinstance(max_n_files, int):
      raise TypeError("max_n_files must be an integer")
    if not max_n_files >= 1:
      raise ValueError("max_n_files must be >= 1")
    if not max_n_files <= 2**64:
      raise ValueError("max_n_files must be <= 2^64")
    return max_n_files

  @classmethod
  def validate_n_producers(cls, n_producers: Any) -> int:  # noqa: ANN401
    if not isinstance(n_producers, int):
      raise TypeError("n_producers must be an integer")
    if not n_producers >= 1:
      raise ValueError("n_producers must be >= 1")
    max_threads = multiprocessing.cpu_count() or 1
    if not n_producers <= max_threads:
      raise ValueError(f"n_producers must be <= {max_threads}")
    return n_producers

  @classmethod
  def validate_n_workers(cls, n_workers: Any) -> int:  # noqa: ANN401
    if not isinstance(n_workers, int):
      raise TypeError("n_workers must be an integer")
    if not n_workers >= 1:
      raise ValueError("n_workers must be >= 1")
    max_threads = psutil.cpu_count(logical=True) or 1

    if not n_workers <= max_threads:
      raise ValueError(f"n_workers must be <= {max_threads}")
    return n_workers

  @classmethod
  def validate_batch_size(cls, batch_size: Any) -> int:  # noqa: ANN401
    if not isinstance(batch_size, int):
      raise TypeError("batch size must be an integer")
    if not batch_size >= 1:
      raise ValueError("batch size must be >= 1")
    return batch_size

  @classmethod
  def validate_prefetch_ratio(cls, prefetch_ratio: Any) -> int:  # noqa: ANN401
    if not isinstance(prefetch_ratio, int):
      raise TypeError("prefetch_ratio must be an integer")
    if not prefetch_ratio >= 0:
      raise ValueError("prefetch_ratio must be >= 0")
    return prefetch_ratio

  @classmethod
  def validate_overlap_duration(
    cls,
    overlap_duration_s: Any,  # noqa: ANN401
    segment_size_s: float,
  ) -> float:
    assert segment_size_s > 0
    if not isinstance(overlap_duration_s, numbers.Real):
      raise TypeError("overlap duration must be a number")
    value = _plain_number(overlap_duration_s)
    if not 0 <= value < segment_size_s:
      raise ValueError(f"overlap duration must be in [0, {segment_size_s})")
    return value

  @classmethod
  def validate_device_names(
    cls,
    device: Any | list[Any],  # noqa: ANN401
  ) -> str | list[str]:
    if isinstance(device, str):
      if "GPU" not in device and "CPU" not in device:
        raise ValueError("device must contain 'CPU' or 'GPU'")
    elif isinstance(device, list):
      for d in device:
        if not isinstance(d, str):
          raise TypeError("device must be a string or a list of strings")
        cls.validate_device_names(d)
    else:
      raise TypeError("device must be a string or a list of strings")
    return device

  @classmethod
  def validate_device(
    cls,
    device: Any | list[Any],  # noqa: ANN401
    workers: int,
  ) -> str | list[str]:
    if isinstance(device, list) and len(device) != workers:
      raise ValueError(
        f"length of device list ({len(device)}) must match number of "
        f"workers ({workers})"
      )
    return cls.validate_device_names(device)

  @classmethod
  def validate_device_for_backend(
    cls, device: str | list[str], backend_type: type[VersionedBackendProtocol]
  ) -> None:
    if not issubclass(backend_type, TFBackend):
      return
    for name in device if isinstance(device, list) else [device]:
      if name != "CPU":
        raise ValueError(
          f"device '{name}' is not available for the '{backend_type.name()}' "
          "backend: its TFLite interpreter runs on the CPU only, so device must "
          "be 'CPU'"
        )

  @classmethod
  def validate_mac_gpu(
    cls,
    device: str | list[str],
    backend_type: type[VersionedBackendProtocol],
    segment_size_s: float,
    sample_rate: int,
    is_custom: bool,
    start_method: str,
  ) -> None:
    """Reject what CoreML, which runs an onnx model on a Mac's GPU, cannot do.

    The other backends look for a GPU of their own when they load.
    """
    if not uses_mac_gpu(device) or not issubclass(backend_type, OnnxBackend):
      return
    on_cpu = "Pass device='CPU' to run on the CPU."
    names = device if isinstance(device, list) else [device]
    gpu = next(name for name in names if "GPU" in name)
    if not on_apple_silicon():
      raise ValueError(
        f"device '{gpu}' is not available on this Mac: birdnet runs a Mac's GPU "
        f"through CoreML, on Apple silicon only. {on_cpu}"
      )
    for name in names:
      if "GPU" in name and name not in ("GPU", "GPU:0"):
        raise ValueError(
          f"device '{name}' is not available: a Mac has one GPU, device 'GPU'."
        )
    samples = backend_type.coreml_input_samples()
    if samples is None or is_custom:
      raise ValueError(
        f"device '{gpu}' is not available for this model on a Mac: with the "
        "'onnx' backend, CoreML runs the official acoustic 3.0 model in 'fp32' "
        f"only. {on_cpu}"
      )
    if duration_as_samples(segment_size_s, sample_rate) != samples:
      fixed_s = samples / sample_rate
      raise ValueError(
        f"segment_size_s={segment_size_s} is not available on a Mac's GPU: CoreML "
        f"runs this model with segments of {fixed_s} s only. Use "
        f"segment_size_s={fixed_s}, or pass device='CPU' for other lengths."
      )
    if start_method != "spawn":
      # macOS ends a forked process that uses CoreML.
      raise ValueError(
        f"device '{gpu}' on a Mac needs the 'spawn' start method, which is "
        f"birdnet's default; the method in use is '{start_method}'. {on_cpu}"
      )
    import onnxruntime as ort

    if COREML_PROVIDER not in ort.get_available_providers():
      raise ValueError(
        f"device '{gpu}' is not available: the installed ONNX Runtime "
        f"{ort.__version__} has no '{COREML_PROVIDER}'. {on_cpu}"
      )

  @classmethod
  def validate_half_precision(cls, half_precision: Any) -> bool:  # noqa: ANN401
    if not isinstance(half_precision, bool):
      raise TypeError("half_precision must be a boolean")
    return half_precision

  @classmethod
  def validate_max_audio_duration_min(cls, max_audio_duration_min: Any) -> float:  # noqa: ANN401
    if not isinstance(max_audio_duration_min, numbers.Real):
      raise TypeError("max_audio_duration_min must be a number")
    value = _plain_number(max_audio_duration_min)
    if not value > 0:
      raise ValueError("max_audio_duration_min must be > 0")
    return value

  @classmethod
  def validate_speed(cls, speed: Any) -> float:  # noqa: ANN401
    if not isinstance(speed, numbers.Real):
      raise TypeError("speed must be a number")
    value = float(speed)
    if not 0.01 <= value <= 100.0:
      raise ValueError("speed must be in the range [0.01, 100.0]")
    return value


@dataclass(frozen=True)
class FilteringConfig:
  bandpass_fmin: int
  bandpass_fmax: int

  @classmethod
  def validate_bandpass_frequencies(
    cls,
    bandpass_fmin: Any,  # noqa: ANN401
    bandpass_fmax: Any,  # noqa: ANN401
    supported_fmin: int,
    supported_fmax: int,
  ) -> tuple[int, int]:
    if bandpass_fmin is None:
      raise ValueError("bandpass minimum frequency must be specified")
    if bandpass_fmax is None:
      raise ValueError("bandpass maximum frequency must be specified")

    if not isinstance(bandpass_fmin, int) or not isinstance(bandpass_fmax, int):
      raise TypeError("bandpass frequencies must be integers")

    if not supported_fmin <= bandpass_fmin < bandpass_fmax <= supported_fmax:
      raise ValueError(
        "bandpass frequencies must be in the range "
        f"[{supported_fmin}, {supported_fmax}] and fmin < fmax"
      )
    return bandpass_fmin, bandpass_fmax


@dataclass(frozen=True)
class OutputConfig:
  show_stats: None | Literal["minimal", "progress", "benchmark"]
  progress_callback: Callable[[AcousticProgressStats], None] | None

  # Fired once per input file as soon as that file is fully processed, with a
  # single-file result. Unlike ``progress_callback`` this is independent of
  # ``show_stats`` and enables streaming per-file persistence (e.g. resumable
  # analysis). Only supported for file inputs. Typed loosely to avoid importing
  # the (heavy) result module here; the concrete type depends on the session:
  # ``AcousticFilePredictionResult`` for predictions,
  # ``AcousticFileEncodingResult`` for encodings.
  file_completion_callback: Callable[[Any], None] | None = None
  # Whether a run with the callback also returns the segments of every file.
  keep_result: bool = True

  @classmethod
  def validate_show_stats(
    cls,
    show_stats: Any,  # noqa: ANN401
  ) -> Literal["minimal", "progress", "benchmark"]:
    if show_stats is not None and show_stats not in (
      "minimal",
      "progress",
      "benchmark",
    ):
      raise ValueError("show stats must be one of 'minimal', 'progress' or 'benchmark'")
    return show_stats


@dataclass(frozen=True)
class SpecificConfigBase:
  pass


@dataclass(frozen=True)
class EncodingConfig(SpecificConfigBase):
  emb_dim: int


@dataclass(frozen=True)
class PredictionConfig(SpecificConfigBase):
  top_k: int | None
  default_confidence_threshold: float | None
  custom_confidence_thresholds: dict[str, float] | None
  custom_species_list: set[str] | None
  apply_sigmoid: bool
  apply_softmax: bool
  sigmoid_sensitivity: float | None

  @classmethod
  def validate_top_k(
    cls,
    top_k: Any,  # noqa: ANN401
    max_value: int,
  ) -> int:
    if not isinstance(top_k, int):
      raise TypeError("top k must be an integer")
    if not 1 <= top_k <= max_value:
      raise ValueError(f"top k must be in the range [1, {max_value}]")
    return top_k

  @classmethod
  def validate_default_confidence_threshold(
    cls,
    default_confidence_threshold: Any,  # noqa: ANN401
  ) -> float:
    if not isinstance(default_confidence_threshold, numbers.Real):
      raise TypeError("default confidence threshold must be a number")
    return float(default_confidence_threshold)

  @classmethod
  def validate_custom_confidence_thresholds(
    cls,
    custom_confidence_thresholds: Any,  # noqa: ANN401
    model_species: Collection[str],
  ) -> dict[str, float]:
    if not isinstance(custom_confidence_thresholds, dict):
      raise TypeError("custom confidence thresholds must be a dictionary")
    for k, v in custom_confidence_thresholds.items():
      if not isinstance(k, str):
        raise TypeError("custom confidence threshold keys must be strings")
      if k not in model_species:
        raise ValueError(f"species '{k}' is not available in the model")
      if not isinstance(v, numbers.Real):
        raise TypeError("custom confidence threshold values must be numbers")
    return custom_confidence_thresholds

  @classmethod
  def validate_custom_species_list(
    cls,
    custom_species_list: Any,  # noqa: ANN401
    model_species: Collection[str],
  ) -> set[str]:
    if isinstance(custom_species_list, Path | str):
      custom_species_list_path = Path(custom_species_list)
      custom_species_list = validate_species_list(custom_species_list_path)
    elif not isinstance(custom_species_list, Collection):
      raise TypeError(
        "custom species list must be a str, path or collection (list, set, tuple, etc.)"
      )

    for species in custom_species_list:
      if not isinstance(species, str):
        raise TypeError("custom species list must contain strings")
      if species not in model_species:
        raise ValueError(f"species '{species}' is not available in the model")
    return set(custom_species_list)

  @classmethod
  def validate_sigmoid_sensitivity(
    cls,
    sigmoid_sensitivity: Any,  # noqa: ANN401
  ) -> float:
    # None asks for the plain sigmoid, which Perch V2's default relies on.
    if sigmoid_sensitivity is None:
      return 1.0
    if not isinstance(sigmoid_sensitivity, numbers.Real):
      raise TypeError("sigmoid sensitivity must be a number")
    value = _plain_number(sigmoid_sensitivity)
    if not 0.5 <= value <= 1.5:
      raise ValueError("sigmoid sensitivity must be in the range [0.5, 1.5]")
    return value


@dataclass(frozen=True)
class InferenceConfig:
  model_conf: ModelConfig
  processing_conf: ProcessingConfig
  filtering_conf: FilteringConfig
  output_conf: OutputConfig
  # Effective multiprocessing start method for every process, queue and
  # synchronization primitive of this session's pipeline (see
  # resolve_start_method for the resolution rules). Resolved once at config
  # creation so parent and children always agree on it; stored as a string so
  # the config stays picklable.
  start_method: str = field(default_factory=resolve_start_method)

  @classmethod
  def validate_input_audio(
    cls,
    input_audios: Any | Iterable[Any],  # noqa: ANN401
  ) -> list[tuple[npt.NDArray, int]]:
    parsed_audio_arrays: list[tuple[npt.NDArray, int]] = []

    if isinstance(input_audios, tuple) and len(input_audios) > 0:
      input_audios = (input_audios,)

    if not isinstance(input_audios, Iterable):
      raise ValueError(f"Unsupported input type: {type(input_audios)}")

    for inp_data in input_audios:
      if not isinstance(inp_data, tuple):
        raise ValueError(f"Unsupported input type: {type(input_audios)}")

      if len(inp_data) != 2:
        raise ValueError(
          "Input audio tuple must have exactly two elements: "
          "(audio_array, sample_rate)."
        )

      audio_array, sample_rate = inp_data

      if not isinstance(audio_array, np.ndarray):
        raise ValueError(
          f"First element of input audio tuple must be a numpy ndarray, "
          f"got {type(audio_array)}."
        )

      if not isinstance(sample_rate, int):
        raise ValueError(
          f"Second element of input audio tuple must be an integer sample rate, "
          f"got {type(sample_rate)}."
        )

      if not sample_rate > 0:
        raise ValueError(f"Sample rate must be a positive integer, got {sample_rate}.")

      if not np.issubdtype(audio_array.dtype, np.integer) and not np.issubdtype(
        audio_array.dtype, np.floating
      ):
        raise ValueError(
          f"Audio array must have an integer or floating-point dtype, "
          f"got {audio_array.dtype}."
        )

      parsed_audio_arrays.append((audio_array, sample_rate))

    if len(parsed_audio_arrays) == 0:
      raise ValueError("No audio arrays were found in the provided input data.")

    return parsed_audio_arrays

  @classmethod
  def validate_input_files(
    cls,
    input_files: Any | Iterable[Any],  # noqa: ANN401
  ) -> list[Path]:
    parsed_audio_paths: set[Path] = set()

    if isinstance(input_files, Path | str):
      input_files = (Path(input_files),)

    if not isinstance(input_files, Iterable):
      raise ValueError(f"Unsupported input type: {type(input_files)}")

    for inp_audio in input_files:
      if not isinstance(inp_audio, Path | str):
        raise ValueError(f"Unsupported input type: {type(inp_audio)}")

      inp_path = Path(inp_audio)

      if not inp_path.exists():
        raise ValueError(f"Input path '{inp_path}' was not found.")

      if inp_path.is_file():
        if not is_supported_audio_file(inp_path):
          raise ValueError(
            f"Input file '{inp_path}' is not a supported audio format! "
            f"Supported formats: {sorted(SF_FORMATS)}."
          )
        parsed_audio_paths.add(inp_path.absolute())
      else:
        assert inp_path.is_dir()
        parsed_audio_paths.update(get_supported_audio_files_recursive(inp_path))

    for p in parsed_audio_paths:
      assert p.is_absolute()

    if len(parsed_audio_paths) == 0:
      raise ValueError("No valid audio files were found in the provided input paths.")

    result = sorted(parsed_audio_paths)
    return result
