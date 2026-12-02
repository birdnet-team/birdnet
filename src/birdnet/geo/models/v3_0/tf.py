from __future__ import annotations

import importlib.metadata
import sys

from birdnet.core.backends import (
  PinnedTFBackend,
  VersionedGeoBackendProtocol,
  _get_major_minor_version,
  check_is_intel_macos,
)
from birdnet.geo.models.v3_0.model import (
  _YEAR_ROUND_WEEK_INPUTS,
  _GeoSingleFileDownloaderV3_0,
)
from birdnet.globals import (
  LIBRARY_LITERT,
  LIBRARY_TYPES,
  MODEL_BACKEND_TF,
  MODEL_PRECISION_FP16,
  MODEL_PRECISION_FP32,
  MODEL_PRECISION_INT8,
  MODEL_PRECISIONS,
)
from birdnet.utils.downloads import ModelInfo
from birdnet.utils.logging_utils import suppress_native_stderr

_SUPPORTED_TF_VERSIONS = ((2, 18), (2, 19))
# TensorFlow 2.18 and 2.19 have wheels up to Python 3.12, and none for macOS x86_64.
_SUPPORTED_TF_LAST_PYTHON_MINOR = 12


def supported_tf_versions_for_v3_0() -> str:
  return " or ".join(f"{major}.{minor}" for major, minor in _SUPPORTED_TF_VERSIONS)


def supported_tf_unavailable_on() -> str | None:
  """Where a supported TensorFlow has no wheels, if that is here."""
  if check_is_intel_macos():
    return "macOS x86_64"
  if sys.version_info[:2] > (3, _SUPPORTED_TF_LAST_PYTHON_MINOR):
    return f"Python {sys.version_info.major}.{sys.version_info.minor}"
  return None


def check_tf_library_for_v3_0(library: LIBRARY_TYPES) -> None:
  if library == LIBRARY_LITERT:
    raise RuntimeError(
      "The geo model v3.0 TF backend is not supported with ai_edge_litert. "
      "Use library='tflite' or another backend, e.g. load('geo', '3.0', 'pb', ...) "
      "or, without TensorFlow, load('geo', '3.0', 'onnx', ...) / 'pt'."
    )


def check_tf_runtime_compatibility_for_v3_0(library: LIBRARY_TYPES) -> None:
  check_tf_library_for_v3_0(library)
  _check_tf_version_for_v3_0()


def _installed_tf_version() -> str:
  # The loader checks before anything imports TensorFlow, so the version comes
  # from the distribution's metadata; a build installed under another name has
  # to be imported to ask.
  try:
    return importlib.metadata.version("tensorflow")
  except importlib.metadata.PackageNotFoundError:
    with suppress_native_stderr():
      import tensorflow as tf

    version: str = tf.__version__
    return version


def _check_tf_version_for_v3_0() -> None:
  version = _installed_tf_version()
  if _get_major_minor_version(version) not in _SUPPORTED_TF_VERSIONS:
    unavailable_on = supported_tf_unavailable_on()
    no_wheels = (
      "" if unavailable_on is None else f", which have no wheels for {unavailable_on}"
    )
    raise RuntimeError(
      "The geo model v3.0 TF backend requires TensorFlow "
      f"{supported_tf_versions_for_v3_0()}{no_wheels}, but {version!r} is installed. "
      "Use another backend instead: load('geo', '3.0', 'pb', ...) on the installed "
      "TensorFlow, or 'onnx' or 'pt', which need none."
    )


models: dict[MODEL_PRECISIONS, ModelInfo] = {
  MODEL_PRECISION_INT8: ModelInfo(
    dl_url="https://github.com/birdnet-team/geomodel/releases/download/v3.0.4/BirdNET+_Geomodel_V3.0.4_Global_14K_INT8.tflite",
    dl_file_name="BirdNET+_Geomodel_V3.0.4_Global_14K_INT8.tflite",
    dl_size=4244200,
    file_size=4244200,
    sha256="58997b3656c8d8d8efb51308bcab54fd78d16b2ecbf93d9199051c0c622bca08",
  ),
  MODEL_PRECISION_FP16: ModelInfo(
    dl_url="https://github.com/birdnet-team/geomodel/releases/download/v3.0.4/BirdNET+_Geomodel_V3.0.4_Global_14K_FP16.tflite",
    dl_file_name="BirdNET+_Geomodel_V3.0.4_Global_14K_FP16.tflite",
    dl_size=7705320,
    file_size=7705320,
    sha256="bee9d29461404c76f812798747288f40d6e0143ce72dd825872a5b8785732e1f",
  ),
  MODEL_PRECISION_FP32: ModelInfo(
    dl_url="https://github.com/birdnet-team/geomodel/releases/download/v3.0.4/BirdNET+_Geomodel_V3.0.4_Global_14K_FP32.tflite",
    dl_file_name="BirdNET+_Geomodel_V3.0.4_Global_14K_FP32.tflite",
    dl_size=15317232,
    file_size=15317232,
    sha256="bffdfb18454a250205bd85240a1054eb5f43be5c419653d3979ef292c2e4ab3f",
  ),
}


class GeoTFDownloaderV3_0(_GeoSingleFileDownloaderV3_0):
  _backend = MODEL_BACKEND_TF
  _models = models


class _GeoTFBackendV3_0(PinnedTFBackend, VersionedGeoBackendProtocol):
  def load(self) -> None:
    check_tf_runtime_compatibility_for_v3_0(self._inference_library)
    super().load()

  @classmethod
  def in_idx(cls) -> int:
    return 0

  @classmethod
  def supports_encoding(cls) -> bool:
    return False

  @classmethod
  def encoding_out_idx(cls) -> int | None:
    return None

  @classmethod
  def year_round_week_inputs(cls) -> tuple[float, ...]:
    return _YEAR_ROUND_WEEK_INPUTS


class GeoTFBackendFP32V3_0(_GeoTFBackendV3_0):
  @classmethod
  def prediction_out_idx(cls) -> int:
    return 515

  @classmethod
  def precision(cls) -> MODEL_PRECISIONS:
    return MODEL_PRECISION_FP32


class GeoTFBackendFP16V3_0(_GeoTFBackendV3_0):
  @classmethod
  def prediction_out_idx(cls) -> int:
    return 586

  @classmethod
  def precision(cls) -> MODEL_PRECISIONS:
    return MODEL_PRECISION_FP16


class GeoTFBackendInt8V3_0(_GeoTFBackendV3_0):
  @classmethod
  def prediction_out_idx(cls) -> int:
    return 515

  @classmethod
  def precision(cls) -> MODEL_PRECISIONS:
    return MODEL_PRECISION_INT8
