from __future__ import annotations

from birdnet.core.backends import (
  OnnxBackend,
  VersionedGeoBackendProtocol,
)
from birdnet.geo.models.v4_0.model import (
  _GEO_INPUT_FEATURES,
  _YEAR_ROUND_WEEK_INPUTS,
  _GeoSingleFileDownloaderV4_0,
)
from birdnet.globals import (
  MODEL_BACKEND_ONNX,
  MODEL_PRECISION_FP16,
  MODEL_PRECISION_FP32,
  MODEL_PRECISION_INT8,
  MODEL_PRECISIONS,
)
from birdnet.utils.downloads import ModelInfo

# The fp16 and int8 files store their weights at that precision and compute in
# float32, on float32 inputs and outputs.
models: dict[MODEL_PRECISIONS, ModelInfo] = {
  MODEL_PRECISION_FP32: ModelInfo(
    dl_url="https://github.com/birdnet-team/geomodel/releases/download/v4.0/BirdNET+_Geomodel_V4.0_Global_17K_FP32.onnx",
    dl_file_name="BirdNET+_Geomodel_V4.0_Global_17K_FP32.onnx",
    dl_size=37515540,
    file_size=37515540,
    sha256="2e33a2b002ce476b8428cd9775ab9100aa590949aa3aa9679bc5797fa738b633",
  ),
  MODEL_PRECISION_FP16: ModelInfo(
    dl_url="https://github.com/birdnet-team/geomodel/releases/download/v4.0/BirdNET+_Geomodel_V4.0_Global_17K_FP16.onnx",
    dl_file_name="BirdNET+_Geomodel_V4.0_Global_17K_FP16.onnx",
    dl_size=18997413,
    file_size=18997413,
    sha256="ba77c7e49da88e8aa9874edd9e414e10917e250073b1870d989fa50969be5496",
  ),
  MODEL_PRECISION_INT8: ModelInfo(
    dl_url="https://github.com/birdnet-team/geomodel/releases/download/v4.0/BirdNET+_Geomodel_V4.0_Global_17K_INT8.onnx",
    dl_file_name="BirdNET+_Geomodel_V4.0_Global_17K_INT8.onnx",
    dl_size=9891358,
    file_size=9891358,
    sha256="2fb2e30c276dbc67015d1b89e2daf8726525a3bc834ee9d641650846e15b6641",
  ),
}


class GeoOnnxDownloaderV4_0(_GeoSingleFileDownloaderV4_0):
  _backend = MODEL_BACKEND_ONNX
  _models = models


class _GeoOnnxBackendV4_0(OnnxBackend, VersionedGeoBackendProtocol):
  @classmethod
  def prediction_out_idx(cls) -> int:
    return 0

  @classmethod
  def supports_encoding(cls) -> bool:
    return False

  @classmethod
  def encoding_out_idx(cls) -> int | None:
    return None

  @classmethod
  def probe_input_size_samples(cls) -> int:
    return _GEO_INPUT_FEATURES

  @classmethod
  def year_round_week_inputs(cls) -> tuple[float, ...]:
    return _YEAR_ROUND_WEEK_INPUTS


class GeoOnnxBackendFP32V4_0(_GeoOnnxBackendV4_0):
  @classmethod
  def precision(cls) -> MODEL_PRECISIONS:
    return MODEL_PRECISION_FP32


class GeoOnnxBackendFP16V4_0(_GeoOnnxBackendV4_0):
  @classmethod
  def precision(cls) -> MODEL_PRECISIONS:
    return MODEL_PRECISION_FP16


class GeoOnnxBackendInt8V4_0(_GeoOnnxBackendV4_0):
  @classmethod
  def precision(cls) -> MODEL_PRECISIONS:
    return MODEL_PRECISION_INT8
