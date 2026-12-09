from __future__ import annotations

from pathlib import Path

from birdnet.core.backends import (
  TorchBackend,
  VersionedGeoBackendProtocol,
)
from birdnet.geo.models.v4_0.model import (
  _GEO_INPUT_FEATURES,
  _YEAR_ROUND_WEEK_INPUTS,
  _GeoSingleFileDownloaderV4_0,
)
from birdnet.globals import (
  MODEL_BACKEND_PT,
  MODEL_PRECISION_FP32,
  MODEL_PRECISIONS,
)
from birdnet.utils.downloads import ModelInfo

# The release also has BirdNET+_Geomodel_V4.0_Global_17K_FP32.pt, which its
# notes describe as the checkpoint the geomodel repository's own code loads. The
# TorchScript export is the file for torch.jit.load.
models: dict[MODEL_PRECISIONS, ModelInfo] = {
  MODEL_PRECISION_FP32: ModelInfo(
    dl_url="https://github.com/birdnet-team/geomodel/releases/download/v4.0/BirdNET+_Geomodel_V4.0_Global_17K_TorchScript.pt",
    dl_file_name="BirdNET+_Geomodel_V4.0_Global_17K_TorchScript.pt",
    dl_size=37470453,
    file_size=37470453,
    sha256="2c15e4b50011f062ce032e14f23c3a8e9f50e15e9e5f9c5e13e9e257c4ff7d2d",
  ),
}


class GeoPTDownloaderV4_0(_GeoSingleFileDownloaderV4_0):
  _backend = MODEL_BACKEND_PT
  _models = models

  # The single precision stays callable without an argument.
  @classmethod
  def _get_model_path(cls, precision: MODEL_PRECISIONS = MODEL_PRECISION_FP32) -> Path:
    return super()._get_model_path(precision)

  @classmethod
  def _check_geo_model_available(
    cls, precision: MODEL_PRECISIONS = MODEL_PRECISION_FP32
  ) -> bool:
    return super()._check_geo_model_available(precision)

  @classmethod
  def _download_model(cls, precision: MODEL_PRECISIONS = MODEL_PRECISION_FP32) -> None:
    return super()._download_model(precision)


# Unlike the 3.0 export, the TorchScript module returns scores, as the other
# formats do: prediction_needs_sigmoid stays False.
class GeoPTBackendFP32V4_0(TorchBackend, VersionedGeoBackendProtocol):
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
  def precision(cls) -> MODEL_PRECISIONS:
    return MODEL_PRECISION_FP32

  @classmethod
  def year_round_week_inputs(cls) -> tuple[float, ...]:
    return _YEAR_ROUND_WEEK_INPUTS
