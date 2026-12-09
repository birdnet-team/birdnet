from __future__ import annotations

from typing import TYPE_CHECKING

from birdnet.core.backends import (
  TFBackend,
  VersionedGeoBackendProtocol,
)
from birdnet.geo.models.v4_0.model import (
  _YEAR_ROUND_WEEK_INPUTS,
  _GeoSingleFileDownloaderV4_0,
)
from birdnet.globals import (
  MODEL_BACKEND_TF,
  MODEL_PRECISION_FP16,
  MODEL_PRECISION_FP32,
  MODEL_PRECISIONS,
)
from birdnet.utils.downloads import ModelInfo

if TYPE_CHECKING:
  from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter
  from tensorflow.lite.python.interpreter import Interpreter as TFInterpreter

models: dict[MODEL_PRECISIONS, ModelInfo] = {
  MODEL_PRECISION_FP16: ModelInfo(
    dl_url="https://github.com/birdnet-team/geomodel/releases/download/v4.0/BirdNET+_Geomodel_V4.0_Global_17K_FP16.tflite",
    dl_file_name="BirdNET+_Geomodel_V4.0_Global_17K_FP16.tflite",
    dl_size=18885188,
    file_size=18885188,
    sha256="ffdeb492b040a4e0120d8057876a5b32416a55f673e921dc63df859c79c88210",
  ),
  MODEL_PRECISION_FP32: ModelInfo(
    dl_url="https://github.com/birdnet-team/geomodel/releases/download/v4.0/BirdNET+_Geomodel_V4.0_Global_17K_FP32.tflite",
    dl_file_name="BirdNET+_Geomodel_V4.0_Global_17K_FP32.tflite",
    dl_size=37586128,
    file_size=37586128,
    sha256="4e463d51376bc3272cbf1069a6d99620874f18ee7a6aa9e3b050ad01c1bf24a6",
  ),
}


class GeoTFDownloaderV4_0(_GeoSingleFileDownloaderV4_0):
  _backend = MODEL_BACKEND_TF
  _models = models


class _GeoTFBackendV4_0(TFBackend, VersionedGeoBackendProtocol):
  def _resolve_tensor_indices(
    self, interp: LiteRTInterpreter | TFInterpreter
  ) -> tuple[int, int, int | None]:
    # Read from the file: the output's index differs between the exports.
    inputs = interp.get_input_details()
    outputs = interp.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
      raise ValueError(
        f"Model '{self._model_path.absolute()}' has {len(inputs)} inputs and "
        f"{len(outputs)} outputs, but a geo 4.0 model has one of each."
      )
    return int(inputs[0]["index"]), int(outputs[0]["index"]), None

  @classmethod
  def supports_encoding(cls) -> bool:
    return False

  @classmethod
  def max_batch_size(cls) -> int | None:
    # The export fixes the batch dimension to 1 (input shape signature [1, 3]).
    return 1

  @classmethod
  def year_round_week_inputs(cls) -> tuple[float, ...]:
    return _YEAR_ROUND_WEEK_INPUTS


class GeoTFBackendFP32V4_0(_GeoTFBackendV4_0):
  @classmethod
  def precision(cls) -> MODEL_PRECISIONS:
    return MODEL_PRECISION_FP32


class GeoTFBackendFP16V4_0(_GeoTFBackendV4_0):
  @classmethod
  def precision(cls) -> MODEL_PRECISIONS:
    return MODEL_PRECISION_FP16
