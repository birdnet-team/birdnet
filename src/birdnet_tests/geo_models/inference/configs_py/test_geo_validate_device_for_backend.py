"""A geo model on the TFLite backend runs on the CPU only; other backends take a GPU."""

from __future__ import annotations

from pathlib import Path

import pytest
from ordered_set import OrderedSet

from birdnet.core.backends import TF_BACKEND_LIB_ARG
from birdnet.geo.inference.configs import ProcessingConfig
from birdnet.geo.inference.session import GeoPredictionSession
from birdnet.geo.models.v2_4.model import GeoModelV2_4
from birdnet.geo.models.v2_4.tf import GeoTFBackendFP32V2_4
from birdnet.geo.models.v3_0.onnx import GeoOnnxBackendFP32V3_0
from birdnet.geo.models.v3_0.tf import GeoTFBackendFP32V3_0
from birdnet.geo.models.v4_0.onnx import GeoOnnxBackendFP32V4_0
from birdnet.geo.models.v4_0.tf import GeoTFBackendFP32V4_0
from birdnet_tests.geo_models.inference.test_geo_session import FakeGeoBackend

pytestmark = pytest.mark.no_tf

_TFLITE_BACKENDS = pytest.mark.parametrize(
  "backend",
  [GeoTFBackendFP32V2_4, GeoTFBackendFP32V3_0, GeoTFBackendFP32V4_0],
  ids=["v2_4", "v3_0", "v4_0"],
)


def _not_available(device: str) -> str:
  return rf"^device '{device}' is not available for the 'tf' backend: .* must be 'CPU'$"


@_TFLITE_BACKENDS
@pytest.mark.parametrize("device", ["GPU", "GPU:0", "CPU:0"])
def test_a_tflite_backend_takes_the_cpu_only(backend: type, device: str) -> None:
  with pytest.raises(ValueError, match=_not_available(device)):
    ProcessingConfig.validate_device_for_backend(device, backend)


@_TFLITE_BACKENDS
def test_a_tflite_backend_takes_the_cpu(backend: type) -> None:
  ProcessingConfig.validate_device_for_backend("CPU", backend)


@pytest.mark.parametrize(
  "backend", [GeoOnnxBackendFP32V3_0, GeoOnnxBackendFP32V4_0, FakeGeoBackend]
)
def test_another_backend_takes_a_gpu(backend: type) -> None:
  ProcessingConfig.validate_device_for_backend("GPU:1", backend)


def _model(tmp_path: Path) -> GeoModelV2_4:
  model_path = tmp_path / "model-fp32.tflite"
  model_path.touch()
  return GeoModelV2_4.load(
    model_path,
    OrderedSet(["a", "b", "c"]),
    GeoTFBackendFP32V2_4,
    {TF_BACKEND_LIB_ARG: "tflite"},
  )


def test_a_session_rejects_a_gpu_for_a_tflite_backend(tmp_path: Path) -> None:
  model = _model(tmp_path)

  with pytest.raises(ValueError, match=_not_available("GPU:1")):
    model.predict_session(device="GPU:1")


def test_predict_rejects_a_gpu_for_a_tflite_backend(tmp_path: Path) -> None:
  model = _model(tmp_path)

  with pytest.raises(ValueError, match=_not_available("GPU")):
    model.predict(20, 50, week=4, device="GPU")


def test_a_session_takes_the_cpu_for_a_tflite_backend(tmp_path: Path) -> None:
  session = _model(tmp_path).predict_session(device="CPU")

  assert isinstance(session, GeoPredictionSession)
