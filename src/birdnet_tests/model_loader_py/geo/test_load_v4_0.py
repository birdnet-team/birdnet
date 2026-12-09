import pytest

from birdnet.geo.models.v4_0.model import GeoModelV4_0
from birdnet.geo.models.v4_0.onnx import (
  GeoOnnxBackendFP16V4_0,
  GeoOnnxBackendFP32V4_0,
  GeoOnnxBackendInt8V4_0,
)
from birdnet.geo.models.v4_0.pb import GeoPBBackendFP32V4_0
from birdnet.geo.models.v4_0.pt import GeoPTBackendFP32V4_0
from birdnet.geo.models.v4_0.tf import GeoTFBackendFP16V4_0, GeoTFBackendFP32V4_0
from birdnet.model_loader import load
from birdnet_tests.helper import (
  ensure_litert_or_skip,
  ensure_onnxruntime_or_skip,
  ensure_torch_or_skip,
  ensure_v3_0_torch_backend_or_skip,
)

_N_CLASSES = 17_612


@pytest.mark.load_model
def test_v4_0_pb() -> None:
  model = load("geo", "4.0", "pb", precision="fp32")

  assert type(model) is GeoModelV4_0
  assert model.backend_type is GeoPBBackendFP32V4_0
  assert len(model.species_list) == _N_CLASSES


@pytest.mark.no_tf
@pytest.mark.load_model
def test_v4_0_pt() -> None:
  ensure_torch_or_skip()
  ensure_v3_0_torch_backend_or_skip()

  model = load("geo", "4.0", "pt", precision="fp32")

  assert type(model) is GeoModelV4_0
  assert model.backend_type is GeoPTBackendFP32V4_0
  assert len(model.species_list) == _N_CLASSES


@pytest.mark.no_tf
@pytest.mark.load_model
@pytest.mark.parametrize(
  ("precision", "backend_type"),
  [
    ("fp32", GeoOnnxBackendFP32V4_0),
    ("fp16", GeoOnnxBackendFP16V4_0),
    ("int8", GeoOnnxBackendInt8V4_0),
  ],
)
def test_v4_0_onnx(precision: str, backend_type: type) -> None:
  ensure_onnxruntime_or_skip()

  model = load("geo", "4.0", "onnx", precision=precision)  # type: ignore[call-overload]

  assert type(model) is GeoModelV4_0
  assert model.backend_type is backend_type
  assert len(model.species_list) == _N_CLASSES


_TF_BACKENDS = [("fp32", GeoTFBackendFP32V4_0), ("fp16", GeoTFBackendFP16V4_0)]


@pytest.mark.load_model
@pytest.mark.parametrize(("precision", "backend_type"), _TF_BACKENDS)
def test_v4_0_tf(precision: str, backend_type: type) -> None:
  model = load("geo", "4.0", "tf", precision=precision, library="tflite")  # type: ignore[call-overload]

  assert type(model) is GeoModelV4_0
  assert model.backend_type is backend_type
  assert model.backend_kwargs == {"inference_library": "tflite"}


@pytest.mark.load_model
@pytest.mark.litert
@pytest.mark.parametrize(("precision", "backend_type"), _TF_BACKENDS)
def test_v4_0_litert(precision: str, backend_type: type) -> None:
  ensure_litert_or_skip()

  model = load("geo", "4.0", "tf", precision=precision, library="litert")  # type: ignore[call-overload]

  assert type(model) is GeoModelV4_0
  assert model.backend_type is backend_type
  assert model.backend_kwargs == {"inference_library": "litert"}


@pytest.mark.no_tf
def test_the_default_is_fp32_with_english_labels() -> None:
  ensure_onnxruntime_or_skip()

  model = load("geo", "4.0", "onnx")

  assert model.backend_type is GeoOnnxBackendFP32V4_0
  assert "Turdus merula_Common Blackbird" in model.species_list


@pytest.mark.no_tf
def test_lang_selects_the_label_file() -> None:
  ensure_onnxruntime_or_skip()

  model = load("geo", "4.0", "onnx", lang="de")

  assert len(model.species_list) == _N_CLASSES
  assert "Turdus merula_Amsel" in model.species_list
