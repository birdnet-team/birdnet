from pathlib import Path

import pytest

from birdnet.geo.models.v4_0.model import GeoModelV4_0
from birdnet.geo.models.v4_0.onnx import GeoOnnxDownloaderV4_0
from birdnet.geo.models.v4_0.pb import GeoPBDownloaderV4_0
from birdnet.geo.models.v4_0.pt import GeoPTDownloaderV4_0
from birdnet.geo.models.v4_0.tf import GeoTFDownloaderV4_0
from birdnet.model_loader import load_custom
from birdnet.utils.local_data import get_lang_dir
from birdnet_tests.helper import (
  ensure_litert_or_skip,
  ensure_onnxruntime_or_skip,
  ensure_torch_or_skip,
  ensure_v3_0_torch_backend_or_skip,
  validity_check_available,
)

# The official files stand in for a custom model: the validity check opens each
# one and compares its output count with the species list.


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_load_custom_geo_model_v4_0_tf(precision: str) -> None:
  model_path, _ = GeoTFDownloaderV4_0.get_model_path_and_labels("en_us", precision)  # type: ignore[arg-type]

  model = load_custom(
    "geo",
    "4.0",
    "tf",
    model_path,
    get_lang_dir("geo", "4.0", "tf") / "en_us.txt",
    precision=precision,  # type: ignore[call-overload]
    library="tflite",
    check_validity=validity_check_available(),
  )

  assert type(model) is GeoModelV4_0
  assert model.is_custom_model


@pytest.mark.litert
def test_load_custom_geo_model_v4_0_litert() -> None:
  ensure_litert_or_skip()
  model_path, _ = GeoTFDownloaderV4_0.get_model_path_and_labels("en_us", "fp32")

  model = load_custom(
    "geo",
    "4.0",
    "tf",
    model_path,
    get_lang_dir("geo", "4.0", "tf") / "en_us.txt",
    library="litert",
    check_validity=validity_check_available(),
  )

  assert type(model) is GeoModelV4_0


def test_load_custom_geo_model_v4_0_pb() -> None:
  model_path, _ = GeoPBDownloaderV4_0.get_model_path_and_labels("en_us")

  model = load_custom(
    "geo",
    "4.0",
    "pb",
    model_path,
    get_lang_dir("geo", "4.0", "pb") / "en_us.txt",
    precision="fp32",
    check_validity=validity_check_available(),
  )

  assert type(model) is GeoModelV4_0


@pytest.mark.no_tf
def test_load_custom_geo_model_v4_0_pt() -> None:
  ensure_torch_or_skip()
  ensure_v3_0_torch_backend_or_skip()
  model_path, _ = GeoPTDownloaderV4_0.get_model_path_and_labels("en_us", "fp32")

  model = load_custom(
    "geo",
    "4.0",
    "pt",
    model_path,
    get_lang_dir("geo", "4.0", "pt") / "en_us.txt",
    precision="fp32",
    check_validity=validity_check_available(),
  )

  assert type(model) is GeoModelV4_0


@pytest.mark.no_tf
@pytest.mark.parametrize("precision", ["fp32", "fp16", "int8"])
def test_load_custom_geo_model_v4_0_onnx(precision: str) -> None:
  ensure_onnxruntime_or_skip()
  model_path, _ = GeoOnnxDownloaderV4_0.get_model_path_and_labels("en_us", precision)  # type: ignore[arg-type]

  model = load_custom(
    "geo",
    "4.0",
    "onnx",
    model_path,
    get_lang_dir("geo", "4.0", "onnx") / "en_us.txt",
    precision=precision,  # type: ignore[call-overload]
    check_validity=validity_check_available(),
  )

  assert type(model) is GeoModelV4_0
  result = model.predict(50.83, 12.92, week=22, min_confidence=0.1)
  assert "Turdus merula_Common Blackbird" in result.to_set()


@pytest.mark.no_tf
def test_a_species_list_of_another_length_is_refused(tmp_path: Path) -> None:
  ensure_onnxruntime_or_skip()
  if not validity_check_available():
    pytest.skip("needs the model validity check")
  model_path, _ = GeoOnnxDownloaderV4_0.get_model_path_and_labels("en_us", "fp32")
  species = tmp_path / "species.txt"
  species.write_text("Turdus merula_Common Blackbird\n", encoding="utf-8")

  with pytest.raises(ValueError, match=r"has 17612 outputs, but species list"):
    load_custom("geo", "4.0", "onnx", model_path, species)
