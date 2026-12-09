"""Validation error paths of ``load`` / ``load_custom`` for geo models.

These exercise the argument validation that happens *before* any model is
downloaded or loaded, so they run without the ``load_model`` marker.
"""

from pathlib import Path

import pytest

from birdnet.globals import VALID_MODEL_LANGUAGES_V3_0
from birdnet.model_loader import load, load_custom


def _species_file(tmp_path: Path) -> Path:
  species = tmp_path / "species.txt"
  species.write_text("a\n", encoding="utf-8")
  return species


# ----------------------------- load() version / precision guards -----------------


def test_unknown_geo_version_raises_error() -> None:
  with pytest.raises(ValueError, match=r"Unsupported model version: 9\.9\."):
    load("geo", "9.9", "tf")  # type: ignore[arg-type]


def test_v2_4_tf_non_fp32_precision_raises_error() -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo model: fp16\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load("geo", "2.4", "tf", precision="fp16")


def test_v2_4_pb_non_fp32_precision_raises_error() -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo model: fp16\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load("geo", "2.4", "pb", precision="fp16")


def test_v3_0_pb_non_fp32_precision_raises_error() -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo model: fp16\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load("geo", "3.0", "pb", precision="fp16")


@pytest.mark.no_tf
def test_v3_0_onnx_int8_precision_raises_error() -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo onnx model: int8\. "
    r"Currently supported precisions are: fp32, fp16\.$",
  ):
    load("geo", "3.0", "onnx", precision="int8")


def test_v4_0_tf_int8_precision_raises_error() -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo tf model: int8\. "
    r"Currently supported precisions are: fp32, fp16\.$",
  ):
    load("geo", "4.0", "tf", precision="int8")  # type: ignore[call-overload]


def test_v4_0_pb_non_fp32_precision_raises_error() -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo model: fp16\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load("geo", "4.0", "pb", precision="fp16")  # type: ignore[call-overload]


@pytest.mark.no_tf
def test_v4_0_pt_non_fp32_precision_raises_error() -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo pt model: int8\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load("geo", "4.0", "pt", precision="int8")  # type: ignore[call-overload]


@pytest.mark.no_tf
def test_v4_0_onnx_unknown_precision_raises_error() -> None:
  with pytest.raises(ValueError, match=r"fp8"):
    load("geo", "4.0", "onnx", precision="fp8")  # type: ignore[call-overload]


# ----------------------------- load() languages ----------------------------------


@pytest.mark.no_tf
@pytest.mark.parametrize("lang", ["et", "en_uk", "EN_US", None])
def test_v4_0_takes_the_languages_of_the_3_0_models(lang: object) -> None:
  # `et` is in the taxonomy and `en_uk` a 2.4 language; neither is offered.
  with pytest.raises(ValueError) as raised:
    load("geo", "4.0", "onnx", lang=lang)  # type: ignore[call-overload]

  assert str(raised.value) == (
    f"Language '{lang}' is not supported by model v4.0. Available languages are: "
    f"{', '.join(sorted(VALID_MODEL_LANGUAGES_V3_0))}."
  )


# ----------------------------- load() unsupported backend ------------------------


@pytest.mark.no_tf
def test_v2_4_pt_backend_unsupported_raises_error() -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported backend 'pt' for geo model v2\.4\. "
    r"Supported backends are: tf, pb\.$",
  ):
    load("geo", "2.4", "pt")


@pytest.mark.no_tf
def test_v2_4_onnx_backend_unsupported_raises_error() -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported backend 'onnx' for geo model v2\.4\. "
    r"Supported backends are: tf, pb\.$",
  ):
    load("geo", "2.4", "onnx")


@pytest.mark.no_tf
def test_v3_0_pt_non_fp32_precision_raises_error() -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo pt model: fp16\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load("geo", "3.0", "pt", precision="fp16")


# ----------------------------- load_custom() precision guards --------------------


def test_custom_v2_4_tf_non_fp32_precision_raises_error(tmp_path: Path) -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo model: fp16\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load_custom("geo", "2.4", "tf", tmp_path, _species_file(tmp_path), precision="fp16")


def test_custom_v2_4_pb_non_fp32_precision_raises_error(tmp_path: Path) -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo model: fp16\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load_custom("geo", "2.4", "pb", tmp_path, _species_file(tmp_path), precision="fp16")


def test_custom_v3_0_pb_non_fp32_precision_raises_error(tmp_path: Path) -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo model: fp16\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load_custom("geo", "3.0", "pb", tmp_path, _species_file(tmp_path), precision="fp16")


@pytest.mark.no_tf
def test_custom_v3_0_onnx_int8_precision_raises_error(tmp_path: Path) -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo onnx model: int8\. "
    r"Currently supported precisions are: fp32, fp16\.$",
  ):
    load_custom(
      "geo", "3.0", "onnx", tmp_path, _species_file(tmp_path), precision="int8"
    )


def test_custom_v4_0_tf_int8_precision_raises_error(tmp_path: Path) -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo tf model: int8\. "
    r"Currently supported precisions are: fp32, fp16\.$",
  ):
    load_custom(
      "geo",
      "4.0",
      "tf",
      tmp_path,
      _species_file(tmp_path),
      precision="int8",  # type: ignore[call-overload]
    )


def test_custom_v4_0_pb_non_fp32_precision_raises_error(tmp_path: Path) -> None:
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo model: fp16\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load_custom(
      "geo",
      "4.0",
      "pb",
      tmp_path,
      _species_file(tmp_path),
      precision="fp16",  # type: ignore[call-overload]
    )


# ----------------------------- load_custom() unsupported backend -----------------


@pytest.mark.no_tf
def test_custom_v2_4_pt_backend_unsupported_raises_error(tmp_path: Path) -> None:
  model = tmp_path / "m.pt"
  model.write_bytes(b"x")
  with pytest.raises(
    ValueError,
    match=r"Unsupported backend 'pt' for geo model v2\.4\. "
    r"Supported backends are: tf, pb\.$",
  ):
    load_custom("geo", "2.4", "pt", model, _species_file(tmp_path))


@pytest.mark.no_tf
def test_custom_v3_0_pt_non_fp32_precision_raises_error(tmp_path: Path) -> None:
  model = tmp_path / "m.pt"
  model.write_bytes(b"x")
  with pytest.raises(
    ValueError,
    match=r"Unsupported model precision for geo pt model: fp16\. "
    r"Currently supported precision is: fp32\.$",
  ):
    load_custom("geo", "3.0", "pt", model, _species_file(tmp_path), precision="fp16")
