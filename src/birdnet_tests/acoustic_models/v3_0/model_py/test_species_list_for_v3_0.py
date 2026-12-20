"""AcousticModelV3_0.species_list_for turns a geo 4.0 prediction into its own labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ordered_set import OrderedSet

from birdnet.acoustic.models.v3_0.model import AcousticModelV3_0
from birdnet.geo.inference.prediction_result import GeoPredictionResult
from birdnet.model_loader import load
from birdnet_tests.fake_acoustic_backend import FakeAcousticBackendV3_0
from birdnet_tests.helper import ensure_onnxruntime_or_skip

pytestmark = pytest.mark.no_tf

_MARSH_WREN = "Cistothorus palustris_Eastern Marsh Wren"
_WESTERN_MARSH_WREN = "Cistothorus paludicola_Western Marsh Wren"
_BLACKBIRD = "Turdus merula_Eurasian Blackbird"


def _model(*labels: str) -> AcousticModelV3_0:
  return AcousticModelV3_0.load(
    Path("/dummy/model.onnx"), OrderedSet(labels), FakeAcousticBackendV3_0, {}
  )


def _prediction(
  kept: list[str], masked: tuple[str, ...] = (), version: str = "4.0"
) -> GeoPredictionResult:
  labels = [*kept, *masked]
  return GeoPredictionResult(
    model_path=Path("/dummy/geo.onnx"),
    model_version=version,
    model_precision="fp32",
    latitude=39.0,
    longitude=-113.0,
    week=16,
    species_masked=np.array([label in masked for label in labels], dtype=bool),
    species_ids=np.arange(len(labels), dtype=np.uint16),
    species_probs=np.full(len(labels), 0.5, dtype=np.float32),
    species_list=OrderedSet(labels),
  )


def test_a_split_off_species_keeps_the_class_trained_on_it() -> None:
  model = _model(_MARSH_WREN, _BLACKBIRD, "Engine_Engine")

  assert model.species_list_for(_prediction([_WESTERN_MARSH_WREN])) == {_MARSH_WREN}


def test_a_class_of_its_own_is_kept_in_place_of_the_class_split_from() -> None:
  model = _model(_MARSH_WREN, _WESTERN_MARSH_WREN)

  assert model.species_list_for(_prediction([_WESTERN_MARSH_WREN])) == {
    _WESTERN_MARSH_WREN
  }


def test_species_are_matched_by_scientific_name_across_languages() -> None:
  model = _model(_BLACKBIRD, _MARSH_WREN)
  prediction = _prediction(
    ["Turdus merula_Amsel", "Cistothorus paludicola_Prärie-Sumpfzaunkönig"]
  )

  assert model.species_list_for(prediction) == {_BLACKBIRD, _MARSH_WREN}


def test_masked_and_unknown_species_are_left_out() -> None:
  model = _model(_MARSH_WREN, _BLACKBIRD)
  prediction = _prediction(
    ["Homo sapiens_Human"], masked=(_BLACKBIRD, _WESTERN_MARSH_WREN)
  )

  assert model.species_list_for(prediction) == set()


def test_every_label_of_a_species_is_kept() -> None:
  model = _model("Turdus merula_song", "Turdus merula_call", _MARSH_WREN)

  assert model.species_list_for(_prediction([_BLACKBIRD])) == {
    "Turdus merula_song",
    "Turdus merula_call",
  }


def test_a_prediction_of_another_geo_model_is_refused() -> None:
  with pytest.raises(ValueError, match="geo 4.0 model, not of the geo 3.0 model"):
    _model(_MARSH_WREN).species_list_for(_prediction([_MARSH_WREN], version="3.0"))


def test_a_set_of_labels_is_refused() -> None:
  with pytest.raises(TypeError, match="not set"):
    _model(_MARSH_WREN).species_list_for({_MARSH_WREN})


@pytest.mark.load_model
@pytest.mark.parametrize(
  ("latitude", "longitude", "week", "split_off", "trained_on"),
  [
    (39.0, -113.0, 16, "Cistothorus paludicola", "Cistothorus palustris"),
    (47.0, -100.0, 20, "Tringa inornata", "Tringa semipalmata"),
  ],
)
def test_the_real_models_keep_the_class_where_only_a_split_off_species_is_expected(
  latitude: float, longitude: float, week: int, split_off: str, trained_on: str
) -> None:
  ensure_onnxruntime_or_skip()
  geo = load("geo", "4.0", "onnx")
  acoustic = load("acoustic", "3.0", "onnx", lang="de")
  prediction = geo.predict(latitude, longitude, week=week, min_confidence=0.1)
  expected = {label.split("_", 1)[0] for label in prediction.to_set()}
  german = next(x for x in acoustic.species_list if x.split("_", 1)[0] == trained_on)

  assert split_off in expected
  assert trained_on not in expected
  assert german in acoustic.species_list_for(prediction)
