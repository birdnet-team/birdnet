"""The split species table against the label files of the two models."""

from __future__ import annotations

import pytest

from birdnet.acoustic.models.v3_0 import model as acoustic_v3_0
from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxDownloaderV3_0
from birdnet.acoustic.models.v3_0.splits import (
  CHECKED_ACOUSTIC_LABELS,
  CHECKED_GEO_LABELS,
  SPLIT_FROM,
)
from birdnet.geo.models.v4_0 import model as geo_v4_0
from birdnet.geo.models.v4_0.onnx import GeoOnnxDownloaderV4_0

pytestmark = pytest.mark.no_tf


def test_the_table_was_checked_against_the_pinned_labels() -> None:
  # New labels can split, rename or drop species: check every pair of SPLIT_FROM
  # against them, look for new splits, then record their SHA-256 in splits.py.
  assert CHECKED_ACOUSTIC_LABELS == acoustic_v3_0._LABELS_DL_SHA256
  assert CHECKED_GEO_LABELS == geo_v4_0._LABELS_DL_SHA256


def _scientific_names(lang_file_lines: list[str]) -> set[str]:
  return {line.split("_", 1)[0] for line in lang_file_lines}


@pytest.mark.load_model
def test_each_pair_is_a_geo_species_without_a_class_and_a_class_of_the_model() -> None:
  AcousticOnnxDownloaderV3_0.ensure_labels_available()
  GeoOnnxDownloaderV4_0.ensure_labels_available()
  acoustic = _scientific_names(
    AcousticOnnxDownloaderV3_0.get_lang_file("en_us")
    .read_text(encoding="utf-8")
    .split("\n")
  )
  geo = _scientific_names(
    GeoOnnxDownloaderV4_0.get_lang_file("en_us").read_text(encoding="utf-8").split("\n")
  )

  assert sorted(SPLIT_FROM.keys() - geo) == []
  assert sorted(SPLIT_FROM.keys() & acoustic) == []
  assert sorted(set(SPLIT_FROM.values()) - acoustic) == []
  assert sorted(set(SPLIT_FROM.values()) - geo) == []
