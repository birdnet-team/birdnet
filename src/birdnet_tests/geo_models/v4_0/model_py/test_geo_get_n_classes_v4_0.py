"""The pinned class count must follow the label list a model release ships."""

import pytest

from birdnet.geo.models.v4_0.model import GeoModelV4_0
from birdnet.geo.models.v4_0.onnx import GeoOnnxDownloaderV4_0

pytestmark = [pytest.mark.no_tf, pytest.mark.load_model]


def test_n_classes_equals_the_official_english_label_count() -> None:
  GeoOnnxDownloaderV4_0.ensure_labels_available()
  lang_file = GeoOnnxDownloaderV4_0.get_lang_file("en_us")
  labels = lang_file.read_text(encoding="utf-8").strip().splitlines()

  assert len(labels) == GeoModelV4_0.get_n_classes()
