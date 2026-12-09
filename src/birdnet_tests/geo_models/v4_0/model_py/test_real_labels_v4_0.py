"""The label files generated from the real label file and the real taxonomy."""

import pytest

from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxDownloaderV3_0
from birdnet.geo.models.v4_0.onnx import GeoOnnxDownloaderV4_0
from birdnet.globals import VALID_MODEL_LANGUAGES_V3_0

pytestmark = [pytest.mark.no_tf, pytest.mark.load_model]


def _labels(lang: str) -> list[str]:
  GeoOnnxDownloaderV4_0.ensure_labels_available()
  lang_file = GeoOnnxDownloaderV4_0.get_lang_file(lang)
  return lang_file.read_text(encoding="utf-8").split("\n")


def test_en_us_labels_are_the_names_of_the_label_file() -> None:
  labels = _labels("en_us")
  raw = GeoOnnxDownloaderV4_0._labels_input().path.read_text(encoding="utf-8")
  species = [line.split("\t") for line in raw.split("\n") if line]

  assert labels == [f"{sci_name}_{common_name}" for _, sci_name, common_name in species]
  assert len(set(labels)) == len(labels)


@pytest.mark.parametrize(
  ("lang", "label"),
  [
    ("de", "Turdus merula_Amsel"),
    ("fi", "Turdus merula_mustarastas"),
    # No name in the regional column: the base language's.
    ("pt_pt", "Abeillia abeillei_Beija-flor-de-garganta-esmeralda"),
    ("es_mx", "Amazona festiva_Loro de lomo rojo"),
    ("zh", "Allenia fusca_鳞胸嘲鸫"),
  ],
)
def test_a_language_serves_the_names_of_the_taxonomy(lang: str, label: str) -> None:
  labels = _labels(lang)

  assert label in labels
  # A column that went missing yields a complete file of English names.
  assert sum(a != b for a, b in zip(labels, _labels("en_us"), strict=True)) > 10_000


def test_the_acoustic_v3_0_species_are_found_by_their_en_us_label() -> None:
  """What `GeoModelV4_0` documents: the two models label a species alike."""
  AcousticOnnxDownloaderV3_0.ensure_labels_available()
  acoustic = (
    AcousticOnnxDownloaderV3_0.get_lang_file("en_us")
    .read_text(encoding="utf-8")
    .split("\n")
  )

  shared = set(acoustic) & set(_labels("en_us"))

  assert len(acoustic) == 11_725
  assert len(shared) == 11_655


@pytest.mark.parametrize("lang", sorted(VALID_MODEL_LANGUAGES_V3_0))
def test_a_shared_species_has_its_acoustic_v3_0_label_in_every_language(
  lang: str,
) -> None:
  """What the location filter guide relies on: one intersection of the two lists
  works in any language."""
  AcousticOnnxDownloaderV3_0.ensure_labels_available()
  acoustic_file = AcousticOnnxDownloaderV3_0.get_lang_file(lang)
  acoustic = {
    line.split("_", 1)[0]: line
    for line in acoustic_file.read_text(encoding="utf-8").split("\n")
  }
  geo = {line.split("_", 1)[0]: line for line in _labels(lang)}

  shared = acoustic.keys() & geo.keys()

  assert len(shared) == 11_655
  assert [name for name in shared if acoustic[name] != geo[name]] == []
