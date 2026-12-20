from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import ClassVar, final

from ordered_set import OrderedSet

from birdnet.geo.models.base import GeoModelBase
from birdnet.globals import (
  GEO_MODEL_VERSION_V4_0,
  GEO_MODEL_VERSIONS,
  MODEL_BACKENDS,
  MODEL_LANGUAGE_EN_US,
  MODEL_PRECISIONS,
  MODEL_TYPE_GEO,
  MODEL_TYPES,
)
from birdnet.utils.downloads import ModelInfo, ensure_single_file_model
from birdnet.utils.label_manifest import LabelInput
from birdnet.utils.local_data import (
  get_birdnet_app_data_folder,
  get_lang_dir,
  get_model_path,
)
from birdnet.utils.species_lists import read_official_labels
from birdnet.utils.taxonomy_v4 import (
  ensure_taxonomy_v4_available,
  get_taxonomy_v4_input,
)
from birdnet.utils.v3_labels import V3LabelDownloaderBase

_LABELS_DL_URL = "https://github.com/birdnet-team/geomodel/releases/download/v4.0/BirdNET+_Geomodel_V4.0_Global_17K_Labels.txt"
_LABELS_DL_SIZE = 851671
_LABELS_DL_SHA256 = "d29ac5169565bc26c89ec406bc969937622f0e41500ef9a40b959a1ec5e83615"

# The geo model input is [latitude, longitude, week] (see GeoSessionBase._run).
_GEO_INPUT_FEATURES = 3
# The model has no input for the whole year: week 0 reads as week 48.
_YEAR_ROUND_WEEK_INPUTS = tuple(float(week) for week in range(1, 49))

_GENERATOR_NAME = "geo_v4_0"
# Bump whenever a change would produce different <lang>.txt bytes from the same
# inputs - the join or a column here, or the fallback or line format in
# birdnet/utils/v3_labels.py, which is shared with the 3.0 models. The
# golden-digest test fails when the bytes generated from its fixture move;
# nothing forces this bump when its digests are updated.
_GENERATION_VERSION = 1

_ID_COLUMN = "birdnet_id"

# The languages of the 3.0 models, by their column of the taxonomy, which has
# more: ar, et, he, hu, it and ko. The English column is never read: a class
# keeps the English name of the label file (see _index_taxonomy).
_LANGUAGE_TO_COLUMN: dict[str, str] = {
  "en_us": "common_name",
  "de": "common_name_de",
  "es": "common_name_es",
  "pl": "common_name_pl",
  "fr": "common_name_fr",
  "nl": "common_name_nl",
  "ru": "common_name_ru",
  "ja": "common_name_ja",
  "cs": "common_name_cs",
  "ca": "common_name_ca",
  "pt": "common_name_pt",
  "no": "common_name_no",
  "bg": "common_name_bg",
  "sv": "common_name_sv",
  "da": "common_name_da",
  "tr": "common_name_tr",
  "sk": "common_name_sk",
  "sr": "common_name_sr",
  "uk": "common_name_uk",
  "zh": "common_name_zh_CN",
  "fi": "common_name_fi",
  "es_es": "common_name_es_ES",
  "es_mx": "common_name_es_MX",
  "es_ec": "common_name_es_EC",
  "pt_pt": "common_name_pt_PT",
  "hr": "common_name_hr",
  "lt": "common_name_lt",
  "fa": "common_name_fa",
  "cy": "common_name_cy",
}

# A regional column is empty wherever only the base language names the species
# (14,596 of the 17,612 classes for pt_PT), so the base column is read there
# before the English name.
_FALLBACK_COLUMN: dict[str, str] = {
  "es_ec": "common_name_es",
  "es_es": "common_name_es",
  "es_mx": "common_name_es",
  "pt_pt": "common_name_pt",
  "zh": "common_name_zh",
}


def _translation_columns() -> set[str]:
  columns = {
    column
    for lang, column in _LANGUAGE_TO_COLUMN.items()
    if lang != MODEL_LANGUAGE_EN_US
  }
  return columns | set(_FALLBACK_COLUMN.values())


def _geo_v4_0_base_dir() -> Path:
  return get_birdnet_app_data_folder() / "geo-models" / "v4.0"


# Named after the content, so an install of another version cannot overwrite
# this release's copy with its own and leave both re-downloading forever.
def _labels_raw_path() -> Path:
  return _geo_v4_0_base_dir() / f"labels_raw-{_LABELS_DL_SHA256[:12]}.txt"


def _setup_lock_dir() -> Path:
  return get_birdnet_app_data_folder() / ".geo_model_v4_0_setup.lock"


class GeoDownloaderBaseV4_0(V3LabelDownloaderBase):
  AVAILABLE_LANGUAGES: OrderedSet[str] = OrderedSet(_LANGUAGE_TO_COLUMN.keys())
  _generator_name = _GENERATOR_NAME
  _generation_version = _GENERATION_VERSION

  @classmethod
  def _labels_input(cls) -> LabelInput:
    return LabelInput(
      path=_labels_raw_path(),
      url=_LABELS_DL_URL,
      size=_LABELS_DL_SIZE,
      sha256=_LABELS_DL_SHA256,
    )

  @classmethod
  def _taxonomy_input(cls) -> LabelInput:
    return get_taxonomy_v4_input()

  @classmethod
  def _ensure_taxonomy(cls) -> None:
    ensure_taxonomy_v4_available()

  @classmethod
  def _languages(cls) -> dict[str, str]:
    return _LANGUAGE_TO_COLUMN

  @classmethod
  def _fallback_columns(cls) -> dict[str, str]:
    return _FALLBACK_COLUMN

  @classmethod
  def _labels_lock_dir(cls) -> Path:
    return _setup_lock_dir()

  @classmethod
  def _legacy_labels_path(cls) -> Path | None:
    return None

  @classmethod
  def _display_name(cls) -> str:
    return "geo model v4.0"

  @classmethod
  def _parse_labels(cls, labels_raw: bytes) -> list[tuple[str, str, str]]:
    species_order: list[tuple[str, str, str]] = []
    # newline=None reads the lines as text mode would. str.splitlines() would
    # also break on U+2028 and friends, and change the species count with them.
    with io.StringIO(labels_raw.decode("utf-8"), newline=None) as f:
      for line in f:
        birdnet_id, sci_name, common_name = line.rstrip("\n").split("\t")
        species_order.append((birdnet_id, sci_name, common_name))
    return species_order

  @classmethod
  def _index_taxonomy(
    cls, taxonomy_raw: bytes, species: list[tuple[str, str, str]]
  ) -> dict[str, dict[str, str]]:
    # Only the translations are taken: the English name of a class stays the
    # label file's, also where a later taxonomy renames the species.
    columns = _translation_columns()
    wanted = {birdnet_id for birdnet_id, _, _ in species}
    taxonomy: dict[str, dict[str, str]] = {}
    with io.StringIO(taxonomy_raw.decode("utf-8"), newline="") as f:
      for row in csv.DictReader(f):
        birdnet_id = (row.get(_ID_COLUMN) or "").strip()
        if birdnet_id in wanted:
          taxonomy[birdnet_id] = {column: row.get(column) or "" for column in columns}
    return taxonomy


class _GeoSingleFileDownloaderV4_0(GeoDownloaderBaseV4_0):
  """Shared logic of the single-file geo V4.0 downloads (tf, onnx, pt).

  A subclass names its backend and its precision table; the paths, the
  availability check and the download follow from those two.
  """

  _backend: ClassVar[MODEL_BACKENDS]
  _models: ClassVar[dict[MODEL_PRECISIONS, ModelInfo]]

  @classmethod
  def _get_lang_dir(cls) -> Path:
    return get_lang_dir("geo", "4.0", cls._backend)

  @classmethod
  def _get_model_path(cls, precision: MODEL_PRECISIONS) -> Path:
    return get_model_path(
      "geo",
      "4.0",
      cls._backend,
      precision,
      content_tag=cls._models[precision].content_tag,
    )

  @classmethod
  def _check_geo_model_available(cls, precision: MODEL_PRECISIONS) -> bool:
    model_path = cls._get_model_path(precision)
    if not model_path.is_file():
      return False
    if model_path.stat().st_size != cls._models[precision].file_size:
      return False
    return cls._check_labels_available()

  @classmethod
  def _download_model(cls, precision: MODEL_PRECISIONS) -> None:
    ensure_single_file_model(
      cls._models[precision],
      cls._get_model_path(precision),
      legacy_path=None,
      description=f"Downloading geo model v4.0 ({cls._backend}, {precision})",
    )

  @classmethod
  def get_model_path_and_labels(
    cls, lang: str, precision: MODEL_PRECISIONS
  ) -> tuple[Path, OrderedSet[str]]:
    if precision not in cls._models:
      raise ValueError(
        f"Unsupported model precision for geo {cls._backend} model: {precision}. "
        f"Currently supported precisions are: {', '.join(cls._models)}."
      )
    assert lang in cls.AVAILABLE_LANGUAGES

    cls.ensure_labels_available()
    if not cls._check_geo_model_available(precision):
      cls._download_model(precision)
    assert cls._check_geo_model_available(precision)

    lang_file = cls.get_lang_file(lang)
    if not lang_file.is_file():
      raise ValueError(f"Language does not exist: {lang}")

    labels = read_official_labels(
      lang_file, GeoModelV4_0.get_n_classes(), "geo model v4.0"
    )
    return cls._get_model_path(precision), labels


class GeoModelV4_0(GeoModelBase):
  """The geo model 4.0, published as BirdNET+ Geomodel V4.0.

  It predicts how likely each of its 17,612 species is to be encountered at a
  location in a week of the year, or over the whole year: birds, mammals,
  amphibians, insects, reptiles and fish. Its scores follow how often a species is
  reported at a place, where those of the 3.0 model (:class:`birdnet.GeoModelV3_0`)
  are high wherever a species was ever recorded: a common species scores near 1 and
  a rare visitor near 0. Its authors recommend 0.1 as the threshold for a species
  list, a score that corresponds to a species reported on about 0.3 % of eBird
  checklists; ``min_confidence`` defaults to 0.03, as for the other geo models.

  The model has a class for 11,655 of the 11,709 species of the acoustic 3.0 model
  (:class:`birdnet.AcousticModelV3_0`), under the same label in every language, and
  none for that model's 16 sound classes. To restrict an acoustic analysis to the
  species of a place, pass its prediction to
  :meth:`birdnet.AcousticModelV3_0.species_list_for`. It also keeps a class trained
  on a species that this model divides into several, such as the Marsh Wren, where
  this model keeps only one that BirdNET 3.0 has no class for.

  Get an instance from :func:`birdnet.load`, for example
  ``birdnet.load("geo", "4.0", "onnx")``, with the ``tf``, ``pb``, ``pt`` or ``onnx``
  backend; a custom geo model trained for 4.0 loads into this class with
  :func:`birdnet.load_custom`. Predictions run in the calling process. For the whole
  year the model runs once for each of the 48 weeks, and ``year_round_aggregation``
  combines the 48 scores of each species.

  .. versionadded:: 1.7.0
  """

  @classmethod
  @final
  def get_version(cls) -> GEO_MODEL_VERSIONS:
    """Return ``"4.0"``, the version of the geo model 4.0.

    The results of the model record it as ``model_version``.
    """
    return GEO_MODEL_VERSION_V4_0

  @classmethod
  @final
  def get_model_type(cls) -> MODEL_TYPES:
    """Return the model type, ``"geo"``, as :func:`birdnet.load` takes it."""
    return MODEL_TYPE_GEO

  @classmethod
  @final
  def get_n_classes(cls) -> int:
    """Return the number of classes of the official 4.0 output, 17,612.

    All of them species: birds, mammals, amphibians, insects, reptiles and fish.
    """
    return 17_612
