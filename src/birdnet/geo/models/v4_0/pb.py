from __future__ import annotations

from pathlib import Path

from ordered_set import OrderedSet

from birdnet.core.backends import (
  PBBackend,
  VersionedGeoBackendProtocol,
)
from birdnet.geo.models.v4_0.model import (
  _YEAR_ROUND_WEEK_INPUTS,
  GeoDownloaderBaseV4_0,
  GeoModelV4_0,
)
from birdnet.globals import (
  MODEL_PRECISION_FP32,
  MODEL_PRECISIONS,
)
from birdnet.utils.downloads import (
  download_zip_members,
  ensure_download,
  saved_model_is_current,
  write_source_marker,
)
from birdnet.utils.local_data import get_lang_dir, get_model_path, get_model_root_dir
from birdnet.utils.species_lists import read_official_labels

# The SavedModel lies at the root of the zip.
_PB_DL_URL = "https://github.com/birdnet-team/geomodel/releases/download/v4.0/BirdNET+_Geomodel_V4.0_Global_17K_FP32_TF.zip"
_PB_DL_SIZE = 35628452
_PB_DL_SHA256 = "e64d7018047025853a5bfd33f12c644d6e0025f9caca78123bb48b27afea3c44"


class GeoPBDownloaderV4_0(GeoDownloaderBaseV4_0):
  @classmethod
  def _get_lang_dir(cls) -> Path:
    return get_lang_dir("geo", "4.0", "pb")

  # Named after the zip's content, so an install of another version keeps its
  # own directory instead of replacing this one's with another release.
  @classmethod
  def _get_model_path(cls) -> Path:
    return get_model_path(
      "geo", "4.0", "pb", MODEL_PRECISION_FP32, content_tag=_PB_DL_SHA256[:12]
    )

  @classmethod
  def _lock_dir(cls) -> Path:
    return get_model_root_dir("geo", "4.0", "pb") / ".download.lock"

  @classmethod
  def _check_model_files_available(cls) -> bool:
    return saved_model_is_current(cls._get_model_path(), _PB_DL_URL)

  @classmethod
  def _check_geo_model_available(cls) -> bool:
    return cls._check_model_files_available() and cls._check_labels_available()

  @classmethod
  def _download_model(cls) -> None:
    model_dir = cls._get_model_path()
    download_zip_members(
      _PB_DL_URL,
      _PB_DL_SIZE,
      "geo model v4.0 (pb)",
      [(None, model_dir)],
      sha256=_PB_DL_SHA256,
    )
    write_source_marker(model_dir, _PB_DL_URL)

  @classmethod
  def get_model_path_and_labels(
    cls,
    lang: str,
  ) -> tuple[Path, OrderedSet[str]]:
    assert lang in cls.AVAILABLE_LANGUAGES

    cls.ensure_labels_available()

    ensure_download(
      cls._check_model_files_available,
      cls._download_model,
      cls._lock_dir(),
      "the geo model v4.0 (pb) download",
    )
    assert cls._check_geo_model_available()

    lang_file = cls.get_lang_file(lang)
    if not lang_file.is_file():
      raise ValueError(f"Language does not exist: {lang}")

    labels = read_official_labels(
      lang_file, GeoModelV4_0.get_n_classes(), "geo model v4.0"
    )
    return cls._get_model_path(), labels


class GeoPBBackendFP32V4_0(PBBackend, VersionedGeoBackendProtocol):
  @classmethod
  def input_key(cls) -> str:
    return "args_0"

  @classmethod
  def prediction_signature_name(cls) -> str:
    return "serving_default"

  @classmethod
  def prediction_key(cls) -> str:
    return "output_0"

  @classmethod
  def supports_encoding(cls) -> bool:
    return False

  @classmethod
  def encoding_signature_name(cls) -> str | None:
    return None

  @classmethod
  def encoding_key(cls) -> str | None:
    return None

  @classmethod
  def precision(cls) -> MODEL_PRECISIONS:
    return MODEL_PRECISION_FP32

  @classmethod
  def max_batch_size(cls) -> int | None:
    # The export asserts an input of shape (1, 3).
    return 1

  @classmethod
  def year_round_week_inputs(cls) -> tuple[float, ...]:
    return _YEAR_ROUND_WEEK_INPUTS
