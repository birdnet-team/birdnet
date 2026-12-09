"""Language-file generation for the geo v4.0 downloader.

``GeoDownloaderBaseV4_0`` joins the label file (BirdNET id, scientific name,
English name) to the taxonomy CSV on the BirdNET id and writes one species-name
file per language. Pure file logic, exercised with fixtures instead of downloads.
"""

from pathlib import Path

import pytest

import birdnet.geo.models.v4_0.model as geo_model
from birdnet.geo.models.v4_0.model import GeoDownloaderBaseV4_0
from birdnet.globals import ENV_VAR_APP_DATA, VALID_MODEL_LANGUAGES_V3_0
from birdnet.utils import downloads
from birdnet.utils.label_manifest import LabelInput, sha256_bytes
from birdnet_tests.helper import move_mtime_forward

pytestmark = pytest.mark.no_tf

RAW_LABELS = (
  "BN00001\tScivia one\tRobin\n"
  "BN00002\tScivia two\tSparrow\n"
  "BN00009\tScivia nine\tEagle\n"
)

# BN00001 has a name in every column used here but es_MX; BN00002 has names in
# the base languages only and none in German; BN00009 is absent. The English
# column differs from the label file on purpose.
TAXONOMY_CSV = (
  "birdnet_id,scientific_name,common_name,common_name_de,common_name_es,"
  "common_name_es_MX,common_name_pt,common_name_pt_PT,common_name_zh,"
  "common_name_zh_CN\n"
  "BN00001,Scivia one,Robin Renamed,Rotkehlchen,Petirrojo,,Pisco,"
  "Pisco-de-peito-ruivo,知更鳥,知更鸟\n"
  "BN00002,Scivia two,Sparrow Renamed,,Gorrión,,Pardal,,麻雀,\n"
)


@pytest.fixture
def taxonomy_file(tmp_path: Path) -> Path:
  path = tmp_path / "taxonomy.csv"
  path.write_bytes(TAXONOMY_CSV.encode("utf-8"))
  return path


@pytest.fixture
def downloader(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taxonomy_file: Path
) -> type[GeoDownloaderBaseV4_0]:
  raw_labels = RAW_LABELS.encode("utf-8")
  lang_dir = tmp_path / "labels"

  monkeypatch.setenv(ENV_VAR_APP_DATA, str(tmp_path))
  monkeypatch.setattr(geo_model, "_LABELS_DL_SIZE", len(raw_labels))
  monkeypatch.setattr(geo_model, "_LABELS_DL_SHA256", sha256_bytes(raw_labels))
  # Named after the digest pinned above, so it can only be placed now.
  raw_path = geo_model._labels_raw_path()
  raw_path.parent.mkdir(parents=True)
  raw_path.write_bytes(raw_labels)
  # The taxonomy is written by this fixture; nothing may reach for the network.
  monkeypatch.setattr(geo_model, "ensure_taxonomy_v4_available", lambda: taxonomy_file)
  # The digest is pinned once, the way the real constant is: verification then
  # compares it against whatever is on that path now.
  taxonomy_input = LabelInput(
    path=taxonomy_file,
    url="https://example.test/taxonomy.zip",
    size=taxonomy_file.stat().st_size,
    sha256=sha256_bytes(taxonomy_file.read_bytes()),
  )
  monkeypatch.setattr(geo_model, "get_taxonomy_v4_input", lambda: taxonomy_input)

  class _Downloader(GeoDownloaderBaseV4_0):
    @classmethod
    def _get_lang_dir(cls) -> Path:
      return lang_dir

  return _Downloader


def _read_lines(path: Path) -> list[str]:
  return path.read_text(encoding="utf-8").split("\n")


def test_a_language_takes_its_names_from_the_taxonomy(
  downloader: type[GeoDownloaderBaseV4_0],
) -> None:
  downloader._generate_lang_files()

  assert _read_lines(downloader.get_lang_file("de")) == [
    "Scivia one_Rotkehlchen",
    "Scivia two_Sparrow",  # blank cell: the English name of the label file
    "Scivia nine_Eagle",  # absent from the taxonomy: the same
  ]


def test_en_us_keeps_the_names_of_the_label_file(
  downloader: type[GeoDownloaderBaseV4_0],
) -> None:
  """The taxonomy may rename a species after the model's release; the model's
  English labels are the ones the acoustic 3.0 model shares."""
  downloader._generate_lang_files()

  assert _read_lines(downloader.get_lang_file("en_us")) == [
    "Scivia one_Robin",
    "Scivia two_Sparrow",
    "Scivia nine_Eagle",
  ]


@pytest.mark.parametrize(
  ("lang", "expected"),
  [
    # Own column, then the base language, then English.
    (
      "pt_pt",
      ["Scivia one_Pisco-de-peito-ruivo", "Scivia two_Pardal", "Scivia nine_Eagle"],
    ),
    ("es_mx", ["Scivia one_Petirrojo", "Scivia two_Gorrión", "Scivia nine_Eagle"]),
    # The zh_CN column, then the zh one.
    ("zh", ["Scivia one_知更鸟", "Scivia two_麻雀", "Scivia nine_Eagle"]),
    # A base language has no column to fall back to but English.
    ("pt", ["Scivia one_Pisco", "Scivia two_Pardal", "Scivia nine_Eagle"]),
  ],
)
def test_a_regional_language_falls_back_to_its_base_language(
  downloader: type[GeoDownloaderBaseV4_0], lang: str, expected: list[str]
) -> None:
  downloader._generate_lang_files()

  assert _read_lines(downloader.get_lang_file(lang)) == expected


def test_the_join_is_on_the_birdnet_id(
  downloader: type[GeoDownloaderBaseV4_0], taxonomy_file: Path
) -> None:
  taxonomy_file.write_text(
    "birdnet_id,scientific_name,common_name,common_name_de\n"
    "BN00001,Scivia renamed,Robin,Rotkehlchen\n"  # the id, under a later name
    "BN00077,Scivia two,Sparrow,Spatz\n",  # the name, under another id
    encoding="utf-8",
  )

  downloader._generate_lang_files()

  assert _read_lines(downloader.get_lang_file("de")) == [
    "Scivia one_Rotkehlchen",
    "Scivia two_Sparrow",
    "Scivia nine_Eagle",
  ]


def test_a_line_separator_inside_a_name_does_not_split_a_class() -> None:
  labels = "BN00001\tScivia one\tRob in\nBN00002\tScivia two\tSparrow\n"

  assert GeoDownloaderBaseV4_0._parse_labels(labels.encode("utf-8")) == [
    ("BN00001", "Scivia one", "Rob in"),
    ("BN00002", "Scivia two", "Sparrow"),
  ]


def test_available_languages_match_the_public_language_list() -> None:
  # The two are edited by hand in different files; a divergence would otherwise
  # only surface as a bare AssertionError inside the downloaders.
  assert set(GeoDownloaderBaseV4_0.AVAILABLE_LANGUAGES) == set(
    VALID_MODEL_LANGUAGES_V3_0
  )


def test_every_fallback_belongs_to_a_language() -> None:
  assert set(geo_model._FALLBACK_COLUMN) <= set(geo_model._LANGUAGE_TO_COLUMN)


def test_each_language_reads_the_column_named_after_it() -> None:
  """A language mapped to another existing column, such as es_es to the es_MX one,
  still yields a complete file, of another region's names."""
  for lang, column in geo_model._LANGUAGE_TO_COLUMN.items():
    base, _, region = lang.partition("_")
    if lang == "en_us":
      expected = "common_name"
    elif lang == "zh":
      expected = "common_name_zh_CN"
    else:
      expected = f"common_name_{base}" + (f"_{region.upper()}" if region else "")
    assert column == expected, lang


def test_each_fallback_is_the_base_language() -> None:
  for lang, column in geo_model._FALLBACK_COLUMN.items():
    assert column == f"common_name_{lang.partition('_')[0]}", lang


def test_generate_lang_files_writes_all_languages(
  downloader: type[GeoDownloaderBaseV4_0],
) -> None:
  downloader._generate_lang_files()

  for lang in downloader.AVAILABLE_LANGUAGES:
    lang_file = downloader.get_lang_file(lang)
    assert lang_file.is_file(), lang
    assert len(_read_lines(lang_file)) == 3


def test_check_labels_available_true_when_consistent(
  downloader: type[GeoDownloaderBaseV4_0],
) -> None:
  assert not downloader._check_labels_available()  # nothing generated yet

  downloader._generate_lang_files()

  assert downloader._check_labels_available()


def test_a_swapped_taxonomy_is_detected_and_repaired(
  downloader: type[GeoDownloaderBaseV4_0],
  monkeypatch: pytest.MonkeyPatch,
  taxonomy_file: Path,
) -> None:
  """Left in place, the wrong file would be regenerated from on every load."""
  downloader._generate_lang_files()
  good = taxonomy_file.read_bytes()
  size_before = taxonomy_file.stat().st_size
  taxonomy_file.write_bytes(good.replace(b"Rotkehlchen", b"Rotkehlchan"))
  move_mtime_forward(taxonomy_file)
  assert taxonomy_file.stat().st_size == size_before, "the swap must keep the size"
  assert not downloader._check_labels_available()

  restored: list[str] = []

  def _restore_taxonomy() -> Path:
    restored.append("called")
    taxonomy_file.write_bytes(good)
    return taxonomy_file

  monkeypatch.setattr(geo_model, "ensure_taxonomy_v4_available", _restore_taxonomy)

  downloader.ensure_labels_available()

  assert restored, "the mismatching input must be fetched again, not reused"
  assert downloader._check_labels_available(), "the cache must end up current"
  assert _read_lines(downloader.get_lang_file("de"))[0] == "Scivia one_Rotkehlchen"


def test_check_labels_available_false_when_raw_labels_missing(
  downloader: type[GeoDownloaderBaseV4_0],
) -> None:
  downloader._generate_lang_files()
  geo_model._labels_raw_path().unlink()

  assert not downloader._check_labels_available()


def test_ensure_labels_available_downloads_and_generates_when_missing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  # Not created: a first run has to make every directory it writes to.
  app_data = tmp_path / "app-data"
  taxonomy_path = tmp_path / "taxonomy.csv"
  lang_dir = app_data / "labels"
  raw_labels = RAW_LABELS.encode("utf-8")
  taxonomy = TAXONOMY_CSV.encode("utf-8")
  download_calls: list[tuple[str, Path]] = []

  monkeypatch.setenv(ENV_VAR_APP_DATA, str(app_data))
  monkeypatch.setattr(geo_model, "_LABELS_DL_SIZE", len(raw_labels))
  monkeypatch.setattr(geo_model, "_LABELS_DL_SHA256", sha256_bytes(raw_labels))
  monkeypatch.setattr(
    geo_model,
    "get_taxonomy_v4_input",
    lambda: LabelInput(
      path=taxonomy_path,
      url="https://example.test/taxonomy.zip",
      size=len(taxonomy),
      sha256=sha256_bytes(taxonomy),
    ),
  )

  def fake_download(url: str, file_path: Path, **kwargs: object) -> int:
    download_calls.append((url, file_path))
    file_path.write_bytes(raw_labels)
    return len(raw_labels)

  def fake_ensure_taxonomy() -> Path:
    assert (geo_model._setup_lock_dir() / "owner").is_file()
    taxonomy_path.write_bytes(taxonomy)
    return taxonomy_path

  monkeypatch.setattr(downloads, "download_file_tqdm", fake_download)
  monkeypatch.setattr(geo_model, "ensure_taxonomy_v4_available", fake_ensure_taxonomy)

  class _Downloader(GeoDownloaderBaseV4_0):
    @classmethod
    def _get_lang_dir(cls) -> Path:
      return lang_dir

  assert not app_data.exists()

  _Downloader.ensure_labels_available()

  # Spelled out rather than derived, so the layout cannot agree with itself.
  raw_path = (
    app_data.resolve()
    / "geo-models"
    / "v4.0"
    / f"labels_raw-{sha256_bytes(raw_labels)[:12]}.txt"
  )
  assert len(download_calls) == 1
  url, scratch = download_calls[0]
  assert url == (
    "https://github.com/birdnet-team/geomodel/releases/download/v4.0/"
    "BirdNET+_Geomodel_V4.0_Global_17K_Labels.txt"
  )
  # Into a scratch file beside the target, renamed onto it once verified.
  assert scratch.parent == raw_path.parent
  assert scratch.name.startswith(raw_path.name)
  assert scratch.name.endswith(".unverified")
  assert raw_path.read_bytes() == raw_labels
  assert _Downloader._check_labels_available()
  assert not geo_model._setup_lock_dir().exists()
