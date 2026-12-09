import csv
from pathlib import Path

import pytest

import birdnet.geo.models.v4_0.model as geo_model
import birdnet.utils.taxonomy_v4 as taxonomy_v4
from birdnet.geo.models.v4_0.onnx import GeoOnnxDownloaderV4_0
from birdnet.globals import ENV_VAR_APP_DATA
from birdnet.utils import downloads
from birdnet.utils.label_manifest import sha256_bytes
from birdnet_tests.helper import zip_bytes

pytestmark = pytest.mark.no_tf

_CSV_NAME = "BirdNET+_Taxonomy_v0.6-Dec2026.csv"
_ZIP_URL = "https://github.com/birdnet-team/birdnet-taxonomy/releases/download/v0.6-Dec2026/BirdNET+_Taxonomy_v0.6-Dec2026.zip"


def _pin(monkeypatch: pytest.MonkeyPatch, content: bytes) -> None:
  monkeypatch.setattr(taxonomy_v4, "_TAXONOMY_V4_CSV_SIZE", len(content))
  monkeypatch.setattr(taxonomy_v4, "_TAXONOMY_V4_CSV_SHA256", sha256_bytes(content))


def _serve(
  monkeypatch: pytest.MonkeyPatch, members: dict[str, bytes]
) -> list[tuple[str, str | None]]:
  calls: list[tuple[str, str | None]] = []

  def fake_download(
    url: str,
    file_path: Path,
    *,
    download_size: int | None = None,
    description: str | None = None,
  ) -> int:
    calls.append((url, description))
    file_path.write_bytes(zip_bytes(members))
    return file_path.stat().st_size

  monkeypatch.setattr(downloads, "download_file_tqdm", fake_download)
  return calls


def test_taxonomy_v4_available_checks_the_content(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv(ENV_VAR_APP_DATA, str(tmp_path))
  _pin(monkeypatch, b"abc")
  taxonomy_path = taxonomy_v4._taxonomy_v4_path()
  taxonomy_path.parent.mkdir(parents=True)

  assert not taxonomy_v4.taxonomy_v4_available()

  taxonomy_path.write_bytes(b"ab")
  assert not taxonomy_v4.taxonomy_v4_available()

  # Right length, another release's bytes.
  taxonomy_path.write_bytes(b"abd")
  assert not taxonomy_v4.taxonomy_v4_available()

  taxonomy_path.write_bytes(b"abc")
  assert taxonomy_v4.taxonomy_v4_available()


def test_ensure_taxonomy_v4_available_takes_the_csv_out_of_the_zip(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  # Not created: a first run has to make every directory it writes to.
  app_data = tmp_path / "app-data"
  monkeypatch.setenv(ENV_VAR_APP_DATA, str(app_data))
  _pin(monkeypatch, b"data")
  calls = _serve(monkeypatch, {"taxonomy.json": b"{}", _CSV_NAME: b"data"})
  assert not app_data.exists()

  result = taxonomy_v4.ensure_taxonomy_v4_available()

  # Spelled out rather than derived, so the layout cannot agree with itself.
  taxonomy_dir = app_data.resolve() / "taxonomy-v4" / sha256_bytes(b"data")[:12]
  assert result == taxonomy_dir / _CSV_NAME
  assert result.read_bytes() == b"data"
  # Neither the zip nor its other members are kept.
  assert list(taxonomy_dir.iterdir()) == [result]
  assert calls == [(_ZIP_URL, "Downloading v4.0 taxonomy")]
  assert not taxonomy_v4._taxonomy_v4_lock_dir().exists()
  assert taxonomy_v4.taxonomy_v4_available()


def test_a_zip_with_another_csv_raises_and_caches_nothing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv(ENV_VAR_APP_DATA, str(tmp_path))
  _pin(monkeypatch, b"data")
  _serve(monkeypatch, {_CSV_NAME: b"date"})

  with pytest.raises(RuntimeError, match="does not match its expected checksum"):
    taxonomy_v4.ensure_taxonomy_v4_available()

  assert not taxonomy_v4._taxonomy_v4_path().exists()
  assert not taxonomy_v4.taxonomy_v4_available()
  assert not taxonomy_v4._taxonomy_v4_lock_dir().exists()


def _real_taxonomy_rows() -> tuple[set[str], dict[str, dict[str, str]]]:
  """The pinned taxonomy from the shared cache: its columns and its rows by id."""
  taxonomy_path = taxonomy_v4.ensure_taxonomy_v4_available()
  with open(taxonomy_path, encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    rows = {row["birdnet_id"]: row for row in reader}
    assert reader.fieldnames is not None
    return set(reader.fieldnames), rows


@pytest.mark.load_model
def test_every_mapped_and_fallback_column_exists_in_the_taxonomy() -> None:
  """A language mapped to a column the taxonomy does not have fails silently:
  `_generate_lang_files` falls back to the English name per species, so such a
  language yields a complete, plausible file of entirely English names."""
  columns, _ = _real_taxonomy_rows()

  assert geo_model._ID_COLUMN in columns
  assert set(geo_model._LANGUAGE_TO_COLUMN.values()) <= columns
  assert set(geo_model._FALLBACK_COLUMN.values()) <= columns


@pytest.mark.load_model
def test_every_class_id_names_the_same_species_in_the_taxonomy() -> None:
  """The join is on the BirdNET id alone, so an id that moved to another species
  between the model's release and the taxonomy's would hand a class the names of
  that other species."""
  _, rows = _real_taxonomy_rows()
  # Any backend's label setup fetches the label file the model's classes are in.
  GeoOnnxDownloaderV4_0.ensure_labels_available()
  labels_path = GeoOnnxDownloaderV4_0._labels_input().path
  species = GeoOnnxDownloaderV4_0._parse_labels(labels_path.read_bytes())

  assert len(species) == geo_model.GeoModelV4_0.get_n_classes()
  mismatches = [
    (birdnet_id, sci_name, rows.get(birdnet_id, {}).get("scientific_name"))
    for birdnet_id, sci_name, _ in species
    if rows.get(birdnet_id, {}).get("scientific_name") != sci_name
  ]
  assert mismatches == []
