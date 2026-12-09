"""A cold cache: one verified download, the model in place, the marker written."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import birdnet.geo.models.v4_0.pb as geo_pb
from birdnet.geo.models.v4_0.model import GeoModelV4_0
from birdnet.geo.models.v4_0.pb import _PB_DL_URL, GeoPBDownloaderV4_0
from birdnet.globals import ENV_VAR_APP_DATA
from birdnet.utils.downloads import check_source_marker
from birdnet_tests.helper import (
  create_fake_lang_dir,
  fake_labels,
  fake_zip_downloads,
  saved_model_members,
  zip_bytes,
)

pytestmark = pytest.mark.no_tf

_N_CLASSES = GeoModelV4_0.get_n_classes()
# The release's zip holds the SavedModel at its root.
_ARCHIVE = saved_model_members("")


def _stand_in_for_the_labels(monkeypatch: pytest.MonkeyPatch) -> None:
  # The label generation needs its own downloads.
  monkeypatch.setattr(
    GeoPBDownloaderV4_0,
    "ensure_labels_available",
    classmethod(
      lambda cls: create_fake_lang_dir(
        cls._get_lang_dir(), cls.AVAILABLE_LANGUAGES, _N_CLASSES
      )
    ),
  )
  monkeypatch.setattr(
    GeoPBDownloaderV4_0, "_check_labels_available", classmethod(lambda cls: True)
  )


def test_cold_cache_downloads_once_and_marks_the_model(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv(ENV_VAR_APP_DATA, str(tmp_path))
  _stand_in_for_the_labels(monkeypatch)
  digest = hashlib.sha256(zip_bytes(_ARCHIVE)).hexdigest()
  monkeypatch.setattr(geo_pb, "_PB_DL_SHA256", digest)
  calls = fake_zip_downloads(
    monkeypatch, {_PB_DL_URL: _ARCHIVE}, held_lock=GeoPBDownloaderV4_0._lock_dir()
  )

  model_dir, labels = GeoPBDownloaderV4_0.get_model_path_and_labels("en_us")
  GeoPBDownloaderV4_0.get_model_path_and_labels("de")

  assert calls == [_PB_DL_URL]
  # Spelled out rather than derived: the directory carries the zip's digest.
  assert model_dir == (
    tmp_path.resolve() / "geo-models" / "v4.0" / "pb" / f"model-fp32-{digest[:12]}"
  )
  assert (model_dir / "saved_model.pb").is_file()
  assert (model_dir / "variables" / "variables.index").is_file()
  assert check_source_marker(model_dir, _PB_DL_URL)
  assert list(labels) == fake_labels(_N_CLASSES)
  assert not GeoPBDownloaderV4_0._lock_dir().exists()


def test_a_zip_of_another_digest_is_refused_before_it_is_unpacked(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv(ENV_VAR_APP_DATA, str(tmp_path))
  _stand_in_for_the_labels(monkeypatch)
  # The real pin stays: the fake archive is not the release.
  fake_zip_downloads(monkeypatch, {_PB_DL_URL: _ARCHIVE})

  with pytest.raises(RuntimeError, match="does not match its expected checksum"):
    GeoPBDownloaderV4_0.get_model_path_and_labels("en_us")

  assert not GeoPBDownloaderV4_0._get_model_path().exists()
  assert not GeoPBDownloaderV4_0._check_model_files_available()
  assert not GeoPBDownloaderV4_0._lock_dir().exists()
