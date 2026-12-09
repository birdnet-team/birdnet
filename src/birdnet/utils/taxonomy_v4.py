"""The taxonomy of the geo V4.0 model: the localized names of its species.

The geo V4.0 label file names each class by BirdNET id, scientific name and
English name. The names in the other languages come from the BirdNET+ Taxonomy
(github.com/birdnet-team/birdnet-taxonomy), which the model joins on the
BirdNET id (``geo/models/v4_0/model.py``). The join is right only while an id
names the same species in both files; ``test_taxonomy_v4.py`` compares the
scientific names of the real files.

Like the taxonomy of the geo V3.0 model (``birdnet/utils/taxonomy_v3.py``), it
never decides what the model predicts: species identity, count and order come
from the label file, and so does the English name. A species without a name in
a language falls back to the English one, silently.

Upstream publishes the taxonomy as a zip only, which also holds a JSON file
several times the size of the CSV. The zip is downloaded, the CSV is taken out
of it, checked against the pins below and cached in a directory named after its
own SHA-256; the zip is not kept. Only the CSV is pinned, because a release's
zip can be replaced under an unchanged URL: one repacked around the same CSV
keeps working, one with another CSV fails the check until the pins name it.

Bumping the taxonomy is: update the URL, the member name and the CSV's size and
SHA-256 below, then check that every column in the geo model's
``_LANGUAGE_TO_COLUMN`` and ``_FALLBACK_COLUMN`` still exists in the new CSV
(``test_taxonomy_v4.py`` does, with the real file). A missing column does not
raise: it yields a complete file of English names.
"""

from __future__ import annotations

from pathlib import Path

from birdnet.utils.downloads import ensure_download, ensure_verified_zip_member
from birdnet.utils.label_manifest import LabelInput, artifact_is_current
from birdnet.utils.local_data import get_birdnet_app_data_folder

_TAXONOMY_V4_DL_URL = "https://github.com/birdnet-team/birdnet-taxonomy/releases/download/v0.6-Dec2026/BirdNET+_Taxonomy_v0.6-Dec2026.zip"

# The member of the zip that is kept.
_TAXONOMY_V4_CSV_NAME = "BirdNET+_Taxonomy_v0.6-Dec2026.csv"
_TAXONOMY_V4_CSV_SIZE = 16287326
_TAXONOMY_V4_CSV_SHA256 = (
  "f3c22e9fd54f28c483cca821cdb5fd54725d2ecd8fd455bc39828094bf88aace"
)


# Named after the content, so two releases cannot occupy one path, not even if
# upstream re-publishes under the same file name.
def _taxonomy_v4_dir() -> Path:
  return get_birdnet_app_data_folder() / "taxonomy-v4" / _TAXONOMY_V4_CSV_SHA256[:12]


def _taxonomy_v4_path() -> Path:
  return _taxonomy_v4_dir() / _TAXONOMY_V4_CSV_NAME


def _taxonomy_v4_lock_dir() -> Path:
  return get_birdnet_app_data_folder() / ".taxonomy_v4_0.lock"


def get_taxonomy_v4_input() -> LabelInput:
  """The taxonomy CSV as an input a generated label directory can record."""
  return LabelInput(
    path=_taxonomy_v4_path(),
    url=_TAXONOMY_V4_DL_URL,
    size=_TAXONOMY_V4_CSV_SIZE,
    sha256=_TAXONOMY_V4_CSV_SHA256,
  )


def taxonomy_v4_available() -> bool:
  """By content: a file of the right length from another release is not this one."""
  return artifact_is_current(get_taxonomy_v4_input())


def _download_taxonomy_v4() -> None:
  ensure_verified_zip_member(
    _taxonomy_v4_path(),
    _TAXONOMY_V4_DL_URL,
    _TAXONOMY_V4_CSV_NAME,
    _TAXONOMY_V4_CSV_SIZE,
    _TAXONOMY_V4_CSV_SHA256,
    "Downloading v4.0 taxonomy",
  )


def ensure_taxonomy_v4_available() -> Path:
  ensure_download(
    taxonomy_v4_available,
    _download_taxonomy_v4,
    _taxonomy_v4_lock_dir(),
    "the v4.0 taxonomy download",
  )
  return _taxonomy_v4_path()
