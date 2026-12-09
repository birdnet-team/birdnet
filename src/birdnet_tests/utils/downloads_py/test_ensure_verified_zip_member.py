"""ensure_verified_zip_member(..): the pinned member, whichever zip carries it."""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from pathlib import Path

import pytest

from birdnet.utils import downloads
from birdnet.utils.downloads import ensure_verified_zip_member
from birdnet_tests.helper import zip_bytes

pytestmark = pytest.mark.no_tf

_URL = "https://example.org/release.zip"
_MEMBER = "names.csv"
_CONTENT = b"the pinned release\n"
_SAME_LENGTH = b"another release!!!\n"
assert len(_SAME_LENGTH) == len(_CONTENT)


@pytest.fixture
def path(tmp_path: Path) -> Path:
  return tmp_path / "cache" / "names.csv"


def _serve(
  monkeypatch: pytest.MonkeyPatch, served: bytes
) -> list[tuple[Path, int | None]]:
  """Fake the transport: write `served` and record each target and pinned size."""
  calls: list[tuple[Path, int | None]] = []

  def fake(
    url: str,
    file_path: Path,
    *,
    download_size: int | None = None,
    description: str | None = None,
  ) -> int:
    assert url == _URL
    calls.append((file_path, download_size))
    file_path.write_bytes(served)
    return len(served)

  monkeypatch.setattr(downloads, "download_file_tqdm", fake)
  return calls


def _deflated(members: dict[str, bytes]) -> bytes:
  buffer = io.BytesIO()
  with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
    for member, content in members.items():
      archive.writestr(zipfile.ZipInfo(member), content, zipfile.ZIP_DEFLATED)
  return buffer.getvalue()


def _ensure(path: Path) -> None:
  ensure_verified_zip_member(
    path,
    _URL,
    _MEMBER,
    len(_CONTENT),
    hashlib.sha256(_CONTENT).hexdigest(),
    "test zip",
  )


def _refuse_rename(monkeypatch: pytest.MonkeyPatch, held: bytes) -> None:
  """Windows: a concurrent process published `held` at the path and holds it."""
  real_replace = os.replace

  def refused(src: str | Path, dst: str | Path) -> None:
    if Path(src).name != "member":
      real_replace(src, dst)
      return
    Path(dst).write_bytes(held)
    raise PermissionError("the file is open in another process")

  monkeypatch.setattr(downloads.os, "replace", refused)


def test_the_member_lands_at_the_path_and_the_zip_is_not_kept(
  path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  served = zip_bytes({"big.json": b"{}" * 500, _MEMBER: _CONTENT})
  calls = _serve(monkeypatch, served)

  _ensure(path)

  assert path.read_bytes() == _CONTENT
  assert list(path.parent.iterdir()) == [path]
  assert len(calls) == 1
  scratch, download_size = calls[0]
  # Beside the target, so the last step is a rename on one file system.
  assert scratch.parent.parent == path.parent
  # The zip's size is not pinned: the member is what has to match.
  assert download_size is None


def test_a_current_file_is_not_downloaded_again(
  path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  path.parent.mkdir()
  path.write_bytes(_CONTENT)
  calls = _serve(monkeypatch, b"")

  _ensure(path)

  assert calls == []


def test_a_same_length_file_of_other_content_is_replaced(
  path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  path.parent.mkdir()
  path.write_bytes(_SAME_LENGTH)
  calls = _serve(monkeypatch, zip_bytes({_MEMBER: _CONTENT}))

  _ensure(path)

  assert len(calls) == 1
  assert path.read_bytes() == _CONTENT


def test_a_zip_repacked_around_the_same_member_is_accepted(
  path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Upstream replaces a release's zip in place; the member decides."""
  repacked = _deflated({_MEMBER: _CONTENT, "added-later.md": b"notes\n"})
  assert repacked != zip_bytes({_MEMBER: _CONTENT})
  _serve(monkeypatch, repacked)

  _ensure(path)

  assert path.read_bytes() == _CONTENT


def test_a_member_of_other_content_raises_and_leaves_nothing(
  path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _serve(monkeypatch, zip_bytes({_MEMBER: _SAME_LENGTH}))

  with pytest.raises(RuntimeError) as raised:
    _ensure(path)

  message = str(raised.value)
  assert f"'{_MEMBER}' in the zip downloaded from {_URL}" in message
  assert hashlib.sha256(_SAME_LENGTH).hexdigest() in message
  assert hashlib.sha256(_CONTENT).hexdigest() in message
  assert list(path.parent.iterdir()) == []


def test_a_longer_member_is_unpacked_one_byte_past_the_pinned_size_only(
  path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _serve(monkeypatch, _deflated({_MEMBER: _CONTENT + b"\0" * 5_000_000}))
  hashed_sizes: list[int] = []
  real_sha256_file = downloads.sha256_file

  def recording(file: Path) -> str:
    hashed_sizes.append(file.stat().st_size)
    return real_sha256_file(file)

  monkeypatch.setattr(downloads, "sha256_file", recording)

  with pytest.raises(RuntimeError, match="does not match its expected checksum"):
    _ensure(path)

  assert hashed_sizes == [len(_CONTENT) + 1]
  assert not path.exists()


def test_a_zip_without_the_member_raises(
  path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _serve(monkeypatch, zip_bytes({"renamed.csv": _CONTENT}))

  with pytest.raises(
    RuntimeError, match=rf"^'{_MEMBER}' could not be read from the zip downloaded"
  ):
    _ensure(path)

  assert list(path.parent.iterdir()) == []


def test_a_download_that_is_no_zip_raises(
  path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _serve(monkeypatch, b"<html>Not Found</html>")

  with pytest.raises(
    RuntimeError, match=rf"^'{_MEMBER}' could not be read from the zip downloaded"
  ):
    _ensure(path)

  assert list(path.parent.iterdir()) == []


def test_a_refused_rename_onto_the_wanted_bytes_is_no_error(
  path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _serve(monkeypatch, zip_bytes({_MEMBER: _CONTENT}))
  _refuse_rename(monkeypatch, held=_CONTENT)

  _ensure(path)

  assert path.read_bytes() == _CONTENT


def test_a_refused_rename_onto_other_bytes_raises(
  path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _serve(monkeypatch, zip_bytes({_MEMBER: _CONTENT}))
  _refuse_rename(monkeypatch, held=_SAME_LENGTH)

  with pytest.raises(PermissionError):
    _ensure(path)
