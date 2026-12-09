"""Label setup beats while it holds its setup lock.

The downloads inside it can take longer than a process that waits for the lock
is willing to wait on a holder that shows no sign of life: the taxonomy of the
geo 4.0 model comes as a zip of 77 MB.
"""

import inspect
from contextlib import AbstractContextManager
from pathlib import Path
from types import ModuleType

import pytest

import birdnet.acoustic.models.v3_0.model as acoustic_model_v3_0
import birdnet.geo.models.v3_0.model as geo_model_v3_0
import birdnet.geo.models.v4_0.model as geo_model_v4_0
from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxDownloaderV3_0
from birdnet.geo.models.v3_0.onnx import GeoOnnxDownloaderV3_0
from birdnet.geo.models.v4_0.onnx import GeoOnnxDownloaderV4_0
from birdnet.globals import ENV_VAR_APP_DATA
from birdnet.utils import v3_labels
from birdnet.utils.v3_labels import V3LabelDownloaderBase

_DOWNLOADERS = [
  pytest.param(downloader, module, id=downloader.__name__)
  for downloader, module in (
    (AcousticOnnxDownloaderV3_0, acoustic_model_v3_0),
    (GeoOnnxDownloaderV3_0, geo_model_v3_0),
    (GeoOnnxDownloaderV4_0, geo_model_v4_0),
  )
]


class _FirstDownloadReached(Exception):
  pass


@pytest.mark.no_tf
@pytest.mark.parametrize(("downloader", "module"), _DOWNLOADERS)
def test_the_lock_has_a_beat_when_the_first_download_starts(
  downloader: type[V3LabelDownloaderBase],
  module: ModuleType,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv(ENV_VAR_APP_DATA, str(tmp_path))
  monkeypatch.setattr(
    downloader, "_check_labels_available", classmethod(lambda cls: False)
  )
  lock_dir = module._setup_lock_dir()
  seen: list[tuple[bool, bool]] = []

  def _look(*args: object, **kwargs: object) -> None:
    seen.append(((lock_dir / "owner").is_file(), (lock_dir / "heartbeat").is_file()))
    raise _FirstDownloadReached

  monkeypatch.setattr(v3_labels, "ensure_artifact", _look)

  with pytest.raises(_FirstDownloadReached):
    downloader.ensure_labels_available()

  assert seen == [(True, True)]
  assert not lock_dir.exists()


@pytest.mark.no_tf
@pytest.mark.parametrize(("downloader", "module"), _DOWNLOADERS)
def test_the_beat_comes_several_times_within_a_waiters_patience(
  downloader: type[V3LabelDownloaderBase],
  module: ModuleType,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A waiter gives up once the beat has not changed for the lock's timeout."""
  monkeypatch.setenv(ENV_VAR_APP_DATA, str(tmp_path))
  monkeypatch.setattr(
    downloader, "_check_labels_available", classmethod(lambda cls: False)
  )
  real_lock, real_beat = v3_labels.directory_lock, v3_labels.lock_heartbeat
  timeouts: list[float] = []
  intervals: list[float] = []

  def _lock(*args: object, **kwargs: object) -> AbstractContextManager[None]:
    bound = inspect.signature(real_lock).bind(*args, **kwargs)
    bound.apply_defaults()
    timeouts.append(bound.arguments["timeout_s"])
    return real_lock(*args, **kwargs)

  def _beat(lock_dir: Path, interval_s: float) -> AbstractContextManager[None]:
    intervals.append(interval_s)
    return real_beat(lock_dir, interval_s)

  def _stop(*args: object, **kwargs: object) -> None:
    raise _FirstDownloadReached

  monkeypatch.setattr(v3_labels, "directory_lock", _lock)
  monkeypatch.setattr(v3_labels, "lock_heartbeat", _beat)
  monkeypatch.setattr(v3_labels, "ensure_artifact", _stop)

  with pytest.raises(_FirstDownloadReached):
    downloader.ensure_labels_available()

  assert len(timeouts) == len(intervals) == 1
  assert 0 < intervals[0] * 5 <= timeouts[0]
