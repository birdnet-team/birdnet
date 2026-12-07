import threading
from pathlib import Path

import pytest

from birdnet.utils.filesystem import lock_heartbeat


@pytest.mark.no_tf
def test_the_first_beat_does_not_wait_for_the_thread(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A step can end before the thread has run, and its lock must have a beat."""
  lock_dir = tmp_path / ".lock"
  lock_dir.mkdir()
  caller = threading.get_ident()
  looked = threading.Event()
  real_touch = Path.touch

  def touch_from_a_thread_only_after_the_look(
    path: Path, *args: object, **kwargs: object
  ) -> None:
    if threading.get_ident() != caller:
      looked.wait(10)
    real_touch(path, *args, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(Path, "touch", touch_from_a_thread_only_after_the_look)
  with lock_heartbeat(lock_dir, interval_s=60):
    beat_is_there = (lock_dir / "heartbeat").is_file()
    looked.set()

  assert beat_is_there
