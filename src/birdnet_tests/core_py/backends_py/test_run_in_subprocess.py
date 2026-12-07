import multiprocessing as mp
import os
import pickle
import signal
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

from birdnet.core import backends
from birdnet.core.backends import SubprocessDiedError, run_in_subprocess
from birdnet.core.child_env import OPENBLAS_THREADS_VAR
from birdnet_tests.fake_acoustic_backend import raise_foreign_load_error

pytestmark = pytest.mark.no_tf


def test_returns_what_the_function_returns_in_another_process() -> None:
  pid = run_in_subprocess(os.getpid, (), timeout_s=60)
  assert pid != os.getpid()


def test_the_child_starts_with_one_blas_thread(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.delenv(OPENBLAS_THREADS_VAR, raising=False)
  found = run_in_subprocess(os.getenv, (OPENBLAS_THREADS_VAR,), timeout_s=60)
  assert found == "1"
  assert OPENBLAS_THREADS_VAR not in os.environ


def test_raises_what_the_function_raises() -> None:
  with pytest.raises(ValueError, match=r"invalid literal"):
    run_in_subprocess(int, ("not a number",), timeout_s=60)


def test_a_non_builtin_exception_arrives_as_runtime_error_naming_it() -> None:
  """Unpickling the original would import its module into this process."""
  with pytest.raises(RuntimeError, match=r"^ForeignLoadError: bad weights$"):
    run_in_subprocess(raise_foreign_load_error, (), timeout_s=60)
  assert "birdnet_tests.foreign_load_error" not in sys.modules


def _workers() -> set[int]:
  """Our child processes, apart from multiprocessing's resource tracker, which
  POSIX starts with the first spawned process and keeps for the process's life."""
  workers: set[int] = set()
  for child in psutil.Process().children():
    try:
      cmdline = " ".join(child.cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied):
      # Exited between the listing and this call: not a leftover.
      continue
    if "resource_tracker" not in cmdline:
      workers.add(child.pid)
  return workers


def test_a_hanging_function_is_killed_at_the_timeout() -> None:
  """Nothing may outlive the timeout: a worker left behind would hold up the
  interpreter's exit."""
  before = _workers()
  started = time.monotonic()
  with pytest.raises(TimeoutError, match=r"did not finish within 1 s"):
    run_in_subprocess(time.sleep, (60,), timeout_s=1)

  assert time.monotonic() - started < 10
  assert _workers() - before == set()


def _report_and_write_a_second_later(marker: str) -> str:
  """The process ends only once this thread has, as one closing a model does."""

  def write() -> None:
    time.sleep(1)
    Path(marker).write_text("ended by itself")

  threading.Thread(target=write).start()
  return "reported"


def test_a_process_that_has_reported_is_killed_at_once_by_default(
  tmp_path: Path,
) -> None:
  marker = tmp_path / "marker"
  before = _workers()

  found = run_in_subprocess(
    _report_and_write_a_second_later, (str(marker),), timeout_s=60
  )

  assert found == "reported"
  assert _workers() - before == set()
  assert not marker.exists()


def test_a_process_that_has_reported_is_given_the_time_asked_for_to_end(
  tmp_path: Path,
) -> None:
  marker = tmp_path / "marker"
  started = time.monotonic()

  found = run_in_subprocess(
    _report_and_write_a_second_later, (str(marker),), timeout_s=60, exit_grace_s=120
  )

  assert found == "reported"
  assert marker.read_text() == "ended by itself"
  # It waits for the end of the process, not for the time it may take.
  assert time.monotonic() - started < 60


def test_a_process_that_does_not_end_in_the_time_given_is_killed(
  tmp_path: Path,
) -> None:
  marker = tmp_path / "marker"
  before = _workers()

  run_in_subprocess(
    _report_and_write_a_second_later, (str(marker),), timeout_s=60, exit_grace_s=0.1
  )

  assert _workers() - before == set()
  assert not marker.exists()


def test_a_function_that_cannot_be_pickled_starts_nothing() -> None:
  """On Windows a process whose start fails after creation stays alive and can
  answer the next call in its place."""
  before = _workers()
  with pytest.raises(Exception, match=r"[Pp]ickl"):
    run_in_subprocess(lambda: None, (), timeout_s=5)

  assert _workers() - before == set()
  assert run_in_subprocess(os.getpid, (), timeout_s=60) != os.getpid()


def test_a_child_that_exits_with_code_1_points_a_script_at_its_main_guard() -> None:
  """What a child leaves that ran an unguarded main script while importing it."""
  with pytest.raises(
    RuntimeError,
    match=r'exited with code 1 before reporting.*if __name__ == "__main__"',
  ):
    run_in_subprocess(os._exit, (1,), timeout_s=60)


def test_a_child_that_exits_with_another_code_gets_no_such_hint() -> None:
  with pytest.raises(SubprocessDiedError, match=r"exited with code 3 before") as raised:
    run_in_subprocess(os._exit, (3,), timeout_s=60)

  assert "__main__" not in str(raised.value)


@pytest.mark.skipif(os.name == "nt", reason="exit codes of signals are POSIX")
def test_a_child_killed_by_a_signal_reports_it_as_its_exit_code() -> None:
  with pytest.raises(SubprocessDiedError) as raised:
    run_in_subprocess(os.abort, (), timeout_s=60)
  assert raised.value.exitcode == -signal.SIGABRT


def test_the_error_of_a_dead_child_survives_pickling() -> None:
  error = pickle.loads(pickle.dumps(SubprocessDiedError("gone", -6)))
  assert (str(error), error.exitcode) == ("gone", -6)


def test_under_fork_exit_code_1_gets_no_such_hint(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A forked child does not import the main script. The method is only
  resolved as fork here; the child is spawned, so nothing forks in this lane."""
  spawn = mp.get_context("spawn")
  monkeypatch.setattr(backends, "resolve_start_method", lambda: "fork")
  monkeypatch.setattr(backends.multiprocessing, "get_context", lambda _: spawn)

  with pytest.raises(RuntimeError, match=r"exited with code 1 before") as raised:
    run_in_subprocess(os._exit, (1,), timeout_s=60)

  assert "__main__" not in str(raised.value)


def test_nothing_is_started_in_a_process_importing_the_main_script(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  before = _workers()
  # The flag multiprocessing sets on a new process around that import.
  monkeypatch.setattr(mp.current_process(), "_inheriting", True, raising=False)

  with pytest.raises(RuntimeError, match=r'if __name__ == "__main__"'):
    run_in_subprocess(os.getpid, (), timeout_s=60)

  assert _workers() - before == set()
