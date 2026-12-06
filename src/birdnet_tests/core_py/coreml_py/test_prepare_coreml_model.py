"""`prepare` finds a folder the model starts from, and replaces a broken one.

The process that starts the model is faked, so these run on every platform.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import platform
import shutil
import signal
import sys
import threading
import time
from collections import namedtuple
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from birdnet.core import coreml
from birdnet.core.backends import SubprocessDiedError, SubprocessTimeout
from birdnet.core.coreml import CoreMLError, CoreMLModel, StartReport, prepare
from birdnet.globals import ENV_VAR_APP_DATA, ENV_VAR_START_METHOD
from birdnet.utils.filesystem import directory_lock
from birdnet_tests.helper import ensure_onnxruntime_or_skip

pytestmark = pytest.mark.no_tf

_CRASH = SubprocessDiedError("crashed", -signal.SIGABRT)
_KILL = SubprocessDiedError("exited with code -9.", -9)
_NO_OPERATOR = "NotImplemented: no such operator"
_Usage = namedtuple("_Usage", ["total", "used", "free"])
_Outcome = BaseException | str | tuple
_FOLDER_MIB = 690
_DAY = 24 * 3600


class _Starts:
  """Stands in for `run_in_subprocess` and plays back one outcome per start.

  A pair is the steps of a start that worked, a text an error of the model's start.
  """

  def __init__(self) -> None:
    self.outcomes: list[_Outcome] = []
    self.folders: list[Path] = []
    self.timeouts: list[float] = []
    self.exit_graces: list[float] = []

  def __call__(
    self, _fn: object, args: tuple, timeout_s: float, exit_grace_s: float = 0.0
  ) -> StartReport:
    self.timeouts.append(timeout_s)
    self.exit_graces.append(exit_grace_s)
    _model, cache_dir, _batch_size, _samples = args
    self.folders.append(cache_dir)
    assert cache_dir.is_dir()
    (cache_dir / "prepared").touch()
    outcome = self.outcomes.pop(0) if self.outcomes else (6, 10)
    if isinstance(outcome, BaseException):
      raise outcome
    if isinstance(outcome, str):
      return StartReport(model_error=outcome)
    return StartReport(*outcome)


@pytest.fixture
def starts(monkeypatch: pytest.MonkeyPatch) -> _Starts:
  ensure_onnxruntime_or_skip()
  fake = _Starts()
  monkeypatch.setattr(coreml, "run_in_subprocess", fake)
  monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(0, 0, 2**40))
  # As where macOS's cache and birdnet's data share a volume, whatever this
  # machine's layout is.
  monkeypatch.setattr(coreml, "_on_one_volume", lambda _one, _other: True)
  monkeypatch.setenv(ENV_VAR_START_METHOD, "spawn")
  return fake


@pytest.fixture
def prepare_here(tmp_path: Path) -> Callable[..., CoreMLModel]:
  model = tmp_path / "model.onnx"
  model.write_bytes(b"weights")

  def run(batch_size: int = 8, samples: int = 96_000) -> CoreMLModel:
    return prepare(model, batch_size, samples, root=tmp_path / "coreml")

  return run


def _age(path: Path, seconds: float) -> None:
  then = time.time() - seconds
  os.utime(path, (then, then))


def _edit_record(entry: Path, **changes: object) -> None:
  record = entry / "state.json"
  record.write_text(json.dumps(json.loads(record.read_text()) | changes))


def _disk_that_holds(
  monkeypatch: pytest.MonkeyPatch, root: Path, *, free_without_folders_mib: int
) -> None:
  """Each prepared folder takes 690 MiB of what is free."""

  def usage(_path: object) -> _Usage:
    free = free_without_folders_mib - _FOLDER_MIB * len(_folders(root))
    return _Usage(0, 0, free * 2**20)

  def bytes_of(path: Path) -> int:
    numbered = [p for p in (path, *path.iterdir()) if p.name.isdecimal()]
    return _FOLDER_MIB * 2**20 * len(numbered)

  monkeypatch.setattr(shutil, "disk_usage", usage)
  monkeypatch.setattr(coreml, "_bytes_of", bytes_of)


def _folders(root: Path) -> list[Path]:
  return sorted(p for p in root.glob("*/*") if p.is_dir() and p.parent.name[0] != ".")


def test_a_second_call_starts_the_same_folder(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  first = prepare_here()
  second = prepare_here()
  assert first == second
  assert (first.coreml_steps, first.other_steps) == (6, 10)
  assert starts.folders == [first.cache_dir, first.cache_dir]


def test_a_crash_of_a_prepared_folder_is_mended_with_a_new_one(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  broken = prepare_here().cache_dir
  starts.outcomes = [_CRASH]
  mended = prepare_here().cache_dir
  assert mended != broken
  assert starts.folders[-2:] == [broken, mended]
  assert prepare_here().cache_dir == mended


def test_a_folder_that_is_replaced_stays_while_it_may_be_loading(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  broken = prepare_here().cache_dir
  starts.outcomes = [_CRASH]
  mended = prepare_here().cache_dir
  prepare_here()
  assert broken.is_dir()
  _age(broken, 3700)
  prepare_here()
  assert not broken.exists()
  assert mended.is_dir()


def test_a_folder_counts_as_loading_from_its_last_use_on(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  broken = prepare_here().cache_dir
  _age(broken, 7200)
  prepare_here()
  starts.outcomes = [_CRASH]
  prepare_here()
  assert broken.is_dir()


def test_a_start_error_of_a_prepared_folder_gets_a_new_one(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  broken = prepare_here().cache_dir
  starts.outcomes = ["Fail: A valid manifest does not exist"]
  assert prepare_here().cache_dir != broken


def test_a_crash_of_a_new_folder_is_tried_once_more(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [_CRASH]
  model = prepare_here()
  assert len(starts.folders) == 2
  assert starts.folders[1] == model.cache_dir != starts.folders[0]
  assert not starts.folders[0].exists()


def test_a_process_without_an_exit_code_yet_counts_as_crashed(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [SubprocessDiedError("still ending", None)]
  prepare_here()
  assert len(starts.folders) == 2


@pytest.mark.parametrize("name", ["SIGABRT", "SIGSEGV", "SIGBUS", "SIGTRAP", "SIGILL"])
def test_each_crash_signal_is_tried_again(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel], name: str
) -> None:
  if not hasattr(signal, name):
    pytest.skip(f"no {name} here")
  starts.outcomes = [SubprocessDiedError("x", -getattr(signal, name))]
  prepare_here()
  assert len(starts.folders) == 2


def test_two_crashes_are_an_error_that_leaves_no_folder(
  tmp_path: Path, starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [_CRASH, _CRASH]
  with pytest.raises(CoreMLError, match=rf"exit code -{int(signal.SIGABRT)}") as raised:
    prepare_here()
  assert "device='CPU'" in str(raised.value)
  assert len(starts.folders) == 2
  assert _folders(tmp_path / "coreml") == []


def test_an_error_of_a_new_folder_is_not_tried_again(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [_NO_OPERATOR]
  with pytest.raises(CoreMLError, match="no such operator"):
    prepare_here()
  assert len(starts.folders) == 1


def test_a_model_that_did_not_start_is_not_started_again_that_day(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  """Every try leaves a copy in macOS's cache that birdnet cannot remove."""
  starts.outcomes = [_NO_OPERATOR]
  with pytest.raises(CoreMLError):
    prepare_here()
  with pytest.raises(CoreMLError, match="no such operator") as raised:
    prepare_here()
  assert "found in an earlier call" in str(raised.value)
  assert "device='CPU'" in str(raised.value)
  assert len(starts.folders) == 1


def test_a_model_that_did_not_start_is_started_again_once_its_folder_is_deleted(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [_NO_OPERATOR]
  with pytest.raises(CoreMLError):
    prepare_here()
  with pytest.raises(CoreMLError) as raised:
    prepare_here()
  entry = starts.folders[0].parent
  assert f"or once the folder {entry} is deleted" in str(raised.value)

  shutil.rmtree(entry)

  assert prepare_here().cache_dir.parent == entry
  assert len(starts.folders) == 2


@pytest.mark.parametrize("outcomes", [[_CRASH, _CRASH], [(0, 146)]])
def test_crashes_and_a_model_without_a_coreml_step_are_remembered_too(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel], outcomes: list[_Outcome]
) -> None:
  starts.outcomes = list(outcomes)
  with pytest.raises(CoreMLError, match="device='CPU'"):
    prepare_here()
  _edit_record(starts.folders[0].parent, failed_at=time.time() - 23 * 3600)
  with pytest.raises(CoreMLError, match="found in an earlier call"):
    prepare_here()
  assert len(starts.folders) == len(outcomes)


def test_a_model_coreml_runs_no_step_of_is_refused(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [(0, 146)]
  with pytest.raises(CoreMLError, match="CoreML runs no step of model.onnx"):
    prepare_here()


def test_it_is_tried_again_a_day_later(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [_NO_OPERATOR]
  with pytest.raises(CoreMLError):
    prepare_here()
  entry = starts.folders[0].parent
  _edit_record(entry, failed_at=time.time() - 23 * 3600)
  with pytest.raises(CoreMLError, match="found in an earlier call"):
    prepare_here()
  _edit_record(entry, failed_at=time.time() - 25 * 3600)
  model = prepare_here()
  assert len(starts.folders) == 2
  assert prepare_here() == model


def test_a_later_try_uses_a_folder_of_its_own(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  """What macOS tells its copies apart by is not known."""
  first = prepare_here().cache_dir
  starts.outcomes = [_CRASH, _CRASH, _CRASH]
  with pytest.raises(CoreMLError):
    prepare_here()
  _edit_record(first.parent, failed_at=time.time() - 2 * _DAY)
  assert prepare_here().cache_dir not in starts.folders[:4]


def test_a_time_of_failure_far_ahead_is_not_held_for_good(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [_NO_OPERATOR]
  with pytest.raises(CoreMLError):
    prepare_here()
  _edit_record(starts.folders[0].parent, failed_at=time.time() + 30 * _DAY)
  prepare_here()


def test_a_failure_of_one_size_does_not_hold_back_another(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [_NO_OPERATOR]
  with pytest.raises(CoreMLError):
    prepare_here(samples=160_000)
  prepare_here(samples=96_000)


_ELSEWHERE = [
  (_KILL, "Memory may have run out"),
  (SubprocessDiedError("exited with code -15.", -15), "code -15"),
  (SubprocessTimeout("too long"), "took more than 300 s"),
  (StartReport(other_error="OSError: no space left"), "failed: OSError: no space"),
]
# The process ended before the start, or was never made.
_NEVER_RAN = [
  (SubprocessDiedError("exited with code 1. MAIN GUARD", 1), "MAIN GUARD"),
  (AssertionError("daemonic processes"), "could not be run: daemonic"),
]


@pytest.mark.parametrize("prepared_before", [False, True])
@pytest.mark.parametrize(("outcome", "message"), _ELSEWHERE + _NEVER_RAN)
def test_a_failure_from_elsewhere_is_raised_at_once(
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
  prepared_before: bool,
  outcome: _Outcome,
  message: str,
) -> None:
  if prepared_before:
    prepare_here()
  starts.folders.clear()
  starts.outcomes = [outcome]
  with pytest.raises(CoreMLError, match=message) as raised:
    prepare_here()
  assert "device='CPU'" in str(raised.value)
  assert len(starts.folders) == 1


def test_memory_is_named_for_a_kill_only(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [SubprocessDiedError("exited with code 1.", 1)]
  with pytest.raises(CoreMLError) as raised:
    prepare_here()
  assert "emory" not in str(raised.value)


@pytest.mark.parametrize(("outcome", "_message"), _ELSEWHERE + _NEVER_RAN)
def test_one_failure_from_elsewhere_keeps_the_folder(
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
  outcome: _Outcome,
  _message: str,
) -> None:
  first = prepare_here()
  starts.outcomes = [outcome]
  with pytest.raises(CoreMLError):
    prepare_here()
  assert prepare_here() == first
  assert starts.folders == [first.cache_dir] * 3


def test_two_such_failures_in_a_row_get_a_new_folder(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  """A folder that fails this way every time must not be the only one tried."""
  first = prepare_here().cache_dir
  starts.outcomes = [_KILL, _KILL]
  with pytest.raises(CoreMLError):
    prepare_here()
  second = prepare_here().cache_dir
  assert second != first
  assert starts.folders == [first, first, first, second]
  assert prepare_here().cache_dir == second


def test_a_start_that_works_in_between_starts_the_count_again(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  first = prepare_here()
  for _ in range(3):
    starts.outcomes = [_KILL]
    with pytest.raises(CoreMLError):
      prepare_here()
    assert prepare_here() == first


@pytest.mark.parametrize(("outcome", "_message"), _ELSEWHERE)
def test_a_failure_from_elsewhere_in_a_new_folder_is_held_for_an_hour(
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
  outcome: _Outcome,
  _message: str,
) -> None:
  """It may have passed by then, and every try can leave a copy in macOS's cache."""
  starts.outcomes = [outcome]
  with pytest.raises(CoreMLError):
    prepare_here()
  entry = starts.folders[0].parent
  assert not starts.folders[0].exists()
  _edit_record(entry, failed_at=time.time() - 59 * 60)
  with pytest.raises(CoreMLError, match="found in an earlier call"):
    prepare_here()
  assert len(starts.folders) == 1
  _edit_record(entry, failed_at=time.time() - 61 * 60)
  prepare_here()
  assert len(starts.folders) == 2


def test_failures_from_elsewhere_that_go_on_cost_one_new_folder_an_hour(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  first = prepare_here().cache_dir
  for _ in range(8):
    starts.outcomes = [_KILL, _KILL]
    with pytest.raises(CoreMLError):
      prepare_here()
  assert starts.folders.count(first) == 3
  assert len(set(starts.folders) - {first}) == 1


@pytest.mark.parametrize(("outcome", "_message"), _NEVER_RAN)
def test_a_start_that_never_ran_costs_a_prepared_folder_nothing(
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
  outcome: _Outcome,
  _message: str,
) -> None:
  """A caller's own mistake, such as a script without the main guard."""
  first = prepare_here()
  for _ in range(3):
    starts.outcomes = [outcome]
    with pytest.raises(CoreMLError):
      prepare_here()
  assert prepare_here() == first
  assert starts.folders == [first.cache_dir] * 5


@pytest.mark.parametrize(("outcome", "_message"), _NEVER_RAN)
def test_a_start_that_never_ran_is_not_held_against_the_next_caller(
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
  outcome: _Outcome,
  _message: str,
) -> None:
  starts.outcomes = [outcome]
  with pytest.raises(CoreMLError):
    prepare_here()
  prepare_here()
  assert len(starts.folders) == 2


def test_every_start_has_the_time_limit(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  prepare_here()
  assert starts.timeouts == [300]


def test_the_process_of_a_start_is_given_time_to_end(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  """A kill right after its report would meet it while CoreML closes."""
  prepare_here()
  assert starts.exit_graces == [10]


def test_a_failed_repair_says_so_and_warns(
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  # The package logger does not propagate; before pytest 9.1 caplog only saw
  # records that reached the root logger.
  monkeypatch.setattr(logging.getLogger("birdnet"), "propagate", True)
  prepare_here()
  starts.outcomes = [_CRASH, _CRASH, _CRASH]
  with (
    caplog.at_level(logging.WARNING, logger="birdnet"),
    pytest.raises(CoreMLError, match="does not start with CoreML"),
  ):
    prepare_here()
  assert any("preparing it again" in r.getMessage() for r in caplog.records)


def test_an_interrupted_preparation_is_not_reused(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [KeyboardInterrupt()]
  with pytest.raises(KeyboardInterrupt):
    prepare_here()
  assert not starts.folders[0].exists()
  assert prepare_here().cache_dir != starts.folders[0]


def test_a_killed_preparation_is_not_reused(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  """Its folder holds files, but no call recorded it as prepared."""
  first = prepare_here().cache_dir
  state = first.parent / "state.json"
  state.write_text(json.dumps({"prepared": None, "last": 0}))
  assert prepare_here().cache_dir != first


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"prepared": "x", "last": 1}'])
def test_an_unreadable_record_means_preparing_again(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel], content: str
) -> None:
  first = prepare_here().cache_dir
  (first.parent / "state.json").write_text(content)
  assert prepare_here().cache_dir != first


def test_a_folder_that_is_gone_is_prepared_again(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  first = prepare_here().cache_dir
  shutil.rmtree(first)
  second = prepare_here().cache_dir
  assert second != first
  assert starts.folders == [first, second]


def test_the_prepared_model_names_its_sizes_and_steps(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  starts.outcomes = [(7, 3)]
  found = prepare_here(batch_size=4, samples=48_000)
  assert found == CoreMLModel(starts.folders[0], 4, 48_000, 7, 3)


@pytest.mark.parametrize("change", [{"batch_size": 4}, {"samples": 48_000}])
def test_each_size_has_a_folder_of_its_own(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel], change: dict[str, int]
) -> None:
  assert prepare_here().cache_dir.parent != prepare_here(**change).cache_dir.parent


def test_another_model_under_the_same_path_has_a_folder_of_its_own(
  tmp_path: Path, starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  first = prepare_here().cache_dir
  (tmp_path / "model.onnx").write_bytes(b"WEIGHTS")
  assert prepare_here().cache_dir.parent != first.parent


def test_a_model_moved_to_another_path_has_a_folder_of_its_own(
  tmp_path: Path, starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  first = prepare_here().cache_dir
  other = tmp_path / "other.onnx"
  shutil.copy(tmp_path / "model.onnx", other)
  second = prepare(other, 8, 96_000, root=tmp_path / "coreml").cache_dir
  assert second.parent != first.parent


@pytest.mark.parametrize("part", ["runtime", "macos", "machine", "units", "format"])
def test_another_environment_has_a_folder_of_its_own(
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
  part: str,
) -> None:
  import onnxruntime

  first = prepare_here().cache_dir
  if part == "runtime":
    monkeypatch.setattr(onnxruntime, "__version__", "99.0")
  elif part == "macos":
    monkeypatch.setattr(platform, "version", lambda: "another build")
  elif part == "machine":
    monkeypatch.setattr(platform, "machine", lambda: "another machine")
  elif part == "units":
    monkeypatch.setattr(coreml, "_COMPUTE_UNITS", "ALL")
  else:
    monkeypatch.setattr(coreml, "_MODEL_FORMAT", "NeuralNetwork")
  assert prepare_here().cache_dir.parent != first.parent


def _prepare_sizes(
  prepare_here: Callable[..., CoreMLModel], ages_s: dict[int, float]
) -> dict[int, Path]:
  entries = {b: prepare_here(batch_size=b).cache_dir.parent for b in ages_s}
  for batch_size, age in ages_s.items():
    _age(entries[batch_size] / "state.json", age)
  return entries


def test_beyond_three_models_those_unused_for_a_day_go(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  entries = _prepare_sizes(
    prepare_here, {1: 5 * _DAY, 2: 4 * _DAY, 3: 3 * _DAY, 4: 2 * _DAY}
  )
  # 1 is used again, so 2 is now the one unused for longest.
  prepare_here(batch_size=1)
  assert not entries[2].exists()
  assert all(entries[b].is_dir() for b in (1, 3, 4))


def test_a_model_used_again_counts_as_used_today(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  entry = prepare_here(batch_size=1).cache_dir.parent
  _age(entry / "state.json", 10 * _DAY)
  prepare_here(batch_size=1)
  for batch_size in (2, 3, 4):
    prepare_here(batch_size=batch_size)
  assert entry.is_dir()


def test_models_used_today_are_not_built_again_and_again(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  made = {prepare_here(batch_size=b).cache_dir for b in (1, 2, 3, 4, 5)}
  again = {prepare_here(batch_size=b).cache_dir for b in (1, 2, 3, 4, 5)}
  assert again == made
  assert all((folder / "prepared").is_file() for folder in made)


def test_a_time_a_little_ahead_counts_as_used_just_now(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  """A file server's clock can be ahead of this machine's."""
  entries = _prepare_sizes(prepare_here, {1: -30, 2: -30, 3: -30})
  replaced = prepare_here(batch_size=4).cache_dir
  starts.outcomes = [_CRASH]
  prepare_here(batch_size=4)
  _age(replaced, -30)
  prepare_here(batch_size=4)
  assert all(entry.is_dir() for entry in entries.values())
  assert replaced.is_dir()


def test_a_clock_that_was_set_back_does_not_keep_folders_for_good(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  broken = prepare_here().cache_dir
  starts.outcomes = [_CRASH]
  prepare_here()
  _age(broken, -30 * _DAY)
  prepare_here()
  assert not broken.exists()


def test_the_folder_of_another_model_stays_however_old_it_is(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  other = prepare_here(batch_size=1).cache_dir
  _age(other, 2 * _DAY)
  prepare_here(batch_size=2)
  assert other.is_dir()


def test_what_another_model_no_longer_needs_is_removed_as_well(
  starts: _Starts, prepare_here: Callable[..., CoreMLModel]
) -> None:
  replaced = prepare_here(batch_size=1).cache_dir
  starts.outcomes = [_CRASH]
  kept = prepare_here(batch_size=1).cache_dir
  _age(replaced, 7200)
  prepare_here(batch_size=2)
  assert not replaced.exists()
  assert kept.is_dir()


def test_folders_birdnet_did_not_make_are_left_alone(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  root = tmp_path / "coreml"
  foreign = [root / name / "0" for name in ("acoustic-models", "mine", "7")]
  for folder in foreign:
    folder.mkdir(parents=True)
  entries = _prepare_sizes(
    prepare_here, {1: 5 * _DAY, 2: 4 * _DAY, 3: 3 * _DAY, 4: 2 * _DAY}
  )
  prepare_here(batch_size=5)
  assert not entries[1].exists()
  assert not entries[2].exists()
  # Removing one model's folder leaves just enough.
  n_folders = len(_folders(root))
  _disk_that_holds(
    monkeypatch, root, free_without_folders_mib=2048 + _FOLDER_MIB * (n_folders - 1)
  )
  prepare_here(batch_size=6)
  assert not entries[3].exists()
  assert entries[4].is_dir()
  assert all(folder.is_dir() for folder in foreign)


def test_the_lock_is_kept_beating_and_left_in_place(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  lock = tmp_path / "coreml" / ".prepare.lock"
  seen: list[tuple[bool, bool]] = []
  real = coreml._remove_unused

  def watch(root: Path, entry: Path) -> None:
    _age(lock, 10**6)
    real(root, entry)
    seen.append((lock.is_dir(), (lock / "heartbeat").is_file()))

  monkeypatch.setattr(coreml, "_remove_unused", watch)
  prepare_here()
  for batch_size in (1, 2, 3):
    prepare_here(batch_size=batch_size)
  assert seen == [(True, True)] * 4


def test_a_waiter_takes_the_lock_over_only_after_many_missed_beats(
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  """A holder whose beat is late, on a machine that swaps, must keep its lock."""
  seen: dict[str, float] = {}
  real_lock, real_beat = coreml.directory_lock, coreml.lock_heartbeat

  def lock(lock_dir: Path, description: str, *, stale_after_s: float) -> object:
    seen["stale"] = stale_after_s
    return real_lock(lock_dir, description, stale_after_s=stale_after_s)

  def beat(lock_dir: Path, interval_s: float) -> object:
    seen["beat"] = interval_s
    return real_beat(lock_dir, interval_s)

  monkeypatch.setattr(coreml, "directory_lock", lock)
  monkeypatch.setattr(coreml, "lock_heartbeat", beat)
  prepare_here()
  assert seen["stale"] >= 20 * seen["beat"]
  assert seen["stale"] <= 300


def test_a_lock_of_a_process_number_that_lives_on_is_taken_over(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  monkeypatch.setattr(coreml, "_LOCK_STALE_AFTER_S", 0.3)
  lock = tmp_path / "coreml" / ".prepare.lock"
  lock.mkdir(parents=True)
  (lock / "owner").write_text(str(os.getppid()))
  prepare_here()
  assert len(starts.folders) == 1


def test_the_default_place_is_the_app_data_folder(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, starts: _Starts
) -> None:
  monkeypatch.setenv(ENV_VAR_APP_DATA, str(tmp_path / "data"))
  model = tmp_path / "model.onnx"
  model.write_bytes(b"weights")
  found = prepare(model, 8, 96_000)
  assert found.cache_dir.parent.parent == (tmp_path / "data" / "coreml-v1").resolve()


def test_a_missing_onnxruntime_is_a_coreml_error(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setitem(sys.modules, "onnxruntime", None)
  monkeypatch.setenv(ENV_VAR_START_METHOD, "spawn")
  model = tmp_path / "model.onnx"
  model.write_bytes(b"weights")
  with pytest.raises(CoreMLError, match="device='CPU'") as raised:
    prepare(model, 8, 96_000, root=tmp_path / "coreml")
  assert "onnxruntime" in str(raised.value)


def test_a_missing_model_file_is_a_coreml_error(
  tmp_path: Path, starts: _Starts
) -> None:
  with pytest.raises(CoreMLError, match="device='CPU'"):
    prepare(tmp_path / "gone.onnx", 8, 96_000, root=tmp_path / "coreml")


def test_a_data_folder_that_cannot_be_made_is_a_coreml_error(
  tmp_path: Path, starts: _Starts
) -> None:
  model = tmp_path / "model.onnx"
  model.write_bytes(b"weights")
  (tmp_path / "file").touch()
  with pytest.raises(CoreMLError, match="device='CPU'"):
    prepare(model, 8, 96_000, root=tmp_path / "file" / "coreml")


def test_a_busy_lock_is_a_coreml_error(
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  def busy(*_args: object, **_kwargs: object) -> None:
    raise TimeoutError("held elsewhere")

  monkeypatch.setattr(coreml, "directory_lock", busy)
  with pytest.raises(CoreMLError, match="held elsewhere"):
    prepare_here()


def test_an_unguarded_script_is_told_before_the_lock(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  monkeypatch.setattr(mp.current_process(), "_inheriting", True, raising=False)
  with (
    directory_lock(tmp_path / "coreml" / ".prepare.lock", "the caller"),
    pytest.raises(RuntimeError, match="__main__"),
  ):
    prepare_here()


@pytest.mark.parametrize("method", ["fork", "forkserver"])
def test_a_start_method_that_forks_is_refused_before_anything_is_made(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
  method: str,
) -> None:
  """macOS ends a forked process that uses CoreML."""
  monkeypatch.setattr(coreml, "resolve_start_method", lambda: method)
  with pytest.raises(CoreMLError, match="needs the 'spawn' start method") as raised:
    prepare_here()
  assert f"'{method}'" in str(raised.value)
  assert "device='CPU'" in str(raised.value)
  assert starts.folders == []
  assert not (tmp_path / "coreml").exists()


def test_low_disk_space_first_frees_what_a_killed_call_left(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  left = prepare_here().cache_dir
  (left.parent / "state.json").write_text(json.dumps({"prepared": None, "last": 0}))
  _disk_that_holds(monkeypatch, tmp_path / "coreml", free_without_folders_mib=2100)
  assert prepare_here().cache_dir != left
  assert not left.exists()


def test_low_disk_space_first_frees_the_folder_that_failed(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  broken = prepare_here().cache_dir
  _disk_that_holds(monkeypatch, tmp_path / "coreml", free_without_folders_mib=2100)
  starts.outcomes = [_CRASH]
  assert prepare_here().cache_dir != broken
  assert not broken.exists()


def test_low_disk_space_frees_unused_models_oldest_first(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  entries = _prepare_sizes(prepare_here, {1: 7200, 2: 9000, 3: 60})
  # Two folders may stay next to what is needed.
  _disk_that_holds(monkeypatch, tmp_path / "coreml", free_without_folders_mib=3450)
  prepare_here(batch_size=4)
  assert not entries[2].exists()
  assert entries[1].is_dir()
  assert entries[3].is_dir()


def test_low_disk_space_spares_a_model_used_this_hour(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  recent = prepare_here(batch_size=1).cache_dir
  _disk_that_holds(monkeypatch, tmp_path / "coreml", free_without_folders_mib=2100)
  with pytest.raises(CoreMLError, match="1410 MiB are left") as raised:
    prepare_here(batch_size=2)
  message = str(raised.value)
  assert "device='CPU'" in message, message
  # macOS has emptied its own cache long before the disk is this full.
  assert "Library/Caches" not in message, message
  assert recent.is_dir()


def test_a_kill_on_a_nearly_full_disk_costs_no_folder(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  first = prepare_here()
  _disk_that_holds(monkeypatch, tmp_path / "coreml", free_without_folders_mib=1900)
  starts.outcomes = [_KILL]
  with pytest.raises(CoreMLError, match="Memory may have run out"):
    prepare_here()
  assert prepare_here() == first


def test_a_folder_is_not_given_up_for_a_new_one_there_is_no_room_for(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  """Removing it would not free enough, and it may start the next time."""
  first = prepare_here()
  _disk_that_holds(monkeypatch, tmp_path / "coreml", free_without_folders_mib=1900)
  starts.outcomes = [_KILL, _KILL]
  with pytest.raises(CoreMLError, match="Memory may have run out"):
    prepare_here()
  with pytest.raises(CoreMLError, match="1210 MiB are left"):
    prepare_here()
  assert first.cache_dir.is_dir()
  assert prepare_here() == first


def test_another_model_is_not_removed_when_that_frees_too_little(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  entries = _prepare_sizes(prepare_here, {1: 7200})
  _disk_that_holds(monkeypatch, tmp_path / "coreml", free_without_folders_mib=1900)
  with pytest.raises(CoreMLError, match="1210 MiB are left"):
    prepare_here(batch_size=2)
  assert _folders(tmp_path / "coreml") == [entries[1] / "0"]


def test_the_size_of_a_folder_is_that_of_its_files(tmp_path: Path) -> None:
  (tmp_path / "model" / "weights").mkdir(parents=True)
  (tmp_path / "model" / "weights" / "weight.bin").write_bytes(b"x" * 5000)
  (tmp_path / "model" / "manifest.json").write_bytes(b"x" * 300)
  assert 5300 <= coreml._bytes_of(tmp_path) < 5300 + 3 * 4096


def test_exactly_the_space_needed_is_enough(
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(0, 0, 2**31))
  prepare_here()
  monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(0, 0, 2**31 - 1))
  with pytest.raises(CoreMLError, match="2048 MiB of"):
    prepare_here(batch_size=2)


def test_little_free_disk_space_is_an_error_before_anything_starts(
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(0, 0, 2**30))
  with pytest.raises(CoreMLError, match="1024 MiB are left"):
    prepare_here()
  assert starts.folders == []


def _cache_of_macos_on_another_volume(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, free_mib: int
) -> Path:
  caches = tmp_path / "home" / "Library" / "Caches"
  caches.mkdir(parents=True)
  monkeypatch.setattr(coreml, "_macos_cache_dir", lambda: caches)
  monkeypatch.setattr(coreml, "_on_one_volume", lambda _one, _other: False)
  monkeypatch.setattr(
    shutil,
    "disk_usage",
    lambda path: _Usage(0, 0, free_mib * 2**20 if Path(path) == caches else 2**40),
  )
  return caches


def test_no_room_for_the_copy_of_macos_on_its_own_volume_is_an_error(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  """With birdnet's data on another volume, its free space says nothing of it."""
  caches = _cache_of_macos_on_another_volume(monkeypatch, tmp_path, free_mib=1023)
  with pytest.raises(CoreMLError) as raised:
    prepare_here()
  message = str(raised.value)
  assert f"needs 1024 MiB of free disk space at {caches}" in message, message
  assert "1023 MiB are left" in message, message
  assert "device='CPU'" in message, message
  assert starts.folders == []


def test_exactly_the_room_for_the_copy_of_macos_is_enough(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  _cache_of_macos_on_another_volume(monkeypatch, tmp_path, free_mib=1024)
  prepare_here()
  assert len(starts.folders) == 1


def test_a_folder_is_not_given_up_without_room_for_the_copy_of_macos(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  """Nor is anything removed to make room on the volume of birdnet's data."""
  first = prepare_here()
  _cache_of_macos_on_another_volume(monkeypatch, tmp_path, free_mib=0)
  # Full as well, and the folder would free what is needed there.
  monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(0, 0, 0))
  monkeypatch.setattr(coreml, "_bytes_of", lambda _p: 2 * 2**30)
  starts.outcomes = [_CRASH]
  with pytest.raises(CoreMLError, match="where macOS keeps a copy of its own"):
    prepare_here()
  assert first.cache_dir.is_dir()
  starts.outcomes = []
  assert prepare_here() == first


def test_the_cache_of_macos_on_the_volume_of_the_data_is_not_asked_again(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  """One volume: the room `_make_room` keeps is for both."""
  caches = _cache_of_macos_on_another_volume(monkeypatch, tmp_path, free_mib=0)
  volumes: list[tuple[Path, Path]] = []
  monkeypatch.setattr(
    coreml, "_on_one_volume", lambda one, other: volumes.append((one, other)) or True
  )
  found = prepare_here()
  assert volumes == [(caches, found.cache_dir.parent)]


def test_a_system_without_the_cache_of_macos_is_not_asked(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  _cache_of_macos_on_another_volume(monkeypatch, tmp_path, free_mib=0)
  missing = tmp_path / "no such folder"
  monkeypatch.setattr(coreml, "_macos_cache_dir", lambda: missing)
  monkeypatch.setattr(
    shutil,
    "disk_usage",
    lambda path: _Usage(0, 0, 0 if Path(path) == missing else 2**40),
  )
  prepare_here()
  assert len(starts.folders) == 1


def test_the_cache_of_macos_is_in_the_home_folder(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  monkeypatch.setattr(Path, "home", lambda: tmp_path)
  assert coreml._macos_cache_dir() == tmp_path / "Library" / "Caches"


def test_folders_are_on_one_volume_if_their_device_is_the_same(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  devices = {Path("data"): 1, Path("caches"): 1, Path("elsewhere"): 2}
  real_stat = Path.stat

  def stat(path: Path) -> object:
    if path in devices:
      return SimpleNamespace(st_dev=devices[path])
    return real_stat(path)

  monkeypatch.setattr(Path, "stat", stat)
  one_volume = coreml._on_one_volume(Path("caches"), Path("data"))
  two_volumes = not coreml._on_one_volume(Path("caches"), Path("elsewhere"))
  monkeypatch.undo()
  assert one_volume
  assert two_volumes


def test_a_prepared_model_is_started_whatever_is_free(
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  first = prepare_here()
  monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(0, 0, 0))
  assert prepare_here() == first


def test_two_callers_prepare_one_after_the_other(
  monkeypatch: pytest.MonkeyPatch,
  starts: _Starts,
  prepare_here: Callable[..., CoreMLModel],
) -> None:
  inside = threading.Semaphore(1)
  overlapped = []

  def one_at_a_time(
    fn: object, args: tuple, timeout_s: float, **kwargs: float
  ) -> StartReport:
    if not inside.acquire(blocking=False):
      overlapped.append(True)
      return StartReport(6, 10)
    try:
      threading.Event().wait(0.3)
      return starts(fn, args, timeout_s, **kwargs)
    finally:
      inside.release()

  monkeypatch.setattr(coreml, "run_in_subprocess", one_at_a_time)
  found: list[CoreMLModel] = []
  threads = [
    threading.Thread(target=lambda: found.append(prepare_here())) for _ in range(2)
  ]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join(60)
  assert overlapped == []
  assert len(found) == 2
  assert found[0] == found[1]


def test_steps_are_counted_by_the_provider_that_ran_them() -> None:
  events = [
    {"cat": "Session", "args": {}},
    {"cat": "Node", "args": {"provider": "CoreMLExecutionProvider"}},
    {"cat": "Node", "args": {"provider": "CPUExecutionProvider"}},
    {"cat": "Node", "args": {"provider": "CPUExecutionProvider"}},
    {"cat": "Node", "args": {}},
    {"cat": "Node"},
  ]
  assert coreml._steps_by_provider(events) == {
    "CoreMLExecutionProvider": 1,
    "CPUExecutionProvider": 2,
  }
