"""Preparing a model for CoreML, and recovering from a damaged copy of it.

ONNX Runtime converts a model for CoreML into a cache folder, and macOS keeps a
copy of its own that it made from that folder. With a file missing from that copy
Apple's code calls ``abort()`` on every start, which no Python code can catch.
Converting the model again makes macOS build a new copy, so `prepare` starts the
model in a process of its own first and, if that fails, once more in a new folder.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import signal
import tempfile
import time
from collections import Counter
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple

from birdnet.core.backends import (
  SubprocessDiedError,
  SubprocessTimeout,
  run_in_subprocess,
)
from birdnet.core.start_method import raise_if_importing_main, resolve_start_method
from birdnet.utils.downloads import sha256_file
from birdnet.utils.filesystem import (
  directory_lock,
  lock_heartbeat,
  write_text_atomic,
)
from birdnet.utils.local_data import get_birdnet_app_data_folder
from birdnet.utils.logging_utils import get_logger_for_package

_LOGGER = get_logger_for_package(__name__)

# Where the reason of a failed start lies: in a crash of its process, in the model
# as onnxruntime loads and runs it, elsewhere while it ran (killed, too slow), or
# in a process that never got to run it.
_Cause = Literal["crashed", "model", "elsewhere", "unstarted"]

COREML_PROVIDER = "CoreMLExecutionProvider"
_MODEL_FORMAT = "MLProgram"
_COMPUTE_UNITS = "CPUAndGPU"

# A first start of the 3.0 model takes 10 s on an M1, a later one 2 s.
_START_TIMEOUT_S = 300
# The process of a start ends 0.05 s after its report on an M1. Until then it is
# left alone: a kill would meet it while CoreML closes.
_EXIT_GRACE_S = 10
# A waiter takes the lock over when its beat has stopped for the second span, so
# that one has to be many beats long.
_LOCK_HEARTBEAT_S = 5.0
_LOCK_STALE_AFTER_S = 120.0
# The 3.0 model takes 690 MiB here and 330 MiB in macOS's own cache.
_MIN_FREE_BYTES = 2 * 2**30
# For macOS's own cache where it lies on another volume than birdnet's data.
_MIN_FREE_CACHE_BYTES = 2**30
# One folder for each batch size and segment length in use. Beyond these, a model
# not used for a day goes.
_KEPT_MODELS = 3
_UNUSED_MODEL_S = 24 * 3600
# A folder handed out this recently may still be loading in another program.
_MAYBE_LOADING_S = 3600
# Starts in a row that may fail for a reason outside the folder, such as memory
# that ran out, before the folder is replaced after all.
_FAILURES_BEFORE_REPLACING = 2
# How long a model that did not start in a new folder is not tried again: every try
# can leave 330 MiB in macOS's cache, which birdnet cannot remove. An hour where
# the reason may have passed, such as memory that ran out.
_RETRY_AFTER_S: dict[_Cause, int] = {
  "crashed": 24 * 3600,
  "model": 24 * 3600,
  "elsewhere": 3600,
}
# How far ahead of this machine's clock a file server's may be.
_CLOCK_AHEAD_S = 24 * 3600
_STATE_NAME = "state.json"
_ENTRY_NAME = re.compile(r"[0-9a-f]{12}-b\d+-s\d+-[0-9a-f]{12}")

# Crashes of the process itself. SIGKILL and SIGTERM come from outside, the
# former when memory runs out, and a new folder does not help there.
_CRASH_SIGNALS = frozenset(
  int(getattr(signal, name))
  for name in ("SIGABRT", "SIGSEGV", "SIGBUS", "SIGTRAP", "SIGILL")
  if hasattr(signal, name)
)


_CPU_ADVICE = "Pass device='CPU' to run on the CPU."


class CoreMLError(RuntimeError):
  """The model cannot be run with CoreML."""


@dataclass(frozen=True)
class CoreMLModel:
  cache_dir: Path
  # The sizes the model started at; `cache_dir` holds it for these alone.
  batch_size: int
  samples: int
  # Steps of one inference by the provider that ran them. CoreML may run its
  # steps on the CPU, which onnxruntime does not report.
  coreml_steps: int
  other_steps: int


class StartReport(NamedTuple):
  coreml_steps: int = 0
  other_steps: int = 0
  # onnxruntime could not load or run the model with CoreML.
  model_error: str | None = None
  other_error: str | None = None


def coreml_provider_options(cache_dir: Path) -> dict[str, str]:
  return {
    "ModelFormat": _MODEL_FORMAT,
    "MLComputeUnits": _COMPUTE_UNITS,
    "ModelCacheDirectory": str(cache_dir),
  }


def open_session(
  model_path: Path,
  cache_dir: Path,
  batch_size: int,
  samples: int,
  profile_prefix: Path | None = None,
) -> Any:  # noqa: ANN401
  """The model's session on CoreML, with the sizes it leaves open fixed.

  CoreML fails to load the 3.0 model with open sizes. `start_once` and the workers
  open their sessions here, so a worker makes the start that worked; `start_once`
  has a profile written on top.
  """
  import onnxruntime as ort

  options = ort.SessionOptions()
  options.add_free_dimension_override_by_name("batch_size", batch_size)
  options.add_free_dimension_override_by_name("samples", samples)
  # Errors only: at every start onnxruntime warns that CoreML does not take
  # every node of the model.
  options.log_severity_level = 3
  if profile_prefix is not None:
    options.enable_profiling = True
    options.profile_file_prefix = str(profile_prefix)
  return ort.InferenceSession(
    str(model_path.absolute()),
    sess_options=options,
    providers=[COREML_PROVIDER, "CPUExecutionProvider"],
    provider_options=[coreml_provider_options(cache_dir), {}],
  )


def prepare(
  model_path: Path, batch_size: int, samples: int, root: Path | None = None
) -> CoreMLModel:
  """Make sure the model starts with CoreML and return the folder to load it with.

  Raises `CoreMLError` when it does not, in a new folder either.
  """
  start_method = resolve_start_method()
  # Before the lock: the process of an unguarded script would wait in here for the
  # lock that the caller holds.
  raise_if_importing_main(start_method)
  if start_method != "spawn":
    # A forked process that uses CoreML is ended by macOS once its parent, or the
    # fork server, has a second thread.
    raise CoreMLError(
      f"CoreML needs the 'spawn' start method, which is birdnet's default; the "
      f"method in use is '{start_method}'. {_CPU_ADVICE}"
    )
  if root is None:
    root = get_birdnet_app_data_folder() / "coreml-v1"
  try:
    model = _prepare(model_path, batch_size, samples, root)
  except (OSError, ImportError) as e:
    raise CoreMLError(
      f"Preparing {model_path.name} for CoreML failed: {type(e).__name__}: {e}. "
      f"{_CPU_ADVICE}"
    ) from e
  _LOGGER.info(
    f"CoreML runs {model.coreml_steps} of "
    f"{model.coreml_steps + model.other_steps} steps of {model_path.name}."
  )
  return model


def _prepare(
  model_path: Path, batch_size: int, samples: int, root: Path
) -> CoreMLModel:
  entry = root / _key(model_path, batch_size, samples)
  lock_dir = root / ".prepare.lock"
  with (
    directory_lock(
      lock_dir,
      "a model to be prepared for CoreML",
      stale_after_s=_LOCK_STALE_AFTER_S,
    ),
    lock_heartbeat(lock_dir, _LOCK_HEARTBEAT_S),
  ):
    entry.mkdir(parents=True, exist_ok=True)
    state = _read_state(entry)
    model = _start_recorded_folder(entry, state, model_path, batch_size, samples)
    if model is None:
      _raise_if_it_failed_lately(entry, state)
      # Before the record of a folder goes: without the room for a new one, a
      # folder that may be sound is all there is to start from.
      _raise_without_room_for_the_copy_of_macos(entry)
      _make_room(root, entry)
      model = _start_new_folder(entry, state, model_path, batch_size, samples)
    os.utime(model.cache_dir)
    os.utime(entry / _STATE_NAME)
    _remove_unused(root, entry)
  return model


class _StartFailed(Exception):
  """A start that failed, and where the reason lies."""

  def __init__(self, message: str, cause: _Cause) -> None:
    super().__init__(message)
    self.cause = cause


class _ModelError(Exception):
  """onnxruntime could not load or run the model with CoreML."""


@dataclass(frozen=True)
class _State:
  # The folder the model last started from.
  prepared: int | None = None
  # The highest number a folder was given.
  last: int | None = None
  # Starts of `prepared` in a row that failed for a reason outside the folder.
  failures: int = 0
  # When no new folder started, why, and for how long none is tried again.
  failed_at: float | None = None
  failed_message: str | None = None
  failed_hold_s: float | None = None


def _start_recorded_folder(
  entry: Path, state: _State, model_path: Path, batch_size: int, samples: int
) -> CoreMLModel | None:
  """The folder of an earlier call, or None if a new one is to be made."""
  number = state.prepared
  if number is None or not (entry / str(number)).is_dir():
    return None
  cache_dir = entry / str(number)
  try:
    model = _start(model_path, cache_dir, batch_size, samples)
  except _StartFailed as e:
    if e.cause == "unstarted":
      raise CoreMLError(f"{e} {_CPU_ADVICE}") from e
    if e.cause == "elsewhere":
      failures = state.failures + 1
      _write_state(entry, replace(state, failures=failures))
      if failures < _FAILURES_BEFORE_REPLACING:
        raise CoreMLError(f"{e} {_CPU_ADVICE}") from e
    _LOGGER.warning(
      f"The model prepared for CoreML in {cache_dir} does not start; preparing it "
      f"again in a new folder. {e}"
    )
    return None
  if state.failures:
    _write_state(entry, replace(state, failures=0))
  return model


def _raise_if_it_failed_lately(entry: Path, state: _State) -> None:
  if state.failed_at is None or state.failed_hold_s is None:
    return
  if _age_s(state.failed_at) >= state.failed_hold_s:
    return
  again = time.localtime(state.failed_at + state.failed_hold_s)
  raise CoreMLError(
    f"{state.failed_message} That was found in an earlier call and is tried again "
    f"after {time.strftime('%Y-%m-%d %H:%M', again)}, or once the folder {entry} "
    f"is deleted. {_CPU_ADVICE}"
  )


def _start_new_folder(
  entry: Path, state: _State, model_path: Path, batch_size: int, samples: int
) -> CoreMLModel:
  # No folder is on record while one is made, so a call that is killed leaves none.
  state = _State(last=state.last)
  failure: _StartFailed | None = None
  for _ in range(2):
    number = _next_folder_number(entry, state)
    state = replace(state, last=number)
    _write_state(entry, state)
    cache_dir = entry / str(number)
    cache_dir.mkdir()
    try:
      model = _start(model_path, cache_dir, batch_size, samples)
    except BaseException as e:
      shutil.rmtree(cache_dir, ignore_errors=True)
      if not isinstance(e, _StartFailed):
        raise
      failure = e
      if e.cause != "crashed":
        break
    else:
      _write_state(entry, replace(state, prepared=number))
      return model
  assert failure is not None
  hold_s = _RETRY_AFTER_S.get(failure.cause)
  if hold_s is not None:
    _write_state(
      entry,
      replace(
        state,
        failed_at=time.time(),
        failed_message=str(failure),
        failed_hold_s=hold_s,
      ),
    )
  raise CoreMLError(f"{failure} {_CPU_ADVICE}") from failure


def _start(
  model_path: Path, cache_dir: Path, batch_size: int, samples: int
) -> CoreMLModel:
  name = model_path.name
  try:
    report: StartReport = run_in_subprocess(
      start_and_report,
      (model_path, cache_dir, batch_size, samples),
      timeout_s=_START_TIMEOUT_S,
      exit_grace_s=_EXIT_GRACE_S,
    )
  except SubprocessDiedError as e:
    # No exit code yet: a process that crashed on a Mac ends only once its crash
    # report is written.
    if e.exitcode is None or -e.exitcode in _CRASH_SIGNALS:
      raise _StartFailed(
        f"{name} does not start with CoreML: the process starting it crashed with "
        f"exit code {e.exitcode}.",
        "crashed",
      ) from e
    if e.exitcode >= 0:
      # Not a signal, and the start reports its own errors: the process failed
      # before it, such as on a main script that cannot be imported again.
      raise _StartFailed(f"Starting {name} with CoreML failed: {e}", "unstarted") from e
    hint = " Memory may have run out." if e.exitcode == -9 else ""
    raise _StartFailed(
      f"Starting {name} with CoreML failed: {e}{hint}", "elsewhere"
    ) from e
  except SubprocessTimeout as e:
    raise _StartFailed(
      f"Starting {name} with CoreML took more than {_START_TIMEOUT_S} s.", "elsewhere"
    ) from e
  except Exception as e:
    raise _StartFailed(
      f"The process to start {name} with CoreML could not be run: {e}.", "unstarted"
    ) from e
  if report.other_error is not None:
    raise _StartFailed(
      f"Starting {name} with CoreML failed: {report.other_error}.", "elsewhere"
    )
  if report.model_error is not None:
    raise _StartFailed(
      f"{name} does not start with CoreML: {report.model_error}.", "model"
    )
  if report.coreml_steps == 0:
    raise _StartFailed(f"CoreML runs no step of {name}.", "model")
  return CoreMLModel(
    cache_dir, batch_size, samples, report.coreml_steps, report.other_steps
  )


def start_and_report(
  model_path: Path, cache_dir: Path, batch_size: int, samples: int
) -> StartReport:
  """`start_once` in a process of its own; its error, if any, is reported.

  Reported, so that an exception is one of running that process.
  """
  try:
    return StartReport(*start_once(model_path, cache_dir, batch_size, samples))
  except _ModelError as e:
    return StartReport(model_error=str(e))
  except Exception as e:
    return StartReport(other_error=f"{type(e).__name__}: {e}")


def start_once(
  model_path: Path, cache_dir: Path, batch_size: int, samples: int
) -> tuple[int, int]:
  """Load the model, run one batch, and count the steps CoreML and others ran."""
  import numpy as np

  with tempfile.TemporaryDirectory() as profile_dir:
    try:
      session = open_session(
        model_path, cache_dir, batch_size, samples, Path(profile_dir) / "profile"
      )
      model_input = session.get_inputs()[0]
      if model_input.shape != [batch_size, samples]:
        raise ValueError(
          f"The input of {model_path.name} has the shape {model_input.shape}, not "
          f"[{batch_size}, {samples}]"
        )
      batch = np.zeros((batch_size, samples), dtype=np.float32)
      session.run(None, {model_input.name: batch})
    except Exception as e:
      raise _ModelError(f"{type(e).__name__}: {e}") from e
    profile = Path(session.end_profiling())
    steps = _steps_by_provider(json.loads(profile.read_text(encoding="utf-8")))
  return steps[COREML_PROVIDER], steps.total() - steps[COREML_PROVIDER]


def _steps_by_provider(events: list[dict[str, Any]]) -> Counter[str]:
  return Counter(
    event["args"]["provider"]
    for event in events
    if event.get("cat") == "Node" and event.get("args", {}).get("provider")
  )


def _key(model_path: Path, batch_size: int, samples: int) -> str:
  """Everything the prepared files depend on.

  onnxruntime names its files after the model's path alone, so a folder made for
  one batch size is reused for another and then fails.
  """
  import onnxruntime as ort

  model = sha256_file(model_path)
  environment = json.dumps(
    [
      model,
      str(model_path.absolute()),
      ort.__version__,
      platform.version(),
      platform.machine(),
      _MODEL_FORMAT,
      _COMPUTE_UNITS,
    ]
  )
  digest = hashlib.sha256(environment.encode()).hexdigest()
  return f"{model[:12]}-b{batch_size}-s{samples}-{digest[:12]}"


def _read_state(entry: Path) -> _State:
  try:
    stored = json.loads((entry / _STATE_NAME).read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return _State()
  if not isinstance(stored, dict):
    return _State()

  def whole(name: str) -> int | None:
    value = stored.get(name)
    return value if type(value) is int else None

  failed_at, message = stored.get("failed_at"), stored.get("failed_message")
  hold_s = stored.get("failed_hold_s")
  if (
    type(failed_at) not in (int, float)
    or type(hold_s) not in (int, float)
    or not isinstance(message, str)
  ):
    failed_at = message = hold_s = None
  return _State(
    whole("prepared"),
    whole("last"),
    whole("failures") or 0,
    failed_at,
    message,
    hold_s,
  )


def _write_state(entry: Path, state: _State) -> None:
  write_text_atomic(entry / _STATE_NAME, json.dumps(asdict(state)))


def _next_folder_number(entry: Path, state: _State) -> int:
  """A number no folder had: what macOS tells its copies apart by is not known."""
  used = [int(p.name) for p in _folders(entry)]
  if state.last is not None:
    used.append(state.last)
  return max(used, default=-1) + 1


def _free_bytes(path: Path) -> int:
  return shutil.disk_usage(path).free


def _bytes_of(path: Path) -> int:
  total = 0
  for file in path.rglob("*"):
    with suppress(OSError):
      total += file.lstat().st_size
  return total


def _age_s(timestamp: float) -> float:
  """Seconds since `timestamp`, which may come from a file server's clock.

  A time up to a day ahead counts as now. One further ahead counts as long ago, so
  that a clock that was set back keeps nothing for good.
  """
  age = time.time() - timestamp
  if age >= 0:
    return age
  return 0.0 if age > -_CLOCK_AHEAD_S else float("inf")


def _seconds_since_use(path: Path) -> float:
  try:
    return _age_s(path.stat().st_mtime)
  except OSError:
    return float("inf")


def _entries(root: Path) -> list[Path]:
  """The folders `_key` named: nothing else in `root` is birdnet's to remove."""
  return [p for p in root.iterdir() if p.is_dir() and _ENTRY_NAME.fullmatch(p.name)]


def _folders(entry: Path) -> list[Path]:
  return [p for p in entry.iterdir() if p.name.isdecimal()]


def _macos_cache_dir() -> Path:
  """Where macOS keeps its own copy of a converted model, whatever `root` is."""
  return Path.home() / "Library" / "Caches"


def _on_one_volume(one: Path, other: Path) -> bool:
  return one.stat().st_dev == other.stat().st_dev


def _raise_without_room_for_the_copy_of_macos(entry: Path) -> None:
  """`_make_room` keeps room for that copy only on the volume of `entry`."""
  caches = _macos_cache_dir()
  if not caches.is_dir() or _on_one_volume(caches, entry):
    return
  free = _free_bytes(caches)
  if free < _MIN_FREE_CACHE_BYTES:
    raise CoreMLError(
      f"Preparing the model for CoreML needs {_MIN_FREE_CACHE_BYTES // 2**20} MiB "
      f"of free disk space at {caches}, where macOS keeps a copy of its own; "
      f"{free // 2**20} MiB are left. {_CPU_ADVICE}"
    )


def _make_room(root: Path, entry: Path) -> None:
  """Free the space a new folder needs from what birdnet can make again.

  Nothing is removed unless that frees enough. The folders of `entry` go first:
  another program may still be loading one of them, but none is of use here.
  """
  free = _free_bytes(entry)
  if free >= _MIN_FREE_BYTES:
    return
  others = [p for p in _entries(root) if p != entry]
  unused = [p for p in others if _model_unused_s(p) >= _MAYBE_LOADING_S]
  removable = [*_folders(entry), *sorted(unused, key=_model_unused_s, reverse=True)]
  if free + sum(_bytes_of(p) for p in removable) >= _MIN_FREE_BYTES:
    for path in removable:
      shutil.rmtree(path, ignore_errors=True)
      free = _free_bytes(entry)
      if free >= _MIN_FREE_BYTES:
        return
  raise CoreMLError(
    f"Preparing the model for CoreML needs {_MIN_FREE_BYTES // 2**20} MiB of "
    f"free disk space, {free // 2**20} MiB are left at {entry}. Free some space "
    "(macOS keeps copies of earlier models in ~/Library/Caches, in folders named "
    f"com.apple.e5rt.e5bundlecache). {_CPU_ADVICE}"
  )


def _model_unused_s(entry: Path) -> float:
  return _seconds_since_use(entry / _STATE_NAME)


def _remove_unused(root: Path, current: Path) -> None:
  for entry in _entries(root):
    prepared = _read_state(entry).prepared
    for folder in _folders(entry):
      if (
        int(folder.name) != prepared and _seconds_since_use(folder) >= _MAYBE_LOADING_S
      ):
        shutil.rmtree(folder, ignore_errors=True)
  others = sorted((p for p in _entries(root) if p != current), key=_model_unused_s)
  for entry in others[_KEPT_MODELS - 1 :]:
    if _model_unused_s(entry) >= _UNUSED_MODEL_S:
      shutil.rmtree(entry, ignore_errors=True)
