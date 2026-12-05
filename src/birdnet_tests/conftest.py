import faulthandler
import logging
import os
import time
from multiprocessing import set_start_method
from pathlib import Path
from typing import IO

import pytest

from birdnet.core.backends import tf_installed
from birdnet.globals import ENV_VAR_OFFLINE
from birdnet.utils.logging_utils import get_package_logger

# Tests import onnxruntime themselves, ahead of the library's `import_onnxruntime`.
if not os.environ.get("ORT_DISABLE_TELEMETRY", "").strip():
  os.environ["ORT_DISABLE_TELEMETRY"] = "1"

# The v3.0 models are ~520 MiB and Zenodo serves them at roughly 2 MiB/s, so a single
# download takes ~5-6 min. That sat right on the old global 300s timeout, which cut
# the downloads off just short of completion instead of letting them finish.
LOAD_MODEL_TIMEOUT_S = 1800

# --- GIL-immune hang watchdog -------------------------------------------------
# pytest-timeout's thread method needs the GIL to dump stacks and kill the
# process, so a test that wedges native code while a thread holds the GIL (seen
# with fork-after-TensorFlow and a TF 2.20 eager-execution deadlock) survives it
# and burns the whole CI job budget in silence. faulthandler's watchdog is
# implemented in C: it dumps every thread's Python stack and hard-exits without
# ever taking the GIL. Armed per test at the test's own timeout plus a margin,
# so pytest-timeout always gets the first (friendlier) shot; between tests a
# long idle deadline covers wedges outside any test.
#
# The watchdog runs in every process: xdist workers, single-process runs AND
# the xdist controller. The controller matters: a worker that dies from a hard
# native crash (observed with a fork-lane worker on macOS: instant death, no
# Python traceback) can leave the controller waiting on the dead node forever
# with zero output. The controller re-arms on the logstart/logfinish events the
# workers forward, so when those stop it dumps its own stacks and exits instead
# of burning the job budget -- at the idle deadline when nothing is running, or
# at the last in-flight test's own deadline when the events stop mid-test. That
# second case is up to LOAD_MODEL_TIMEOUT_S because the controller cannot see a
# nodeid's real timeout (only workers collect), and is the price of not killing
# a healthy worker that is quietly downloading. Per-test deadlines come from a
# nodeid -> timeout map built at collection, because the logstart hook only
# receives the nodeid. faulthandler.enable() additionally catches hard crashes
# (SIGSEGV/SIGABRT/SIGBUS) with a stack in the same dump file.
#
# Opt-in via BIRDNET_TEST_WATCHDOG_DIR (set in CI, where the dump files are
# uploaded as artifacts on failure) because a hard kill would be hostile to
# local debugging sessions.
ENV_VAR_WATCHDOG_DIR = "BIRDNET_TEST_WATCHDOG_DIR"
WATCHDOG_MARGIN_S = 60
WATCHDOG_IDLE_S = 900

_watchdog_file: IO[str] | None = None
_watchdog_test_timeouts: dict[str, float] = {}
# Tests currently between logstart and logfinish, mapped to the absolute
# (time.monotonic) instant each is due.
_watchdog_in_flight: dict[str, float] = {}
# Deadline used when a nodeid is missing from the map. Under xdist only the
# workers collect, so the controller's map is always empty and every logstart
# falls back to this value. It must therefore cover the longest legitimate
# test (a cold-cache load_model download, up to LOAD_MODEL_TIMEOUT_S), or the
# controller would kill a healthy run whose workers are all quietly
# downloading. pytest_configure lowers it to WATCHDOG_IDLE_S in processes
# that collect themselves (workers, -n 0 runs), where the map hit is the
# normal case and a miss means something is off.
_watchdog_fallback_s: float = LOAD_MODEL_TIMEOUT_S


def _watchdog_arm(seconds: float) -> None:
  if _watchdog_file is not None:
    faulthandler.dump_traceback_later(seconds, exit=True, file=_watchdog_file)


@pytest.fixture(autouse=True)
def _default_spawn_start_method() -> None:
  # The library resolves its own safe start method (see
  # birdnet.core.start_method.resolve_start_method): "spawn" unless the
  # application explicitly chose otherwise. This fixture resets the global to
  # "spawn" before each test for isolation: a start-method test that calls
  # set_start_method("fork"/"forkserver") would otherwise leak its choice into
  # the next test sharing the same xdist worker -- and because the resolver
  # honors an explicitly fixed global, a leaked "fork" would silently switch
  # every later pipeline test onto the deadlock-prone fork path. Tests that
  # need another method still override this via use_fork_or_skip() etc.; the
  # resolver's unset-global fallback is covered by unit tests
  # (core_py/test_start_method.py) since the global cannot be un-fixed here.
  set_start_method("spawn", force=True)


def _effective_test_timeout(item: pytest.Item) -> float:
  marker = item.get_closest_marker("timeout")
  if marker is not None and marker.args:
    return float(marker.args[0])
  return float(item.config.getini("timeout") or WATCHDOG_IDLE_S)


def _runs_without_tensorflow(item: pytest.Item) -> bool:
  # TensorFlow is an optional dependency, and most of the suite needs it. Without
  # it only the declared TensorFlow-free surface runs: `no_tf`, plus the litert
  # lane except the tests marked `tf`. Everything else is skipped, not failed.
  if item.get_closest_marker("tf") is not None:
    return False
  return (
    item.get_closest_marker("no_tf") is not None
    or item.get_closest_marker("litert") is not None
  )


# Marker names of every collected test, the ones -m deselects included:
# test_tox_lanes_partition_the_markers.py checks that each of them has a lane.
collected_markers: dict[str, frozenset[str]] = {}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
  tf_available = tf_installed()
  skip_needs_tf = pytest.mark.skip(
    reason="outside the TensorFlow-free test surface (no_tf/litert) and TensorFlow "
    "is not installed (pip install birdnet[tf])"
  )
  for item in items:
    collected_markers[item.nodeid] = frozenset(m.name for m in item.iter_markers())
    if item.get_closest_marker("load_model") is not None:
      item.add_marker(pytest.mark.timeout(LOAD_MODEL_TIMEOUT_S))
    if not tf_available and not _runs_without_tensorflow(item):
      item.add_marker(skip_needs_tf)
    # Collection runs in workers and controller alike, so both can look up the
    # per-test deadline from the nodeid the logstart hook hands them.
    _watchdog_test_timeouts[item.nodeid] = _effective_test_timeout(item)


def _watchdog_deadline(in_flight: dict[str, float], now: float) -> float:
  """Seconds until the last running test is due, or the idle deadline if none is.

  Deadlines are absolute because `_watchdog_arm` schedules relative to the moment
  it is called: re-arming with a duration would let every event from another
  worker push a running test's deadline further out, so a wedged one would never
  be caught while its siblings keep reporting.
  """
  if not in_flight:
    return WATCHDOG_IDLE_S
  return max(0.0, max(in_flight.values()) - now) + WATCHDOG_MARGIN_S


def pytest_runtest_logstart(nodeid: str, location: tuple) -> None:
  if _watchdog_file is not None:
    _watchdog_file.write(f"===== STARTING: {nodeid} =====\n")
    _watchdog_file.flush()
  now = time.monotonic()
  timeout = _watchdog_test_timeouts.get(nodeid, _watchdog_fallback_s)
  _watchdog_in_flight[nodeid] = now + timeout
  _watchdog_arm(_watchdog_deadline(_watchdog_in_flight, now))


def pytest_runtest_logfinish(nodeid: str, location: tuple) -> None:
  # The controller sees the events of every worker, and xdist runs tests
  # concurrently, so finishing one test must not drop the deadline back to the
  # idle one while another worker is still inside a long load_model download.
  _watchdog_in_flight.pop(nodeid, None)
  _watchdog_arm(_watchdog_deadline(_watchdog_in_flight, time.monotonic()))


# optionalhook: the hookspec belongs to pytest-xdist; without it installed,
# pytest would otherwise reject the whole conftest at startup.
@pytest.hookimpl(optionalhook=True)
def pytest_handlecrashitem(
  crashitem: str, report: pytest.TestReport, sched: object
) -> None:
  # A worker killed mid-test (pytest-timeout, the worker's own watchdog, a
  # native crash or the OOM killer) is reported to the controller through this
  # hook alone -- no logfinish follows it. Without this the entry would stay in
  # flight forever, and once its deadline passed every later arm would collapse
  # to the bare margin while the session is still shutting down.
  _watchdog_in_flight.pop(crashitem, None)
  _watchdog_arm(_watchdog_deadline(_watchdog_in_flight, time.monotonic()))


def pytest_unconfigure() -> None:
  global _watchdog_file
  if _watchdog_file is not None:
    faulthandler.cancel_dump_traceback_later()
    _watchdog_file.close()
    _watchdog_file = None


def pytest_configure(config: pytest.Config) -> None:
  global _watchdog_file, _watchdog_fallback_s
  is_worker = hasattr(config, "workerinput")
  is_xdist_controller = not is_worker and bool(config.getoption("numprocesses", None))
  if not is_xdist_controller:
    _watchdog_fallback_s = WATCHDOG_IDLE_S
  watchdog_dir = os.environ.get(ENV_VAR_WATCHDOG_DIR)
  if watchdog_dir:
    dump_dir = Path(watchdog_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)
    role = "worker" if is_worker else "main"
    _watchdog_file = open(  # noqa: SIM115 (closed in pytest_unconfigure)
      dump_dir / f"watchdog_{role}_{os.getpid()}.txt", "w", encoding="utf-8"
    )
    # Also catch hard crashes (SIGSEGV/SIGABRT/SIGBUS) with a stack dump;
    # dump_traceback_later alone only covers hangs.
    faulthandler.enable(file=_watchdog_file)
    _watchdog_arm(WATCHDOG_IDLE_S)

  loggers = {"tensorflow", "absl", "urllib3"}
  for l_name in loggers:
    logger = logging.getLogger(l_name)
    logger.disabled = True
    logger.propagate = False

  main_logger = logging.getLogger()
  main_logger.setLevel(logging.DEBUG)
  main_logger.manager.disable = logging.NOTSET
  console = logging.StreamHandler()
  console.setLevel(logging.DEBUG)
  main_logger.addHandler(console)

  root = get_package_logger()
  root.setLevel(logging.DEBUG)


_OFFLINE_BEFORE = pytest.StashKey[str | None]()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
  """Only a test marked ``load_model`` may download.

  An environment variable rather than a fixture: set before any fixture of any
  scope, and inherited by the children and subprocesses a test starts. A test
  that needs a download carries ``load_model``; a test of the downloader itself
  takes ``allow_downloads``.
  """
  if item.get_closest_marker("load_model") is not None:
    return
  item.stash[_OFFLINE_BEFORE] = os.environ.get(ENV_VAR_OFFLINE)
  os.environ[ENV_VAR_OFFLINE] = "1"


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
  if _OFFLINE_BEFORE not in item.stash:
    return
  before = item.stash[_OFFLINE_BEFORE]
  if before is None:
    os.environ.pop(ENV_VAR_OFFLINE, None)
  else:
    os.environ[ENV_VAR_OFFLINE] = before


@pytest.fixture
def allow_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
  """For tests that drive the real transport against a fake or local server."""
  monkeypatch.delenv(ENV_VAR_OFFLINE, raising=False)


@pytest.fixture
def deterministic_tf_ops(monkeypatch: pytest.MonkeyPatch) -> None:
  """For tests that compare two GPU sessions, whose workers are two processes.

  cuDNN (V2.4 pb) and XLA (Perch v2, on TensorFlow 2.21) autotune once per
  process, so two GPU workers can differ by round-off: measured 5e-6 on V2.4
  scores, 3e-4 on Perch embeddings and 4e-3 on Perch logits (RTX 3080 Ti).
  TF_DETERMINISTIC_OPS pins the choice; the spawned workers inherit it.
  """
  monkeypatch.setenv("TF_DETERMINISTIC_OPS", "1")


@pytest.fixture
def tensor_float_32_off(monkeypatch: pytest.MonkeyPatch) -> None:
  """For tests that hold a GPU result against a CPU one.

  On NVIDIA GPUs since Ampere, TensorFlow, ONNX Runtime and PyTorch compute
  fp32 convolutions in TensorFloat-32 by default, with inputs rounded to a
  10-bit mantissa. Measured on the V3.0 model (RTX 3080 Ti): up to 4e-3 on
  scores and 1e-2 on embeddings off the CPU result. NVIDIA_TF32_OVERRIDE=0
  switches it off in cuDNN and cuBLAS; the spawned workers inherit it. The pb
  model keeps a rest in a matrix product that XLA compiles itself: 3e-5 on
  scores, against 5e-6 for everything else.
  """
  monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
