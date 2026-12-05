"""What ONNX Runtime writes to Windows' event tracing while the onnx backend works.

Its Windows build writes telemetry events for the system's diagnostic data there,
whatever ORT_DISABLE_TELEMETRY says, and every trace session that enables them
switches them back on. A private trace session in this process records them
without administrator rights.
"""

from __future__ import annotations

import atexit
import ctypes
import multiprocessing as mp
import os
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxBackendFP32V3_0
from birdnet.core.backends import import_onnxruntime
from birdnet_tests.helper import ensure_onnxruntime_or_skip

pytestmark = [
  pytest.mark.no_tf,
  pytest.mark.skipif(sys.platform != "win32", reason="Windows' event tracing"),
]

_PROVIDER = uuid.UUID("3a26b1ff-7484-7484-7484-15261f42614d")
_EVENT_NAMESPACE = {"e": "http://schemas.microsoft.com/win/2004/08/events/event"}
_CHILD_TIMEOUT_S = 120


class _TraceProperties(ctypes.Structure):
  """EVENT_TRACE_PROPERTIES, with its WNODE_HEADER inlined."""

  _fields_ = [
    ("wnode_buffer_size", ctypes.c_ulong),
    ("wnode_provider_id", ctypes.c_ulong),
    ("wnode_historical_context", ctypes.c_uint64),
    ("wnode_timestamp", ctypes.c_int64),
    ("wnode_guid", ctypes.c_ubyte * 16),
    ("wnode_client_context", ctypes.c_ulong),
    ("wnode_flags", ctypes.c_ulong),
    ("buffer_size", ctypes.c_ulong),
    ("minimum_buffers", ctypes.c_ulong),
    ("maximum_buffers", ctypes.c_ulong),
    ("maximum_file_size", ctypes.c_ulong),
    ("log_file_mode", ctypes.c_ulong),
    ("flush_timer", ctypes.c_ulong),
    ("enable_flags", ctypes.c_ulong),
    ("age_limit", ctypes.c_long),
    ("number_of_buffers", ctypes.c_ulong),
    ("free_buffers", ctypes.c_ulong),
    ("events_lost", ctypes.c_ulong),
    ("buffers_written", ctypes.c_ulong),
    ("log_buffers_lost", ctypes.c_ulong),
    ("real_time_buffers_lost", ctypes.c_ulong),
    ("logger_thread_id", ctypes.c_void_p),
    ("log_file_name_offset", ctypes.c_ulong),
    ("logger_name_offset", ctypes.c_ulong),
  ]


# A sequential file, written by a private session of this process.
_PRIVATE_FILE_SESSION = 0x1 | 0x800 | 0x20000
_TRACED_GUID = 0x20000
_CONTROL_STOP = 1
_ENABLE_PROVIDER = 1
_VERBOSE = 5


def _start_trace(etl: Path) -> tuple[Callable[[], None], Callable[[], None]]:
  """Records ONNX Runtime's events of this process into `etl` from now on.

  Returns a function that enables the events again, as any other trace session may
  at any time, and one that stops the recording. Windows stops it when the process
  ends, too.
  """
  advapi32 = ctypes.WinDLL("advapi32")
  advapi32.StartTraceW.argtypes = [
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_wchar_p,
    ctypes.c_void_p,
  ]
  advapi32.EnableTraceEx2.argtypes = [
    ctypes.c_uint64,
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.c_ubyte,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_ulong,
    ctypes.c_void_p,
  ]
  advapi32.ControlTraceW.argtypes = [
    ctypes.c_uint64,
    ctypes.c_wchar_p,
    ctypes.c_void_p,
    ctypes.c_ulong,
  ]
  name = f"birdnet-tests-onnxruntime-{os.getpid()}"
  path = str(etl.absolute())
  provider = (ctypes.c_ubyte * 16).from_buffer_copy(_PROVIDER.bytes_le)

  def properties() -> ctypes.Array[ctypes.c_char]:
    name_bytes, path_bytes = 2 * (len(name) + 1), 2 * (len(path) + 1)
    buffer = ctypes.create_string_buffer(
      ctypes.sizeof(_TraceProperties) + name_bytes + path_bytes
    )
    fields = _TraceProperties.from_buffer(buffer)
    fields.wnode_buffer_size = len(buffer)
    fields.wnode_flags = _TRACED_GUID
    fields.wnode_client_context = 1
    fields.wnode_guid = provider
    fields.log_file_mode = _PRIVATE_FILE_SESSION
    fields.logger_name_offset = ctypes.sizeof(_TraceProperties)
    fields.log_file_name_offset = fields.logger_name_offset + name_bytes
    encoded = path.encode("utf-16-le")
    ctypes.memmove(
      ctypes.addressof(buffer) + fields.log_file_name_offset, encoded, len(encoded)
    )
    return buffer

  # Every change of the keywords reaches the provider as a new enable notice.
  keywords = [0xFFFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF]

  def enable() -> None:
    keywords.reverse()
    assert (
      advapi32.EnableTraceEx2(
        handle, provider, _ENABLE_PROVIDER, _VERBOSE, keywords[0], 0, 0, None
      )
      == 0
    )

  def stop() -> None:
    assert advapi32.ControlTraceW(handle.value, name, properties(), _CONTROL_STOP) == 0

  handle = ctypes.c_uint64()
  assert advapi32.StartTraceW(ctypes.byref(handle), name, properties()) == 0
  try:
    enable()
  except BaseException:
    stop()
    raise
  return enable, stop


def _events_in(etl: Path) -> list[str]:
  """The names of the ONNX Runtime events a recording holds."""
  xml = etl.with_suffix(".xml")
  subprocess.run(
    ["tracerpt", str(etl), "-o", str(xml), "-of", "XML", "-y"],
    check=True,
    capture_output=True,
  )
  return [
    event.findtext("e:RenderingInfo/e:Task", "", _EVENT_NAMESPACE)
    for event in ET.parse(xml).getroot().findall("e:Event", _EVENT_NAMESPACE)
    if (source := event.find("e:System/e:Provider", _EVENT_NAMESPACE)) is not None
    and source.get("Guid", "").strip("{}") == str(_PROVIDER)
  ]


@contextmanager
def _onnxruntime_events(etl: Path) -> Iterator[tuple[list[str], Callable[[], None]]]:
  """The names of the events ONNX Runtime writes while the block runs.

  Yields the list, filled when the block ends, and the function that enables the
  events again.
  """
  enable, stop = _start_trace(etl)
  events: list[str] = []
  try:
    yield events, enable
  finally:
    stop()
  events += _events_in(etl)


def test_onnx_backend_writes_no_telemetry_although_tracing_switches_it_back_on(
  tmp_path: Path,
) -> None:
  ensure_onnxruntime_or_skip()
  import onnxruntime as ort
  from onnxruntime.datasets import get_example

  model = Path(get_example("sigmoid.onnx"))
  backend = AcousticOnnxBackendFP32V3_0(model, "CPU", False)

  with _onnxruntime_events(tmp_path / "backend.etl") as (written, enable):
    backend.load()
    enable()
    backend.predict(np.zeros((3, 4, 5), dtype=np.float32))
    enable()
    backend.unload()

  with _onnxruntime_events(tmp_path / "plain.etl") as (written_unswitched, _):
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    del session

  assert written == []
  assert "SessionCreation" in written_unswitched


class _KeepsASessionUntilItsProcessEnds:
  """A spawned process's target that opens a session, runs it and keeps it.

  The process object keeps the target, so the session closes while the interpreter
  shuts down, as an acoustic worker's does. The events are enabled right before.
  """

  def __init__(self, model: Path, etl: Path, through_the_backend: bool) -> None:
    self._model = model
    self._etl = etl
    self._through_the_backend = through_the_backend
    self._kept: object = None

  def __call__(self) -> None:
    ort = import_onnxruntime()
    enable, _stop = _start_trace(self._etl)
    batch = np.zeros((3, 4, 5), dtype=np.float32)
    if self._through_the_backend:
      backend = AcousticOnnxBackendFP32V3_0(self._model, "CPU", False)
      backend.load()
      backend.predict(batch)
      self._kept = backend
    else:
      ort.disable_telemetry_events()
      session = ort.InferenceSession(
        str(self._model), providers=["CPUExecutionProvider"]
      )
      session.run(None, {session.get_inputs()[0].name: batch})
      self._kept = session
    atexit.register(enable)


def _events_of_a_process_ending_with_a_session(
  model: Path, etl: Path, through_the_backend: bool
) -> list[str]:
  process = mp.get_context("spawn").Process(
    target=_KeepsASessionUntilItsProcessEnds(model, etl, through_the_backend),
    daemon=True,
  )
  process.start()
  process.join(_CHILD_TIMEOUT_S)
  if process.is_alive():
    process.kill()
    process.join()
  assert process.exitcode == 0
  return _events_in(etl)


def test_a_session_closed_as_its_worker_ends_writes_no_telemetry(
  tmp_path: Path,
) -> None:
  ensure_onnxruntime_or_skip()
  from onnxruntime.datasets import get_example

  model = Path(get_example("sigmoid.onnx"))
  if not _events_of_a_process_ending_with_a_session(
    model, tmp_path / "plain.etl", through_the_backend=False
  ):
    pytest.skip("this ONNX Runtime writes no events when a session closes")

  assert (
    _events_of_a_process_ending_with_a_session(
      model, tmp_path / "backend.etl", through_the_backend=True
    )
    == []
  )
