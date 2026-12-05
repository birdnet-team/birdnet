"""ONNX Runtime's telemetry events are stopped unless ORT_DISABLE_TELEMETRY says no.

An explicit "no" keeps ONNX Runtime's uploader on outside Windows, so it keeps the
events of the Windows build on too. Any other value stops them, an unknown one too.
"""

from collections.abc import Callable
from types import SimpleNamespace

import pytest

from birdnet.core import backends

pytestmark = pytest.mark.no_tf

_ENTRY_POINTS: dict[str, Callable[[], None]] = {
  "switch": lambda: backends.onnxruntime_telemetry_switch()(),
  "switch_off": lambda: backends.switch_off_onnxruntime_telemetry(),
}


def _stops(
  monkeypatch: pytest.MonkeyPatch, call: Callable[[], None], value: str | None
) -> bool:
  stopped: list[bool] = []
  onnxruntime = SimpleNamespace(disable_telemetry_events=lambda: stopped.append(True))
  monkeypatch.setattr(backends, "import_onnxruntime", lambda: onnxruntime)
  if value is None:
    monkeypatch.delenv("ORT_DISABLE_TELEMETRY", raising=False)
  else:
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", value)

  call()

  return stopped == [True]


@pytest.mark.parametrize("call", _ENTRY_POINTS.values(), ids=list(_ENTRY_POINTS))
@pytest.mark.parametrize("value", [None, "1", "true", "yes", "2"])
def test_the_events_are_stopped_unless_the_variable_says_no(
  monkeypatch: pytest.MonkeyPatch, call: Callable[[], None], value: str | None
) -> None:
  assert _stops(monkeypatch, call, value)


@pytest.mark.parametrize("call", _ENTRY_POINTS.values(), ids=list(_ENTRY_POINTS))
@pytest.mark.parametrize("value", ["0", "false", "FALSE", " no ", "off"])
def test_a_no_in_the_variable_keeps_the_events(
  monkeypatch: pytest.MonkeyPatch, call: Callable[[], None], value: str
) -> None:
  assert not _stops(monkeypatch, call, value)
