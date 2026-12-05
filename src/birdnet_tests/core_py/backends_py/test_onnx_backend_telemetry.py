"""When the onnx backend stops ONNX Runtime's telemetry events.

Any trace session that enables them switches them back on, at any time, so the
backend stops them right before each run of its session and right before the
session closes: at unload(), and when the backend is freed without it, as a
worker's is when its process ends. Pinned on stand-ins for ONNX Runtime.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxBackendFP32V3_0
from birdnet.core import backends

pytestmark = pytest.mark.no_tf


class _Session:
  def __init__(self, calls: list[str]) -> None:
    self._calls = calls

  def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list:
    self._calls.append("run")
    [batch] = feed.values()
    return [batch[:, :2]]

  def get_inputs(self) -> list[SimpleNamespace]:
    return [SimpleNamespace(name="input")]

  def get_outputs(self) -> list[SimpleNamespace]:
    return [
      SimpleNamespace(name="predictions", shape=["batch_size", 2]),
      SimpleNamespace(name="embeddings", shape=["batch_size", 2]),
    ]

  def __del__(self) -> None:
    self._calls.append("close")


def _loaded(
  monkeypatch: pytest.MonkeyPatch,
  calls: list[str],
  cpu_threads: int | None = None,
  variable: str = "1",
) -> AcousticOnnxBackendFP32V3_0:
  onnxruntime = SimpleNamespace(disable_telemetry_events=lambda: calls.append("off"))
  monkeypatch.setattr(backends, "import_onnxruntime", lambda: onnxruntime)
  monkeypatch.setattr(backends, "load_onnx_model", lambda *_args: _Session(calls))
  monkeypatch.setenv("ORT_DISABLE_TELEMETRY", variable)
  backend = AcousticOnnxBackendFP32V3_0(
    model_path=Path("does-not-exist.onnx"),
    device_name="CPU",
    half_precision=False,
    cpu_threads=cpu_threads,
  )
  backend.load()
  return backend


def test_every_run_comes_right_after_the_switch(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  calls: list[str] = []
  backend = _loaded(monkeypatch, calls, cpu_threads=1)

  backend.predict(np.zeros((3, 4), dtype=np.float32))

  assert calls == ["off", "run"] * 3


def test_unload_closes_the_session_right_after_the_switch(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  calls: list[str] = []
  backend = _loaded(monkeypatch, calls)

  backend.unload()

  assert calls == ["off", "close"]


def test_a_backend_freed_without_unload_closes_its_session_right_after_the_switch(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  calls: list[str] = []
  backend = _loaded(monkeypatch, calls)

  del backend

  assert calls == ["off", "close"]


def test_a_no_in_the_variable_at_load_keeps_the_events(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  calls: list[str] = []
  backend = _loaded(monkeypatch, calls, variable="0")

  backend.predict(np.zeros((1, 4), dtype=np.float32))
  backend.unload()

  assert calls == ["run", "close"]
