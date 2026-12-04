"""An onnx worker on a Mac's GPU opens its session as the model was prepared.

CoreML is faked, so these run on every platform.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from birdnet.core import backends, coreml
from birdnet.core.backends import load_onnx_model
from birdnet.core.coreml import COREML_PROVIDER, CoreMLModel
from birdnet_tests.helper import ensure_onnxruntime_or_skip

pytestmark = pytest.mark.no_tf


class _Session:
  def __init__(self, providers: list[str]) -> None:
    self._providers = providers

  def get_providers(self) -> list[str]:
    return self._providers


@pytest.fixture
def model() -> Path:
  ensure_onnxruntime_or_skip()
  from onnxruntime.datasets import get_example

  return Path(get_example("sigmoid.onnx"))


@pytest.fixture
def prepared(tmp_path: Path) -> CoreMLModel:
  return CoreMLModel(tmp_path / "cache", 8, 96_000, 6, 10)


def _open_with(
  monkeypatch: pytest.MonkeyPatch, outcome: _Session | Exception
) -> list[tuple]:
  calls: list[tuple] = []

  def open_session(*args: object) -> _Session:
    calls.append(args)
    if isinstance(outcome, Exception):
      raise outcome
    return outcome

  monkeypatch.setattr(coreml, "open_session", open_session)
  return calls


@pytest.mark.parametrize("device", ["GPU", "GPU:0"])
def test_the_session_is_opened_with_what_was_prepared(
  monkeypatch: pytest.MonkeyPatch, model: Path, prepared: CoreMLModel, device: str
) -> None:
  opened = _Session([COREML_PROVIDER, "CPUExecutionProvider"])
  calls = _open_with(monkeypatch, opened)

  assert load_onnx_model(model, device, coreml=prepared) is opened
  assert calls == [(model, prepared.cache_dir, 8, 96_000)]


def test_a_cpu_worker_of_the_same_session_does_not_use_coreml(
  monkeypatch: pytest.MonkeyPatch, model: Path, prepared: CoreMLModel
) -> None:
  calls = _open_with(monkeypatch, RuntimeError("not for the CPU"))

  session = load_onnx_model(model, "CPU", coreml=prepared)

  assert session.get_providers() == ["CPUExecutionProvider"]
  assert calls == []


@pytest.mark.parametrize("providers", [["CPUExecutionProvider"], []])
def test_a_session_that_onnxruntime_built_without_coreml_is_an_error(
  monkeypatch: pytest.MonkeyPatch,
  model: Path,
  prepared: CoreMLModel,
  providers: list[str],
) -> None:
  _open_with(monkeypatch, _Session(providers))

  with pytest.raises(ValueError) as raised:
    load_onnx_model(model, "GPU", coreml=prepared)

  message = str(raised.value)
  assert f"could not create '{COREML_PROVIDER}'" in message, message
  assert "device='CPU'" in message, message


def test_an_error_of_opening_names_coreml_and_the_cpu(
  monkeypatch: pytest.MonkeyPatch, model: Path, prepared: CoreMLModel
) -> None:
  _open_with(monkeypatch, RuntimeError("no such operator"))

  with pytest.raises(ValueError) as raised:
    load_onnx_model(model, "GPU", coreml=prepared)

  message = str(raised.value)
  assert "with CoreML: RuntimeError: no such operator." in message, message
  assert "device='CPU'" in message, message
  assert "valid ONNX model" not in message, message


@pytest.mark.parametrize("machine", ["arm64", "x86_64"])
def test_a_macs_gpu_without_a_prepared_model_is_an_error_that_names_what_runs(
  monkeypatch: pytest.MonkeyPatch, model: Path, machine: str
) -> None:
  """The geo models and every caller that did not prepare the model."""
  import onnxruntime

  calls = _open_with(monkeypatch, RuntimeError("never prepared"))
  monkeypatch.setattr(backends, "mac_machine", lambda: machine)
  monkeypatch.setattr(
    onnxruntime,
    "get_available_providers",
    lambda: [COREML_PROVIDER, "CPUExecutionProvider"],
  )

  with pytest.raises(ValueError) as raised:
    load_onnx_model(model, "GPU")

  message = str(raised.value)
  assert message.startswith("No ONNX Runtime GPU execution provider for this model")
  assert "acoustic 3.0 model in 'fp32'" in message, message
  assert "CoreML" in message, message
  assert "device='CPU'" in message, message
  assert "Install an ONNX Runtime build" not in message, message
  assert calls == []


def test_a_geo_model_is_not_run_on_a_macs_gpu(
  monkeypatch: pytest.MonkeyPatch, model: Path
) -> None:
  import onnxruntime

  from birdnet.geo.models.v3_0.onnx import GeoOnnxBackendFP32V3_0

  calls = _open_with(monkeypatch, RuntimeError("never prepared"))
  monkeypatch.setattr(backends, "mac_machine", lambda: "arm64")
  monkeypatch.setattr(
    onnxruntime,
    "get_available_providers",
    lambda: [COREML_PROVIDER, "CPUExecutionProvider"],
  )
  assert GeoOnnxBackendFP32V3_0.coreml_input_samples() is None
  backend = GeoOnnxBackendFP32V3_0(
    model_path=model, device_name="GPU", half_precision=False
  )

  with pytest.raises(ValueError, match="No ONNX Runtime GPU execution provider"):
    backend.load()

  assert calls == []
