"""What CoreML cannot do with an onnx model on a Mac's GPU is rejected at once.

The platform and the installed runtime are faked, so these run everywhere.
"""

from __future__ import annotations

import pytest

from birdnet.acoustic.inference.configs import ProcessingConfig
from birdnet.acoustic.models.v3_0.onnx import (
  AcousticOnnxBackendFP16V3_0,
  AcousticOnnxBackendFP32V3_0,
)
from birdnet.acoustic.models.v3_0.pt import AcousticPTBackendFP32V3_0
from birdnet.core import backends
from birdnet_tests.fake_acoustic_backend import FakeAcousticBackend
from birdnet_tests.helper import ensure_onnxruntime_or_skip

pytestmark = pytest.mark.no_tf

_COREML = ["CoreMLExecutionProvider", "CPUExecutionProvider"]


def _fake_host(
  monkeypatch: pytest.MonkeyPatch, machine: str | None, providers: list[str]
) -> None:
  ensure_onnxruntime_or_skip()
  import onnxruntime

  monkeypatch.setattr(backends, "mac_machine", lambda: machine)
  monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: providers)


@pytest.fixture
def mac(monkeypatch: pytest.MonkeyPatch) -> None:
  _fake_host(monkeypatch, "arm64", _COREML)


def _validate(
  device: str | list[str] = "GPU",
  backend: type = AcousticOnnxBackendFP32V3_0,
  segment_size_s: float = 3.0,
  sample_rate: int = 32_000,
  is_custom: bool = False,
  start_method: str = "spawn",
) -> None:
  ProcessingConfig.validate_mac_gpu(
    device, backend, segment_size_s, sample_rate, is_custom, start_method
  )


@pytest.mark.usefixtures("mac")
@pytest.mark.parametrize("device", ["GPU", "GPU:0", ["GPU", "CPU"], ["GPU:0", "GPU"]])
def test_the_official_fp32_model_with_3_s_segments_is_accepted(
  device: str | list[str],
) -> None:
  _validate(device)


_UNSUPPORTED = [
  {"backend": AcousticOnnxBackendFP16V3_0},
  {"is_custom": True},
  {"segment_size_s": 5.0},
  {"start_method": "fork"},
  {"device": "GPU:1"},
]


@pytest.mark.usefixtures("mac")
@pytest.mark.parametrize("unsupported", _UNSUPPORTED)
def test_the_cpu_of_a_mac_takes_what_its_gpu_does_not(
  unsupported: dict[str, object],
) -> None:
  device = "CPU:1" if "device" in unsupported else ["CPU", "CPU"]
  _validate(**{**unsupported, "device": device})  # type: ignore[arg-type]


@pytest.mark.parametrize("unsupported", _UNSUPPORTED)
def test_a_gpu_of_another_system_is_none_of_this_check(
  monkeypatch: pytest.MonkeyPatch, unsupported: dict[str, object]
) -> None:
  _fake_host(monkeypatch, None, ["CUDAExecutionProvider", "CPUExecutionProvider"])
  _validate(**unsupported)  # type: ignore[arg-type]


@pytest.mark.parametrize("backend", [AcousticPTBackendFP32V3_0, FakeAcousticBackend])
@pytest.mark.parametrize("machine", ["arm64", "x86_64"])
def test_another_backend_is_left_to_find_no_gpu_when_it_loads(
  monkeypatch: pytest.MonkeyPatch, backend: type, machine: str
) -> None:
  _fake_host(monkeypatch, machine, ["CPUExecutionProvider"])
  _validate(backend=backend, segment_size_s=5.0, start_method="fork")


def test_an_intel_mac_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
  _fake_host(monkeypatch, "x86_64", _COREML)
  with pytest.raises(ValueError) as raised:
    _validate("GPU:0")
  message = str(raised.value)
  assert message.startswith("device 'GPU:0' is not available on this Mac")
  assert "CoreML, on Apple silicon only" in message, message
  assert "device='CPU'" in message, message


@pytest.mark.usefixtures("mac")
@pytest.mark.parametrize("device", ["GPU:1", ["GPU", "GPU:1"], "GPU0", "GPU:00"])
def test_any_gpu_but_the_one_a_mac_has_is_rejected(device: str | list[str]) -> None:
  with pytest.raises(ValueError, match="a Mac has one GPU, device 'GPU'"):
    _validate(device)


@pytest.mark.usefixtures("mac")
@pytest.mark.parametrize(
  "unsupported", [{"backend": AcousticOnnxBackendFP16V3_0}, {"is_custom": True}]
)
def test_any_model_but_the_official_fp32_one_is_rejected(
  unsupported: dict[str, object],
) -> None:
  with pytest.raises(ValueError) as raised:
    _validate(**unsupported)  # type: ignore[arg-type]
  message = str(raised.value)
  assert message.startswith("device 'GPU' is not available for this model on a Mac")
  assert "the official acoustic 3.0 model in 'fp32' only" in message, message
  assert "device='CPU'" in message, message


@pytest.mark.usefixtures("mac")
@pytest.mark.parametrize(
  ("segment_size_s", "sample_rate"), [(2.0, 32_000), (5.0, 32_000), (3.0, 48_000)]
)
def test_any_segment_length_but_the_models_own_is_rejected(
  segment_size_s: float, sample_rate: int
) -> None:
  with pytest.raises(ValueError) as raised:
    _validate(segment_size_s=segment_size_s, sample_rate=sample_rate)
  message = str(raised.value)
  assert message.startswith(
    f"segment_size_s={segment_size_s} is not available on a Mac's GPU"
  )
  assert f"segments of {96_000 / sample_rate} s only" in message, message
  assert "device='CPU'" in message, message


@pytest.mark.usefixtures("mac")
@pytest.mark.parametrize("method", ["fork", "forkserver"])
def test_a_start_method_that_forks_is_rejected(method: str) -> None:
  with pytest.raises(ValueError) as raised:
    _validate(start_method=method)
  message = str(raised.value)
  assert "needs the 'spawn' start method" in message, message
  assert f"the method in use is '{method}'" in message, message
  assert "device='CPU'" in message, message


def test_an_onnxruntime_without_coreml_is_rejected(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _fake_host(monkeypatch, "arm64", ["CPUExecutionProvider"])
  with pytest.raises(ValueError) as raised:
    _validate()
  message = str(raised.value)
  assert "has no 'CoreMLExecutionProvider'" in message, message
  assert "device='CPU'" in message, message
