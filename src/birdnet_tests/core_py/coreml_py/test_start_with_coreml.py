"""A tiny model is started on the real CoreML, where there is one.

macOS's own cache is redirected by ``CFFIXED_USER_HOME``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from birdnet.core import coreml
from birdnet.core.coreml import CoreMLError, StartReport, prepare
from birdnet.globals import ENV_VAR_START_METHOD
from birdnet_tests.helper import ensure_onnxruntime_or_skip

pytestmark = pytest.mark.no_tf


def _varint(number: int) -> bytes:
  out = b""
  while True:
    low, number = number & 0x7F, number >> 7
    out += bytes([low | (0x80 if number else 0)])
    if not number:
      return out


def _field(tag: int, value: int | str | bytes) -> bytes:
  if isinstance(value, int):
    return _varint(tag << 3) + _varint(value)
  raw = value.encode() if isinstance(value, str) else value
  return _varint(tag << 3 | 2) + _varint(len(raw)) + raw


def _tiny_model(batch_dim: str, samples_dim: str) -> bytes:
  """ONNX bytes of sigmoid(relu(x)) with two open sizes; `onnx` is not installed."""

  def node(source: str, target: str, op: str) -> bytes:
    return _field(1, _field(1, source) + _field(2, target) + _field(4, op))

  def value(name: str) -> bytes:
    dims = b"".join(_field(1, _field(2, dim)) for dim in (batch_dim, samples_dim))
    return _field(1, name) + _field(2, _field(1, _field(1, 1) + _field(2, dims)))

  graph = node("x", "h", "Relu") + node("h", "y", "Sigmoid") + _field(2, "tiny")
  graph += _field(11, value("x")) + _field(12, value("y"))
  return _field(1, 8) + _field(7, graph) + _field(8, _field(1, "") + _field(2, 17))


@pytest.fixture
def model_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Path]:
  ensure_onnxruntime_or_skip()
  import onnxruntime as ort

  if coreml.COREML_PROVIDER not in ort.get_available_providers():
    pytest.skip("no CoreML here")
  (tmp_path / "home" / "Library" / "Caches").mkdir(parents=True)
  monkeypatch.setenv("CFFIXED_USER_HOME", str(tmp_path / "home"))
  monkeypatch.setenv(ENV_VAR_START_METHOD, "spawn")

  def write(batch_dim: str = "batch_size", samples_dim: str = "samples") -> Path:
    path = tmp_path / "tiny.onnx"
    path.write_bytes(_tiny_model(batch_dim, samples_dim))
    return path

  return write


def test_a_model_is_prepared_and_started_again(
  tmp_path: Path, model_file: Callable[..., Path]
) -> None:
  path = model_file()
  first = prepare(path, 8, 64, root=tmp_path / "coreml")
  assert first.coreml_steps > 0
  assert (first.batch_size, first.samples) == (8, 64)
  assert any(first.cache_dir.rglob("*.mlmodel*"))
  assert prepare(path, 8, 64, root=tmp_path / "coreml") == first


def test_another_batch_size_starts_as_well(
  tmp_path: Path, model_file: Callable[..., Path]
) -> None:
  path = model_file()
  for batch_size in (8, 1):
    assert prepare(path, batch_size, 64, root=tmp_path / "coreml").coreml_steps > 0


@pytest.mark.parametrize(
  "names", [("batch", "samples"), ("batch_size", "length")], ids=["batch", "samples"]
)
def test_a_model_whose_sizes_cannot_be_fixed_is_refused(
  tmp_path: Path, model_file: Callable[..., Path], names: tuple[str, str]
) -> None:
  path = model_file(*names)
  with pytest.raises(CoreMLError, match="shape"):
    prepare(path, 8, 64, root=tmp_path / "coreml")
  with pytest.raises(CoreMLError, match="shape.*found in an earlier call"):
    prepare(path, 8, 64, root=tmp_path / "coreml")


def test_a_file_that_is_no_model_is_refused(
  tmp_path: Path, model_file: Callable[..., Path]
) -> None:
  path = model_file()
  path.write_bytes(b"not a model")
  with pytest.raises(CoreMLError, match="device='CPU'"):
    prepare(path, 8, 64, root=tmp_path / "coreml")


def test_a_session_is_opened_at_fixed_sizes_from_the_folder_given(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """With CoreML replaced by the CPU, so that it runs on every platform."""
  ensure_onnxruntime_or_skip()
  import onnxruntime as ort

  asked: dict[str, object] = {}
  real_session = ort.InferenceSession

  def on_the_cpu(path: str, **kwargs: object) -> object:
    asked.update(kwargs, path=path)
    return real_session(
      path, sess_options=kwargs["sess_options"], providers=["CPUExecutionProvider"]
    )

  monkeypatch.setattr(ort, "InferenceSession", on_the_cpu)
  model = tmp_path / "tiny.onnx"
  model.write_bytes(_tiny_model("batch_size", "samples"))

  session = coreml.open_session(model, tmp_path / "cache", 4, 64)

  assert session.get_inputs()[0].shape == [4, 64]
  assert asked["path"] == str(model.absolute())
  assert asked["providers"] == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
  assert asked["provider_options"] == [
    coreml.coreml_provider_options(tmp_path / "cache"),
    {},
  ]
  options = asked["sess_options"]
  assert not options.enable_profiling  # type: ignore[attr-defined]
  # Errors only: the runtime's note on what CoreML takes is printed otherwise.
  assert options.log_severity_level == 3  # type: ignore[attr-defined]


def test_a_session_is_profiled_only_where_a_start_is_tried(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  ensure_onnxruntime_or_skip()
  import onnxruntime as ort

  asked: dict[str, object] = {}
  monkeypatch.setattr(ort, "InferenceSession", lambda _path, **kw: asked.update(kw))

  coreml.open_session(tmp_path / "tiny.onnx", tmp_path, 4, 64, tmp_path / "profile")

  options = asked["sess_options"]
  assert options.enable_profiling  # type: ignore[attr-defined]
  assert options.profile_file_prefix == str(tmp_path / "profile")  # type: ignore[attr-defined]


def test_a_session_is_opened_right_after_onnxruntimes_telemetry_is_switched_off(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  ensure_onnxruntime_or_skip()
  import onnxruntime as ort

  calls: list[str] = []
  monkeypatch.setattr(
    coreml, "switch_off_onnxruntime_telemetry", lambda: calls.append("switch")
  )
  monkeypatch.setattr(
    ort, "InferenceSession", lambda _path, **_kw: calls.append("open")
  )

  coreml.open_session(tmp_path / "tiny.onnx", tmp_path, 4, 64)

  assert calls == ["switch", "open"]


def test_the_provider_gets_its_options(tmp_path: Path) -> None:
  assert coreml.coreml_provider_options(tmp_path) == {
    "ModelFormat": "MLProgram",
    "MLComputeUnits": "CPUAndGPU",
    "ModelCacheDirectory": str(tmp_path),
  }


def test_an_error_of_the_models_start_is_reported_as_the_models(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  def fail(*_args: object) -> None:
    raise coreml._ModelError("Fail: no such operator")

  monkeypatch.setattr(coreml, "start_once", fail)
  report = coreml.start_and_report(tmp_path, tmp_path, 8, 64)
  assert report == StartReport(model_error="Fail: no such operator")


def test_any_other_error_of_the_start_is_reported_apart(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  def fail(*_args: object) -> None:
    raise KeyError("no such thing")

  monkeypatch.setattr(coreml, "start_once", fail)
  report = coreml.start_and_report(tmp_path, tmp_path, 8, 64)
  assert report == StartReport(other_error="KeyError: 'no such thing'")


def test_no_room_for_a_temporary_file_is_not_an_error_of_the_model(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_file: Callable[..., Path]
) -> None:
  def full(*_args: object, **_kwargs: object) -> None:
    raise OSError(28, "No space left on device")

  monkeypatch.setattr(coreml.tempfile, "TemporaryDirectory", full)
  report = coreml.start_and_report(model_file(), tmp_path, 8, 64)
  assert report.model_error is None
  assert report.other_error is not None
  assert "No space left" in report.other_error


def test_a_file_that_cannot_be_loaded_is_an_error_of_the_model(
  tmp_path: Path, model_file: Callable[..., Path]
) -> None:
  path = model_file()
  path.write_bytes(b"not a model")
  report = coreml.start_and_report(path, tmp_path, 8, 64)
  assert report.other_error is None
  assert report.model_error is not None
