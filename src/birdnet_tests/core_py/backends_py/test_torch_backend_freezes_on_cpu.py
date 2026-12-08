"""Which PyTorch backends freeze their module, and where.

The acoustic 3.0 export runs its batch normalizations as passes of their own
and its classification layer five times a call. Frozen for a CPU it does
neither, with scores that differ by float noise. On a GPU, and for the small
geo model, the module runs as it was exported, and so does one that cannot be
frozen.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from birdnet.acoustic.models.v3_0.pt import AcousticPTBackendFP32V3_0
from birdnet.core import backends
from birdnet.core.backends import TorchBackend
from birdnet.geo.models.v3_0.pt import GeoPTBackendFP32V3_0
from birdnet_tests.helper import ensure_torch_or_skip

pytestmark = pytest.mark.no_tf


@pytest.mark.parametrize(
  ("backend", "frozen"),
  [
    (AcousticPTBackendFP32V3_0, True),
    (GeoPTBackendFP32V3_0, False),
    (TorchBackend, False),
  ],
)
def test_choices(backend: type[TorchBackend], frozen: bool) -> None:
  assert backend.freezes_on_cpu() is frozen


@pytest.mark.parametrize(
  ("backend", "device", "frozen"),
  [
    (AcousticPTBackendFP32V3_0, "cpu", True),
    (AcousticPTBackendFP32V3_0, "cuda", False),
    (GeoPTBackendFP32V3_0, "cpu", False),
  ],
)
def test_load_asks_for_a_frozen_module_on_a_cpu_only(
  monkeypatch: pytest.MonkeyPatch,
  backend: type[TorchBackend],
  device: str,
  frozen: bool,
) -> None:
  asked: list[bool] = []

  def load_torch_model(model_path: Path, torch_device: Any, freeze: bool) -> str:  # noqa: ANN401
    asked.append(freeze)
    return "module"

  monkeypatch.setattr(
    backends, "set_torch_device", lambda _name: SimpleNamespace(type=device)
  )
  monkeypatch.setattr(backends, "load_torch_model", load_torch_model)

  backend(
    model_path=Path("does-not-exist.pt"),
    device_name="CPU" if device == "cpu" else "GPU",
    half_precision=False,
  ).load()

  assert asked == [frozen]


def _saved_module(tmp_path: Path) -> tuple[Path, Any, Any]:
  """A scripted convolution with a batch normalization, its input and output."""
  import torch

  class Net(torch.nn.Module):
    def __init__(self) -> None:
      super().__init__()
      self.conv = torch.nn.Conv2d(1, 4, 3)
      self.norm = torch.nn.BatchNorm2d(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      return self.norm(self.conv(x))

  torch.manual_seed(0)
  net = Net()
  # Statistics other than the initial ones, so a fold that drops them shows.
  net.norm.running_mean.uniform_(-1, 1)
  net.norm.running_var.uniform_(0.5, 2)
  net.eval()
  path = tmp_path / "net.pt"
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    torch.jit.script(net).save(str(path))
  batch = torch.rand(2, 1, 8, 8)
  with torch.inference_mode():
    return path, batch, net(batch)


def _has_batch_norm(module: Any) -> bool:  # noqa: ANN401
  return any(node.kind() == "aten::batch_norm" for node in module.inlined_graph.nodes())


def test_a_frozen_module_has_its_batch_normalization_folded_and_scores_the_same(
  tmp_path: Path,
) -> None:
  ensure_torch_or_skip()
  import torch

  path, batch, expected = _saved_module(tmp_path)

  as_exported = backends.load_torch_model(path, torch.device("cpu"))
  frozen = backends.load_torch_model(path, torch.device("cpu"), freeze=True)

  assert _has_batch_norm(as_exported)
  assert not _has_batch_norm(frozen)
  with torch.inference_mode():
    assert torch.equal(as_exported(batch), expected)
    assert torch.allclose(frozen(batch), expected, atol=1e-6)


def test_freezing_adds_no_warning_to_those_of_loading(tmp_path: Path) -> None:
  ensure_torch_or_skip()
  import torch

  path, _batch, _expected = _saved_module(tmp_path)

  def warnings_of(freeze: bool) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      backends.load_torch_model(path, torch.device("cpu"), freeze=freeze)
    return [str(warning.message) for warning in caught]

  assert warnings_of(freeze=True) == warnings_of(freeze=False)


def test_a_module_that_cannot_be_frozen_runs_as_loaded(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  """Freezing only makes a module faster, so failing at it costs no load."""
  ensure_torch_or_skip()
  import torch

  path, batch, expected = _saved_module(tmp_path)

  def cannot_freeze(module: Any) -> Any:  # noqa: ANN401
    raise RuntimeError("this module cannot be frozen")

  monkeypatch.setattr(torch.jit, "freeze", cannot_freeze)
  # Before pytest 9.1 caplog saw only records that reached the root logger,
  # which the package logger does not pass on; from 9.1 on it sees them twice.
  monkeypatch.setattr(logging.getLogger("birdnet"), "propagate", True)
  with caplog.at_level(logging.WARNING, logger="birdnet"):
    module = backends.load_torch_model(path, torch.device("cpu"), freeze=True)

  assert _has_batch_norm(module)
  with torch.inference_mode():
    assert torch.equal(module(batch), expected)
  warned = {
    (record.levelno, record.getMessage())
    for record in caplog.records
    if "could not be frozen" in record.getMessage()
  }
  assert len(warned) == 1
  ((level, message),) = warned
  assert level == logging.WARNING
  assert "this module cannot be frozen" in message
