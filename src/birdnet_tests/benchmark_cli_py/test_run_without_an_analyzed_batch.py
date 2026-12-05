"""A run of `birdnet-benchmark` in which no input could be read.

The pipeline is real and runs on the fake backend, so the closing update the
command checks is the one the performance tracker sends.
"""

from pathlib import Path
from typing import Any

import pytest

from birdnet_benchmark import cli
from birdnet_tests.fake_acoustic_backend import (
  FakeAcousticBackend,
  fake_model_path,
  fake_predict_session,
)

pytestmark = pytest.mark.no_tf

# The arguments of the command that the fake session takes.
_PASSED = (
  "top_k",
  "n_producers",
  "n_workers",
  "batch_size",
  "prefetch_ratio",
  "overlap_duration_s",
  "speed",
  "default_confidence_threshold",
  "half_precision",
  "show_stats",
  "progress_callback",
  "device",
  "bandpass_fmin",
  "bandpass_fmax",
)


class _Backend:
  @staticmethod
  def name() -> str:
    return "fake"

  @staticmethod
  def precision() -> str:
    return "fp32"

  @staticmethod
  def supports_encoding() -> bool:
    return True


class _FakePipelineModel:
  """What the command reads of a model, with `predict` on the fake pipeline."""

  n_species = FakeAcousticBackend.n_species_out
  is_custom_model = False
  backend_type = _Backend
  _backend_type = _Backend
  backend_kwargs: dict[str, Any] = {}

  def __init__(self, tmp_path: Path) -> None:
    self._tmp_path = tmp_path
    self.model_path = fake_model_path(tmp_path)

  def get_version(self) -> str:
    return "2.4"

  def get_sig_fmin(self) -> int:
    return 0

  def get_sig_fmax(self) -> int:
    return 15_000

  def get_sample_rate(self) -> int:
    return 48_000

  def get_segment_size_s(self) -> float:
    return 3.0

  def get_segment_size_samples(self) -> int:
    return 144_000

  def predict(self, inputs: set[Path], **kwargs: Any) -> object:  # noqa: ANN401
    passed = {name: kwargs[name] for name in _PASSED}
    with fake_predict_session(self._tmp_path, **passed) as session:
      return session.run(inputs)


def _run_on_a_broken_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
  broken = tmp_path / "broken.wav"
  broken.write_bytes(b"NOT_A_VALID_WAV_FILE")
  folder = tmp_path / "predictions"
  folder.mkdir()
  monkeypatch.setattr(cli, "get_benchmark_dir", lambda *args: folder)
  model = _FakePipelineModel(tmp_path)
  monkeypatch.setattr(cli.birdnet.model_loader, "load", lambda *a, **k: model)
  ns = cli.build_parser().parse_args(
    [str(broken), "-w", "1", "--show-stats", "progress"]
  )

  with pytest.raises(SystemExit) as exited:
    cli.run_benchmark_from_ns(ns)

  assert exited.value.code == 1
  return folder


def test_the_command_ends_with_code_1_and_one_line_on_stderr(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
  folder = _run_on_a_broken_file(tmp_path, monkeypatch)

  assert capsys.readouterr().err.splitlines() == [cli.NO_SEGMENT_ANALYZED]
  assert list(folder.iterdir()) == []


def test_the_last_status_line_says_that_no_batch_was_analyzed(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
  _run_on_a_broken_file(tmp_path, monkeypatch)

  lines = capsys.readouterr().out.splitlines()
  closing = [line for line in lines if line.endswith("Status: True")]
  assert len(closing) == 1
  assert "; W: no batch analyzed; " in closing[0]
