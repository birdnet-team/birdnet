"""The two files `birdnet-benchmark` writes from the closing update of a run."""

import json
import math
import multiprocessing
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from birdnet.acoustic.inference.core.perf_tracker import (
  AcousticProgressStats,
  BufferStats,
  ProducerStats,
  WorkerStats,
)
from birdnet_benchmark import cli

pytestmark = pytest.mark.no_tf


class _Backend:
  @staticmethod
  def name() -> str:
    return "onnx"

  @staticmethod
  def precision() -> str:
    return "fp32"

  @staticmethod
  def supports_encoding() -> bool:
    return True


class _Model:
  model_path = Path("model.onnx")
  n_species = 3
  is_custom_model = False
  backend_type = _Backend
  _backend_type = _Backend
  backend_kwargs: dict[str, Any] = {}

  def get_version(self) -> str:
    return "3.0"

  def get_sig_fmin(self) -> int:
    return 0

  def get_sig_fmax(self) -> int:
    return 15_000

  def get_sample_rate(self) -> int:
    return 32_000

  def get_segment_size_s(self) -> float:
    return 3.0

  def get_segment_size_samples(self) -> int:
    return 96_000


class _Output:
  inputs = np.array(["a.wav", "b.flac", "c.wav"])
  input_durations = np.array([120.0, 60.0, 0.0])
  unprocessable_inputs = np.array([2])
  memory_size_MiB = 2.5


def _options() -> Namespace:
  return cli.build_parser().parse_args(["recordings", "-w", "1"])


def _stats(**changed: Any) -> AcousticProgressStats:  # noqa: ANN401
  values: dict[str, Any] = {
    "finished": True,
    "buffer_stats": BufferStats(
      slots=2, free_slots=0.0, busy_slots=1.0, preloaded_slots=1.0
    ),
    "producer_stats": ProducerStats(
      speed_xrt=40.0,
      speed_seg_per_s=13.3,
      wait_ms=50.0,
      batch_ms=5.0,
      search_ms=0.02,
      flush_ms=0.2,
    ),
    "worker_stats": WorkerStats(
      speed_xrt=45.0,
      speed_seg_per_s=15.0,
      wait_ms=0.01,
      search_ms=0.01,
      job_ms=0.01,
      copy_ms=0.0,
      inference_ms=60.0,
      add_ms=0.3,
      workers=1,
      busy=1.0,
    ),
    "wall_time_s": 6.0,
    # The median of the last samples and the largest sample differ.
    "memory_usage_MiB": 300.0,
    "memory_usage_max_MiB": 450.0,
    "cpu_usage_pct": 50.0,
    "cpu_usage_max_pct": 90.0,
    "progress_pct": 100.0,
    "est_remaining_time_s": 0.0,
    "processed_segments": 80,
    "processed_batches": 80,
    "total_segments": 80,
    "speed_xrt": 40.0,
    "speed_seg_per_s": 13.3,
  }
  return AcousticProgressStats(**{**values, **changed})


# The closing update of a run whose only input could not be read, as measured.
_NO_BATCH = {
  "buffer_stats": BufferStats(
    slots=2, free_slots=2.0, busy_slots=0.0, preloaded_slots=0.0
  ),
  "producer_stats": ProducerStats(
    speed_xrt=0.0,
    speed_seg_per_s=0.0,
    wait_ms=math.nan,
    batch_ms=math.nan,
    search_ms=math.nan,
    flush_ms=math.nan,
  ),
  "worker_stats": None,
  "progress_pct": 0.0,
  "est_remaining_time_s": None,
  "processed_segments": 0,
  "processed_batches": 0,
  "total_segments": None,
  "speed_xrt": None,
  "speed_seg_per_s": None,
}


def _container(
  stats: AcousticProgressStats, start_method: str = "spawn"
) -> cli.BenchmarkResultContainer:
  return cli.BenchmarkResultContainer(
    ns=_options(),
    model=_Model(),
    apply_sigmoid=True,
    start_method=start_method,
    output=_Output(),
    stats=stats,
  )


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
  """The command's folder in the app data, kept inside the test."""
  monkeypatch.setattr(cli, "get_benchmark_dir", lambda *args: tmp_path)
  return tmp_path


def _saved_json(folder: Path) -> dict[str, Any]:
  return json.loads((folder / "benchmark_stats.json").read_text(encoding="utf8"))


def test_the_text_file_holds_the_summary_line_by_line(folder: Path) -> None:
  cli.save_statistics(_container(_stats()))

  assert (folder / "benchmark_stats.txt").read_text(encoding="utf8") == (
    "-------------------------------\n"
    "------ Benchmark summary ------\n"
    "-------------------------------\n"
    "Wall time:  0:00:06\n"
    "Input: 3 file(s) (FLAC, WAV)\n"
    "  Total duration: 0:03:00\n"
    "  Average duration: 0:01:00\n"
    "  Minimum duration (single file): 0:00:00\n"
    "  Maximum duration (single file): 0:02:00\n"
    "Producer(s): 1\n"
    "Buffer: 2.0/2 filled slots (median)\n"
    "Busy workers: 1.0/1 (median)\n"
    "  Median wait time for next batch: 0.010 ms\n"
    "Memory usage:\n"
    "  Program: 450.00 M (total max)\n"
    "  Result: 2.50 M (NumPy)\n"
    "Performance:\n"
    "  40 x real-time (RTF: 0.02500000)\n"
    "  13 segments/s\n"
    "Worker performance:\n"
    "  45 x real-time (RTF: 0.02222222)\n"
    "  15 segments/s\n"
  )


def test_the_json_file_holds_the_largest_memory_sample(folder: Path) -> None:
  cli.save_statistics(_container(_stats()))

  assert _saved_json(folder)["processing"]["memory_usage_max_MiB"] == 450.0


def test_the_json_file_describes_the_result(folder: Path) -> None:
  cli.save_statistics(_container(_stats()))

  saved = _saved_json(folder)
  assert list(saved) == [
    "input",
    "params",
    "hardware",
    "software",
    "model",
    "backend",
    "processing",
    "output",
  ]
  assert saved["output"] == {"memory_size_MiB": 2.5, "n_unprocessable_inputs": 1}


def test_the_json_file_records_the_start_method_of_the_session(
  folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  # The global method of a Linux process, while the session used spawn.
  monkeypatch.setattr(
    multiprocessing, "get_start_method", lambda allow_none=False: "fork"
  )

  cli.save_statistics(_container(_stats(), start_method="spawn"))

  assert _saved_json(folder)["software"]["start_method"] == "spawn"


@pytest.mark.parametrize(
  "changed",
  [
    _NO_BATCH,
    {"worker_stats": None},
    {"speed_xrt": None},
    {"speed_seg_per_s": None},
  ],
  ids=["closing-update-without-a-batch", "no-worker-stats", "no-speed", "no-rate"],
)
def test_a_run_without_an_analyzed_batch_ends_with_one_line_and_code_1(
  folder: Path, capsys: pytest.CaptureFixture[str], changed: dict[str, Any]
) -> None:
  for name in ("benchmark_stats.json", "benchmark_stats.txt"):
    (folder / name).write_text("the run before", encoding="utf8")

  with pytest.raises(SystemExit) as exited:
    cli.save_statistics(_container(_stats(**changed)))

  assert exited.value.code == 1
  [line] = capsys.readouterr().err.splitlines()
  assert line == cli.NO_SEGMENT_ANALYZED
  assert "no segment was analyzed" in line
  assert "no input could be read" in line
  assert "no benchmark statistics were written" in line
  for name in ("benchmark_stats.json", "benchmark_stats.txt"):
    assert (folder / name).read_text(encoding="utf8") == "the run before"
