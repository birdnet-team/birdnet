"""The per-worker estimate: backend runtime, model size and batch."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import birdnet.acoustic.inference.memory as memory
from birdnet.acoustic.inference.memory import (
  WorkerCost,
  cost_key,
  estimate_worker_bytes,
  model_bytes,
  rows_at_once,
)
from birdnet.acoustic.models.v2_4.pb import AcousticPBBackendFP32V2_4
from birdnet.acoustic.models.v2_4.tf import (
  AcousticTFBackendFP16V2_4,
  AcousticTFBackendFP32V2_4,
)
from birdnet.acoustic.models.v3_0.onnx import (
  AcousticOnnxBackendFP16V3_0,
  AcousticOnnxBackendFP32V3_0,
)
from birdnet.acoustic.models.v3_0.pt import AcousticPTBackendFP32V3_0
from birdnet.acoustic.models.v3_0.tf import AcousticTFBackendFP16V3_0
from birdnet.core.backends import (
  TF_BACKEND_LIB_ARG,
  OnnxBackend,
  PBBackend,
  TFBackend,
  TorchBackend,
)
from birdnet_tests.fake_acoustic_backend import FakeAcousticBackend

pytestmark = pytest.mark.no_tf

_MIB = 2**20


class _TF(TFBackend):
  pass


class _PB(PBBackend):
  pass


class _Onnx(OnnxBackend):
  pass


class _Torch(TorchBackend):
  pass


class _HalfPB(_PB):
  @classmethod
  def precision(cls) -> str:
    return "fp16"


_TFLITE = {TF_BACKEND_LIB_ARG: "tflite"}
_LITERT = {TF_BACKEND_LIB_ARG: "litert"}


@pytest.mark.parametrize(
  ("backend", "kwargs", "key"),
  [
    (_TF, {TF_BACKEND_LIB_ARG: "tflite"}, "tflite"),
    (_TF, {TF_BACKEND_LIB_ARG: "litert"}, "litert"),
    (_PB, {}, "pb"),
    (_Onnx, {}, "onnx"),
    (_Torch, {}, "pt"),
    (FakeAcousticBackend, {}, "other"),
  ],
)
def test_cost_key_per_backend(backend: type, kwargs: dict, key: str) -> None:
  assert cost_key(backend, kwargs) == key  # type: ignore[arg-type]


def test_litert_costs_less_runtime_than_tensorflow() -> None:
  assert (
    memory._WORKER_COSTS["litert"].runtime_bytes
    < memory._WORKER_COSTS["tflite"].runtime_bytes
  )


@pytest.mark.parametrize(
  ("key", "model_mib", "measured_mib"),
  [
    # Max RssAnon of one of 12 workers at batch size 1 (see _WORKER_COSTS).
    ("tflite", 49, 304),
    ("tflite", 328, 579),
    ("litert", 49, 99),
    ("litert", 328, 374),
    ("onnx", 329, 544),
  ],
)
def test_the_estimate_is_at_most_five_percent_under_a_measured_worker(
  key: str, model_mib: int, measured_mib: int
) -> None:
  estimate = memory._WORKER_COSTS[key].estimate(model_mib * _MIB, batch_size=1)
  assert estimate >= 0.95 * measured_mib * _MIB


@pytest.mark.parametrize(
  ("backend", "kwargs", "model_mib", "measured_mib"),
  [
    # Max RssAnon of one of 12 workers at batch size 1 (see _FP16_WORKER_COSTS).
    (AcousticTFBackendFP16V2_4, _TFLITE, 24.7, 396),
    (AcousticTFBackendFP16V3_0, _TFLITE, 164.3, 607),
    (AcousticTFBackendFP16V2_4, _LITERT, 24.7, 194),
    (AcousticTFBackendFP16V3_0, _LITERT, 164.3, 403),
    (AcousticOnnxBackendFP16V3_0, {}, 165.8, 573),
  ],
)
def test_the_estimate_for_a_half_precision_model_covers_a_measured_worker(
  backend: type, kwargs: dict, model_mib: float, measured_mib: int
) -> None:
  estimate = estimate_worker_bytes(
    backend,  # type: ignore[arg-type]
    kwargs,
    int(model_mib * _MIB),
    batch_size=1,
    platform="linux",
  )
  assert measured_mib * _MIB <= estimate <= 1.05 * measured_mib * _MIB


_TF_2_4 = (AcousticTFBackendFP32V2_4, _TFLITE, 49.3, 144_000)
_TF_2_4_HALF = (AcousticTFBackendFP16V2_4, _TFLITE, 24.7, 144_000)
_PB_2_4 = (AcousticPBBackendFP32V2_4, {}, 55.7, 144_000)
_ONNX_3_0 = (AcousticOnnxBackendFP32V3_0, {}, 329.4, 96_000)
_ONNX_3_0_HALF = (AcousticOnnxBackendFP16V3_0, {}, 165.8, 96_000)
_PT_3_0 = (AcousticPTBackendFP32V3_0, {}, 329.2, 96_000)


@pytest.mark.parametrize(
  ("model", "batch_size", "cpu_threads", "measured_mib"),
  [
    # Max RssAnon of one worker on 12 cores (see _WORKER_COSTS), 3 s segments.
    (_TF_2_4, 64, 1, 317),
    (_TF_2_4, 256, 1, 359),
    (_TF_2_4, 256, 12, 359),
    (_TF_2_4_HALF, 256, 1, 410),
    (_PB_2_4, 16, 1, 891),
    (_PB_2_4, 64, 2, 1727),
    (_ONNX_3_0, 256, 1, 545),
    (_ONNX_3_0, 512, 2, 638),
    (_ONNX_3_0, 256, 3, 577),
    (_ONNX_3_0, 5, 6, 566),
    (_ONNX_3_0, 256, 6, 601),
    (_ONNX_3_0, 8, 12, 631),
    (_ONNX_3_0, 11, 12, 696),
    (_ONNX_3_0, 12, 12, 627),
    (_ONNX_3_0, 256, 12, 694),
    (_ONNX_3_0_HALF, 64, 6, 605),
    (_ONNX_3_0_HALF, 11, 12, 694),
    (_PT_3_0, 1, 1, 730),
    (_PT_3_0, 64, 1, 730),
    (_PT_3_0, 256, 1, 761),
    (_PT_3_0, 2, 2, 763),
    (_PT_3_0, 64, 2, 794),
    (_PT_3_0, 3, 3, 799),
    (_PT_3_0, 256, 3, 860),
    (_PT_3_0, 6, 6, 865),
    (_PT_3_0, 64, 6, 907),
    (_PT_3_0, 1, 12, 729),
    (_PT_3_0, 4, 12, 791),
    (_PT_3_0, 8, 12, 925),
    (_PT_3_0, 12, 12, 989),
    (_PT_3_0, 16, 12, 976),
    (_PT_3_0, 256, 12, 1159),
  ],
)
def test_the_estimate_follows_a_measured_worker_by_batch_size_and_threads(
  model: tuple[type, dict, float, int],
  batch_size: int,
  cpu_threads: int,
  measured_mib: int,
) -> None:
  backend, kwargs, model_mib, segment_samples = model
  estimate = estimate_worker_bytes(
    backend,  # type: ignore[arg-type]
    kwargs,
    int(model_mib * _MIB),
    batch_size,
    platform="linux",
    cpu_threads=cpu_threads,
    slot_bytes=batch_size * segment_samples * 4,
  )
  assert 0.95 * measured_mib * _MIB <= estimate <= 1.35 * measured_mib * _MIB


def test_a_backend_without_a_half_precision_row_keeps_its_row() -> None:
  assert estimate_worker_bytes(_HalfPB, {}, 100 * _MIB, 2) == estimate_worker_bytes(
    _PB, {}, 100 * _MIB, 2
  )


@pytest.mark.parametrize(
  ("model_mib", "measured_mib"),
  [
    # Unique set of one of 12 workers (see _TFLITE_FILE_COPIES_ON_WINDOWS).
    (49.3, 340),
    (328.2, 900),
  ],
)
def test_tensorflows_interpreter_on_windows_is_planned_with_its_copy_of_the_file(
  model_mib: float, measured_mib: int
) -> None:
  estimate = estimate_worker_bytes(
    _TF,
    _TFLITE,
    int(model_mib * _MIB),
    batch_size=1,
    platform="win32",
  )
  assert measured_mib * _MIB <= estimate <= 1.1 * measured_mib * _MIB


def test_the_estimate_is_for_the_system_it_runs_on() -> None:
  assert estimate_worker_bytes(_TF, _TFLITE, 328 * _MIB, 1) == estimate_worker_bytes(
    _TF, _TFLITE, 328 * _MIB, 1, platform=sys.platform
  )


@pytest.mark.parametrize(("backend", "kwargs"), [(_TF, _LITERT), (_Onnx, {})])
def test_other_runtimes_are_planned_on_windows_as_anywhere_else(
  backend: type, kwargs: dict
) -> None:
  def on(platform: str) -> int:
    return estimate_worker_bytes(backend, kwargs, 328 * _MIB, 1, platform=platform)  # type: ignore[arg-type]

  assert on("win32") == on("linux")


@pytest.mark.parametrize(
  ("backend", "batch_size", "measured_mib"),
  [
    # Peak footprint of one worker with the 3.0 model (see _MAC_GPU_WORKER_COSTS).
    (_Onnx, 1, 603),
    (_Onnx, 8, 705),
    (_Onnx, 16, 842),
  ],
)
def test_the_estimate_for_a_macs_gpu_is_within_five_percent_of_a_measured_worker(
  backend: type, batch_size: int, measured_mib: int
) -> None:
  estimate = estimate_worker_bytes(
    backend,  # type: ignore[arg-type]
    {},
    329 * _MIB,
    batch_size,
    on_mac_gpu=True,
  )
  assert 0.95 * measured_mib * _MIB <= estimate <= 1.05 * measured_mib * _MIB


def test_a_backend_not_measured_on_a_macs_gpu_keeps_its_row() -> None:
  assert estimate_worker_bytes(
    _PB, {}, 100 * _MIB, 2, on_mac_gpu=True
  ) == estimate_worker_bytes(_PB, {}, 100 * _MIB, 2)


@pytest.mark.parametrize(
  ("backend", "batch_size", "cpu_threads", "rows"),
  [
    (AcousticTFBackendFP32V2_4, 64, 1, 1),
    (AcousticTFBackendFP32V2_4, 64, 12, 1),
    (AcousticOnnxBackendFP32V3_0, 64, 1, 1),
    (AcousticOnnxBackendFP32V3_0, 64, 6, 6),
    (AcousticOnnxBackendFP32V3_0, 5, 6, 5),
    (_TF, 64, 1, 64),
    (_PB, 64, 1, 64),
    (AcousticPTBackendFP32V3_0, 64, 1, 1),
    (AcousticPTBackendFP32V3_0, 64, 6, 6),
    (AcousticPTBackendFP32V3_0, 5, 6, 5),
    (_Torch, 64, 12, 12),
  ],
)
def test_the_rows_of_a_batch_a_cpu_worker_has_in_the_model_at_once(
  backend: type, batch_size: int, cpu_threads: int, rows: int
) -> None:
  assert rows_at_once(backend, batch_size, cpu_threads) == rows  # type: ignore[arg-type]


def test_a_backend_that_runs_the_batch_as_one_is_planned_with_all_of_it() -> None:
  def planned(**cpu_worker: int) -> int:
    return estimate_worker_bytes(_PB, {}, 100 * _MIB, 16, **cpu_worker)

  assert planned(cpu_threads=4, slot_bytes=50 * _MIB) == planned()


@pytest.mark.parametrize(
  ("batch_size", "planned_mib"), [(1, 710), (16, 935), (64, 1655), (256, 4535)]
)
@pytest.mark.parametrize("on_mac_gpu", [False, True])
def test_a_pt_worker_on_a_gpu_is_planned_with_the_whole_batch_and_a_row_of_its_own(
  batch_size: int, planned_mib: int, on_mac_gpu: bool
) -> None:
  """No pt worker is measured on a GPU, so the CPU's figures do not move its plan."""
  estimate = estimate_worker_bytes(
    AcousticPTBackendFP32V3_0,
    {},
    int(329.2 * _MIB),
    batch_size,
    on_mac_gpu=on_mac_gpu,
  )
  assert estimate // _MIB == planned_mib


def test_a_worker_on_a_macs_gpu_is_planned_with_the_whole_batch() -> None:
  def planned(**cpu_worker: int) -> int:
    return estimate_worker_bytes(
      _Onnx,  # type: ignore[arg-type]
      {},
      329 * _MIB,
      16,
      on_mac_gpu=True,
      **cpu_worker,
    )

  assert planned(cpu_threads=4, slot_bytes=50 * _MIB) == planned()


def test_estimate_is_runtime_plus_model_plus_batch() -> None:
  cost = WorkerCost(100 * _MIB, 1.5, 10 * _MIB)
  assert cost.estimate(model_bytes=200 * _MIB, batch_size=4) == 440 * _MIB


def test_model_bytes_of_a_file_and_of_a_directory(tmp_path: Path) -> None:
  single = tmp_path / "model.tflite"
  single.write_bytes(b"x" * 1000)
  assert model_bytes(single) == 1000
  saved = tmp_path / "saved_model"
  (saved / "variables").mkdir(parents=True)
  (saved / "saved_model.pb").write_bytes(b"x" * 300)
  (saved / "variables" / "variables.data").write_bytes(b"x" * 700)
  assert model_bytes(saved) == 1000
  assert model_bytes(tmp_path / "missing") == 0


def test_estimate_uses_the_backends_row() -> None:
  onnx = memory._WORKER_COSTS["onnx"]
  assert estimate_worker_bytes(_Onnx, {}, 100 * _MIB, batch_size=2) == int(
    onnx.runtime_bytes + onnx.model_factor * 100 * _MIB + 2 * onnx.per_segment_bytes
  )


def test_a_ring_slot_is_four_bytes_per_sample(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  # 1 GiB after the reserve (256 MiB plus the producer's 2 slots) and the
  # 0.9 planning fraction is 680 MiB; with no worker memory at all, 2 slots of
  # batch 16 x 100 000 samples x 4 B each (12.2 MiB per worker) fit 55 times,
  # not the 225 that 1 byte per sample would give.
  monkeypatch.setattr(memory, "physical_cores", lambda: 1000)
  monkeypatch.setattr(memory, "host_memory_available", lambda: 1024 * _MIB)
  monkeypatch.setattr(memory, "cgroup_memory_available", lambda: None)
  monkeypatch.setattr(memory, "estimate_worker_bytes", lambda *_a, **_k: 0)
  n = memory.default_n_workers(
    backend_type=FakeAcousticBackend,  # type: ignore[arg-type]
    backend_kwargs={},
    model_path=tmp_path / "none",
    n_producers=1,
    batch_size=16,
    prefetch_ratio=1,
    segment_samples=100_000,
  )
  assert n == 55
