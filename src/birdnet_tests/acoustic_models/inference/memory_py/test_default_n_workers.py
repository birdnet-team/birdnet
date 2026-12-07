"""``n_workers=None`` fits the memory available; an explicit count is untouched."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

import birdnet.acoustic.inference.memory as memory
import birdnet.core.backends as backends
from birdnet.acoustic.models.v2_4.tf import AcousticTFBackendFP32V2_4
from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxBackendFP32V3_0
from birdnet_tests.fake_acoustic_backend import fake_predict_session

pytestmark = pytest.mark.no_tf

_MIB = 2**20


@pytest.fixture(autouse=True)
def _package_logger_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
  # The package logger does not propagate; before pytest 9.1 caplog only saw
  # records that reached the root logger.
  monkeypatch.setattr(logging.getLogger("birdnet"), "propagate", True)


def _simulate(monkeypatch: pytest.MonkeyPatch, available_mib: int) -> None:
  monkeypatch.setattr(memory, "physical_cores", lambda: 32)
  monkeypatch.setattr(memory, "host_memory_available", lambda: available_mib * _MIB)
  monkeypatch.setattr(memory, "cgroup_memory_available", lambda: None)
  monkeypatch.setattr(memory, "estimate_worker_bytes", lambda *_a, **_k: 200 * _MIB)


def test_the_default_shrinks_under_a_simulated_limit(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  # (1 GiB - 128 MiB parent - 129 MiB producer with its slots) * 0.9 = 690 MiB
  # holds three workers of ~200 MiB (the fake backend's two ring slots add
  # 1.1 MiB).
  _simulate(monkeypatch, 1024)
  with caplog.at_level(logging.INFO, logger="birdnet"):
    session = fake_predict_session(tmp_path, n_workers=None)
  assert session._conf.processing_conf.workers == 3
  decisions = [
    r for r in caplog.records if "n_workers defaulted to 3" in r.getMessage()
  ]
  assert len(decisions) == 1
  assert decisions[0].levelno == logging.INFO
  assert "32 would need" in decisions[0].getMessage()
  assert "after 257 MiB for the parent and 1 producer" in decisions[0].getMessage()


def test_the_sessions_producers_are_kept_back(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  # A second producer leaves (1024 - 386.2) * 0.9 = 574 MiB, two workers.
  _simulate(monkeypatch, 1024)
  with caplog.at_level(logging.INFO, logger="birdnet"):
    session = fake_predict_session(tmp_path, n_workers=None, n_producers=2)
  assert session._conf.processing_conf.workers == 2
  assert any(
    "after 386 MiB for the parent and 2 producers" in r.getMessage()
    for r in caplog.records
  )


def test_an_explicit_count_is_kept_under_the_same_limit(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _simulate(monkeypatch, 1024)
  session = fake_predict_session(tmp_path, n_workers=3)
  assert session._conf.processing_conf.workers == 3


def test_the_default_is_the_core_count_when_memory_is_plentiful(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _simulate(monkeypatch, 10**6)
  session = fake_predict_session(tmp_path, n_workers=None)
  assert session._conf.processing_conf.workers == 32


def test_an_onnx_batch_however_large_keeps_a_worker_per_core(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """One worker with a large batch saves memory, and was 4 % slower on a laptop."""
  from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxBackendFP32V3_0

  _simulate(monkeypatch, 10**6)

  n_workers = memory.default_n_workers(
    backend_type=AcousticOnnxBackendFP32V3_0,
    backend_kwargs={},
    model_path=tmp_path / "model.onnx",
    n_producers=1,
    batch_size=4 * 32,
    prefetch_ratio=1,
    segment_samples=96_000,
  )

  assert n_workers == 32


def _machine(
  monkeypatch: pytest.MonkeyPatch,
  available_mib: int,
  model_mib: float,
  cores: int = 12,
) -> None:
  monkeypatch.setattr(memory, "physical_cores", lambda: cores)
  monkeypatch.setattr(memory, "host_memory_available", lambda: available_mib * _MIB)
  monkeypatch.setattr(memory, "cgroup_memory_available", lambda: None)
  monkeypatch.setattr(memory, "model_bytes", lambda _path: int(model_mib * _MIB))
  monkeypatch.setattr(memory, "uses_mac_gpu", lambda _device: False)


def _default(backend: type, kwargs: dict, segment_samples: int, device: str) -> int:
  return memory.default_n_workers(
    backend_type=backend,  # type: ignore[arg-type]
    backend_kwargs=kwargs,
    model_path=Path("model"),
    n_producers=1,
    batch_size=64,
    prefetch_ratio=1,
    segment_samples=segment_samples,
    device=device,
  )


def test_a_large_batch_costs_a_tflite_session_no_workers(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # A worker runs the 64 rows one by one: 344 MiB with a ring slot for the
  # batch, where 64 rows in the model at once would be 1254 MiB and leave 5.
  _machine(monkeypatch, available_mib=8192, model_mib=49.3)
  kwargs = {backends.TF_BACKEND_LIB_ARG: "tflite"}

  assert _default(AcousticTFBackendFP32V2_4, kwargs, 144_000, "CPU") == 12


@pytest.mark.parametrize(("cores", "n_workers"), [(10, 6), (12, 5)])
def test_an_onnx_worker_is_planned_with_the_threads_its_count_gives_it(
  monkeypatch: pytest.MonkeyPatch, cores: int, n_workers: int
) -> None:
  # 3630 MiB go to the workers, which holds six of one thread each (598 MiB).
  # On 12 cores six workers get two threads and run two rows at once: 613 MiB.
  _machine(monkeypatch, available_mib=4336, model_mib=329.4, cores=cores)

  assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU") == n_workers


def test_on_a_gpu_the_whole_batch_is_planned(monkeypatch: pytest.MonkeyPatch) -> None:
  # 64 rows in the model at once: about 1470 MiB a worker, where a CPU worker
  # with its rows one by one is planned at 551 MiB and 11 of them fit.
  _machine(monkeypatch, available_mib=8192, model_mib=329.4)

  assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "GPU") == 4
  assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU") == 11


def test_the_default_is_decided_after_the_other_arguments_are_checked(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  _simulate(monkeypatch, 1024)
  with caplog.at_level(logging.INFO, logger="birdnet"), pytest.raises(ValueError):
    fake_predict_session(tmp_path, n_workers=None, overlap_duration_s=3.0)
  assert not any("n_workers defaulted" in r.getMessage() for r in caplog.records)


def test_a_cgroup_limit_below_the_hosts_view_decides(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  _simulate(monkeypatch, 10**6)
  monkeypatch.setattr(memory, "cgroup_memory_available", lambda: 1024 * _MIB)
  with caplog.at_level(logging.INFO, logger="birdnet"):
    session = fake_predict_session(tmp_path, n_workers=None)
  assert session._conf.processing_conf.workers == 3
  assert any("(cgroup limit)" in r.getMessage() for r in caplog.records)


def test_a_gpu_gets_the_default_of_the_cpu(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A worker per core, fitted to the host's memory: the device's is not known."""
  _simulate(monkeypatch, 1024)
  monkeypatch.setattr(backends, "mac_machine", lambda: None)
  session = fake_predict_session(tmp_path, n_workers=None, device="GPU:1")
  assert session._conf.processing_conf.workers == 3


@pytest.mark.parametrize("device", ["GPU", "GPU:0"])
def test_a_macs_gpu_gets_one_worker(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
  device: str,
) -> None:
  _simulate(monkeypatch, 10**6)
  monkeypatch.setattr(backends, "mac_machine", lambda: "arm64")
  monkeypatch.setattr(
    memory,
    "estimate_worker_bytes",
    lambda *_a, on_mac_gpu=False, **_k: (700 if on_mac_gpu else 200) * _MIB,
  )
  with caplog.at_level(logging.INFO, logger="birdnet"):
    session = fake_predict_session(tmp_path, n_workers=None, device=device)
  assert session._conf.processing_conf.workers == 1
  decisions = [
    r for r in caplog.records if "n_workers defaulted to 1" in r.getMessage()
  ]
  assert len(decisions) == 1
  assert "about 700 MiB" in decisions[0].getMessage()


def test_a_macs_cpu_keeps_the_default_of_the_cpu(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _simulate(monkeypatch, 10**6)
  monkeypatch.setattr(backends, "mac_machine", lambda: "arm64")
  session = fake_predict_session(tmp_path, n_workers=None)
  assert session._conf.processing_conf.workers == 32


def test_an_explicit_count_is_kept_on_a_macs_gpu(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _simulate(monkeypatch, 10**6)
  monkeypatch.setattr(backends, "mac_machine", lambda: "arm64")
  session = fake_predict_session(tmp_path, n_workers=3, device="GPU")
  assert session._conf.processing_conf.workers == 3


def test_a_device_list_gets_one_worker_for_each_entry(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _simulate(monkeypatch, 10**6)
  session = fake_predict_session(
    tmp_path, n_workers=None, device=["GPU:0", "GPU:1", "CPU"]
  )
  assert session._conf.processing_conf.workers == 3


def test_an_empty_device_list_is_rejected_not_given_a_worker(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _simulate(monkeypatch, 10**6)
  with pytest.raises(ValueError, match=r"length of device list \(0\) must match"):
    fake_predict_session(tmp_path, n_workers=None, device=[])


def test_a_misspelt_device_is_rejected_before_the_default_is_decided(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  _simulate(monkeypatch, 1024)
  with caplog.at_level(logging.INFO, logger="birdnet"), pytest.raises(ValueError):
    fake_predict_session(tmp_path, n_workers=None, device="gpu")
  assert not any("n_workers defaulted" in r.getMessage() for r in caplog.records)
