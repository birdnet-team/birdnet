"""``n_workers=None`` fits the memory available; an explicit count is untouched."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

import birdnet.acoustic.inference.memory as memory
import birdnet.core.backends as backends
from birdnet.acoustic.models.v2_4.pb import AcousticPBBackendFP32V2_4
from birdnet.acoustic.models.v2_4.tf import AcousticTFBackendFP32V2_4
from birdnet.acoustic.models.v3_0.onnx import (
  AcousticOnnxBackendFP16V3_0,
  AcousticOnnxBackendFP32V3_0,
)
from birdnet.acoustic.models.v3_0.pt import AcousticPTBackendFP32V3_0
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


def test_beyond_12_cores_an_onnx_batch_however_large_keeps_a_worker_per_core(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """One worker's threads are measured on up to 12 cores."""
  from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxBackendFP32V3_0

  _simulate(monkeypatch, 10**6)

  n_workers = memory.default_n_workers(
    backend_type=AcousticOnnxBackendFP32V3_0,
    backend_kwargs={},
    model_path=tmp_path / "model.onnx",
    n_producers=1,
    batch_size=8 * 32,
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


def _default(
  backend: type,
  kwargs: dict,
  segment_samples: int,
  device: str,
  batch_size: int = 64,
  prefetch_ratio: int = 1,
) -> int:
  return memory.default_n_workers(
    backend_type=backend,  # type: ignore[arg-type]
    backend_kwargs=kwargs,
    model_path=Path("model"),
    n_producers=1,
    batch_size=batch_size,
    prefetch_ratio=prefetch_ratio,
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
  # The fit alone: six one-thread workers on 10 cores would become five.
  monkeypatch.setattr(memory, "_ONE_THREAD_SHARE", 0)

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


def _fitted_and_started(
  monkeypatch: pytest.MonkeyPatch, backend: type, device: str = "CPU"
) -> tuple[int, int]:
  """What the memory holds, and what the default starts."""
  started = _default(backend, {}, 96_000, device, batch_size=1)
  monkeypatch.setattr(memory, "_ONE_THREAD_SHARE", 0)
  return _default(backend, {}, 96_000, device, batch_size=1), started


# A 3.0 onnx worker at batch size 1 is planned at 529 MiB with its ring slots,
# so `fitted` workers fit from 588 MiB each plus 257 MiB for the rest.
@pytest.mark.parametrize(
  ("cores", "fitted", "started"),
  [
    (3, 2, 1),
    (4, 3, 2),
    (5, 3, 2),
    (6, 4, 3),
    (8, 5, 4),
    (8, 6, 4),
    (12, 7, 6),
    (12, 8, 6),
    (12, 9, 6),
    (16, 12, 8),
  ],
)
def test_an_onnx_count_that_leaves_a_fifth_of_the_cores_idle_becomes_half_the_cores(
  monkeypatch: pytest.MonkeyPatch, cores: int, fitted: int, started: int
) -> None:
  _machine(monkeypatch, 588 * fitted + 551, model_mib=329.4, cores=cores)

  assert _fitted_and_started(monkeypatch, AcousticOnnxBackendFP32V3_0) == (
    fitted,
    started,
  )


@pytest.mark.parametrize(
  ("cores", "fitted"),
  [(2, 1), (5, 4), (6, 5), (8, 7), (10, 8), (12, 10), (12, 11), (12, 12), (16, 13)],
)
def test_an_onnx_count_of_four_fifths_of_the_cores_or_more_is_kept(
  monkeypatch: pytest.MonkeyPatch, cores: int, fitted: int
) -> None:
  _machine(monkeypatch, 588 * fitted + 551, model_mib=329.4, cores=cores)

  assert _fitted_and_started(monkeypatch, AcousticOnnxBackendFP32V3_0) == (
    fitted,
    fitted,
  )


@pytest.mark.parametrize(("cores", "fitted"), [(8, 3), (8, 4), (12, 5), (12, 6)])
def test_an_onnx_count_of_half_the_cores_or_fewer_is_kept(
  monkeypatch: pytest.MonkeyPatch, cores: int, fitted: int
) -> None:
  """Its workers have two threads or more: 5 x 2 ran 71.5 seg/s, 4 x 3 69.7."""
  _machine(monkeypatch, 588 * fitted + 551, model_mib=329.4, cores=cores)

  assert _fitted_and_started(monkeypatch, AcousticOnnxBackendFP32V3_0) == (
    fitted,
    fitted,
  )


def test_the_fp16_onnx_model_gets_half_the_cores_too(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # An fp16 worker is planned at 578 MiB: eight fit from 5394 MiB, nine from 6036.
  _machine(monkeypatch, available_mib=5700, model_mib=165.0)

  assert _fitted_and_started(monkeypatch, AcousticOnnxBackendFP16V3_0) == (8, 6)


def _same_size_for_every_worker(monkeypatch: pytest.MonkeyPatch) -> None:
  # 8 workers of 200 MiB fit: (2048 - 257) * 0.9 = 1611 MiB.
  _machine(monkeypatch, available_mib=2048, model_mib=1.0)
  monkeypatch.setattr(memory, "estimate_worker_bytes", lambda *_a, **_k: 200 * _MIB)


def test_half_the_cores_is_not_taken_when_its_workers_do_not_fit(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # Six workers with two threads each would need 2400 MiB of the 1611.
  _machine(monkeypatch, available_mib=2048, model_mib=1.0)
  monkeypatch.setattr(
    memory,
    "estimate_worker_bytes",
    lambda *_a, cpu_threads=None, **_k: (200 if cpu_threads == 1 else 400) * _MIB,
  )

  assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", batch_size=1) == 8


def test_half_the_cores_is_taken_when_its_workers_fit(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _same_size_for_every_worker(monkeypatch)

  assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", batch_size=1) == 6


@pytest.mark.parametrize(
  ("backend", "kwargs"),
  [
    (AcousticTFBackendFP32V2_4, {backends.TF_BACKEND_LIB_ARG: "tflite"}),
    (AcousticPTBackendFP32V3_0, {}),
    (AcousticPBBackendFP32V2_4, {}),
  ],
)
def test_the_other_backends_keep_a_count_that_leaves_cores_idle(
  monkeypatch: pytest.MonkeyPatch, backend: type, kwargs: dict
) -> None:
  """tf has one thread per interpreter; 6 x 2 pt workers ran 40.8 seg/s, 7 x 1 43.6."""
  _same_size_for_every_worker(monkeypatch)

  assert _default(backend, kwargs, 96_000, "CPU", batch_size=1) == 8


def test_onnx_on_a_gpu_keeps_a_count_that_leaves_cores_idle(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _same_size_for_every_worker(monkeypatch)

  assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "GPU", batch_size=1) == 8


def test_the_record_names_the_count_that_fits_and_the_one_started(
  monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  _same_size_for_every_worker(monkeypatch)

  with caplog.at_level(logging.INFO, logger="birdnet"):
    _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", batch_size=1)

  [decision] = [r.getMessage() for r in caplog.records if "n_workers" in r.getMessage()]
  assert decision.startswith(
    "n_workers defaulted to 6 (12 would need ~2408 MiB; 8 fit but leave 4 of 12 "
    "cores idle, hence 6 with 2 threads per worker): 2048 MiB available (host);"
  )
  assert "goes to workers of ~200 MiB each" in decision


def test_the_record_gives_the_threads_and_the_size_of_the_worker_that_starts(
  monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  # Two one-thread workers of 210 MiB fit on 3 cores: (800 - 257) * 0.9 = 488 MiB.
  _machine(monkeypatch, available_mib=800, model_mib=1.0, cores=3)
  monkeypatch.setattr(
    memory,
    "estimate_worker_bytes",
    lambda *_a, cpu_threads=None, **_k: (200 + 10 * cpu_threads) * _MIB,
  )

  with caplog.at_level(logging.INFO, logger="birdnet"):
    assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", batch_size=1) == 1

  [decision] = [r.getMessage() for r in caplog.records if "n_workers" in r.getMessage()]
  assert decision.startswith(
    "n_workers defaulted to 1 (3 would need ~632 MiB; 2 fit but leave 1 of 3 "
    "cores idle, hence 1 with 3 threads per worker): 800 MiB available (host);"
  )
  assert "goes to workers of ~230 MiB each" in decision


def test_the_record_of_a_kept_count_names_no_idle_cores(
  monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  # Six workers fit on 12 cores, with two threads each.
  _machine(monkeypatch, 588 * 6 + 551, model_mib=329.4)

  with caplog.at_level(logging.INFO, logger="birdnet"):
    _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", batch_size=1)

  [decision] = [r.getMessage() for r in caplog.records if "n_workers" in r.getMessage()]
  assert decision.startswith("n_workers defaulted to 6 (12 would need ~6336 MiB): ")


def _with_and_without_one_worker(
  monkeypatch: pytest.MonkeyPatch, backend: type, batch_size: int, device: str = "CPU"
) -> tuple[int, int]:
  """What the default starts, and what it starts from the memory alone."""
  started = _default(backend, {}, 96_000, device, batch_size)
  monkeypatch.setattr(memory, "_ONE_WORKER_MAX_CORES", 0)
  return started, _default(backend, {}, 96_000, device, batch_size)


@pytest.mark.parametrize("cores", [2, 4, 8, 12])
def test_onnx_with_eight_rows_per_core_starts_one_worker_where_more_would_fit(
  monkeypatch: pytest.MonkeyPatch, cores: int
) -> None:
  _machine(monkeypatch, available_mib=32_768, model_mib=329.4, cores=cores)

  assert _with_and_without_one_worker(
    monkeypatch, AcousticOnnxBackendFP32V3_0, 8 * cores
  ) == (1, cores)


def test_the_fp16_onnx_model_starts_one_worker_too(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _machine(monkeypatch, available_mib=32_768, model_mib=165.0)

  assert _with_and_without_one_worker(monkeypatch, AcousticOnnxBackendFP16V3_0, 96) == (
    1,
    12,
  )


@pytest.mark.parametrize("cores", [2, 4, 12])
def test_onnx_with_one_row_fewer_keeps_the_count_that_fits(
  monkeypatch: pytest.MonkeyPatch, cores: int
) -> None:
  _machine(monkeypatch, available_mib=32_768, model_mib=329.4, cores=cores)

  assert (
    _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", 8 * cores - 1) == cores
  )


def test_onnx_with_one_ring_slot_keeps_the_count_that_fits(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """With ``prefetch_ratio=0`` one worker and the producer would take turns."""
  _machine(monkeypatch, available_mib=32_768, model_mib=329.4)

  workers = [
    _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", 96, prefetch_ratio=ratio)
    for ratio in (0, 1, 2)
  ]

  assert workers == [12, 1, 1]


@pytest.mark.parametrize("cores", [2, 12])
def test_onnx_with_no_batch_size_keeps_the_count_that_fits(
  monkeypatch: pytest.MonkeyPatch, cores: int
) -> None:
  _machine(monkeypatch, available_mib=32_768, model_mib=329.4, cores=cores)
  batch_size = memory.default_batch_size(AcousticOnnxBackendFP32V3_0, "CPU")

  assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", batch_size) == cores


def test_onnx_on_13_cores_keeps_the_count_that_fits(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _machine(monkeypatch, available_mib=32_768, model_mib=329.4, cores=13)

  assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", 8 * 13) == 13


def test_one_onnx_worker_starts_even_when_it_does_not_fit(
  monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  _machine(monkeypatch, available_mib=300, model_mib=329.4)

  with caplog.at_level(logging.INFO, logger="birdnet"):
    assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", 96) == 1

  [decision] = [r.getMessage() for r in caplog.records if "n_workers" in r.getMessage()]
  assert decision == (
    "n_workers defaulted to 1 (batch size 96 holds 8 segments or more for each of "
    "the 12 cores, which one worker runs on 12 threads): it needs about 727 MiB, "
    "300 MiB available (host)."
  )


def test_the_record_of_one_worker_names_the_cores_of_the_machine(
  monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  _machine(monkeypatch, available_mib=32_768, model_mib=329.4, cores=4)

  with caplog.at_level(logging.INFO, logger="birdnet"):
    assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU", 40) == 1

  [decision] = [r.getMessage() for r in caplog.records if "n_workers" in r.getMessage()]
  assert decision.startswith(
    "n_workers defaulted to 1 (batch size 40 holds 8 segments or more for each of "
    "the 4 cores, which one worker runs on 4 threads): it needs about "
  )


@pytest.mark.parametrize(
  ("backend", "kwargs"),
  [
    (AcousticTFBackendFP32V2_4, {backends.TF_BACKEND_LIB_ARG: "tflite"}),
    (AcousticPTBackendFP32V3_0, {}),
    (AcousticPBBackendFP32V2_4, {}),
  ],
)
def test_the_other_backends_keep_their_count_with_eight_rows_per_core(
  monkeypatch: pytest.MonkeyPatch, backend: type, kwargs: dict
) -> None:
  _machine(monkeypatch, available_mib=10**6, model_mib=50.0)

  assert _default(backend, kwargs, 96_000, "CPU", 96) == 12


def test_onnx_on_a_gpu_keeps_its_count_with_eight_rows_per_core(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _machine(monkeypatch, available_mib=10**6, model_mib=329.4)

  assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "GPU", 96) == 12


def test_an_onnx_device_list_keeps_one_worker_for_each_entry(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _machine(monkeypatch, available_mib=10**6, model_mib=329.4)

  n_workers = memory.default_n_workers(
    backend_type=AcousticOnnxBackendFP32V3_0,
    backend_kwargs={},
    model_path=Path("model"),
    n_producers=1,
    batch_size=96,
    prefetch_ratio=1,
    segment_samples=96_000,
    device=["CPU", "CPU", "CPU"],
  )

  assert n_workers == 3


def test_one_core_is_not_called_one_worker_for_the_batch(
  monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  _machine(monkeypatch, available_mib=32_768, model_mib=329.4, cores=1)

  with caplog.at_level(logging.INFO, logger="birdnet"):
    assert _default(AcousticOnnxBackendFP32V3_0, {}, 96_000, "CPU") == 1

  [decision] = [r.getMessage() for r in caplog.records if "n_workers" in r.getMessage()]
  assert decision.startswith("n_workers defaulted to 1 (one per physical core): ")
