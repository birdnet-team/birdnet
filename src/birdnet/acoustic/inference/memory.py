"""The memory budget behind the default worker count.

Every worker is its own process that imports its runtime and loads its own copy
of the model (the start method is ``spawn`` by default on every platform), so
peak memory grows with the worker count while the physical core count, the old
default, says nothing about what fits. The estimate a session plans with is

  peak ~ parent + n_producers * producer
         + n_workers * (worker + (1 + prefetch_ratio) * slot)
  slot = batch_size * segment_samples * 4 bytes          (the audio ring)
  producer = producer_base + 2 * slot                    (the batch it builds)
  worker = runtime + model_factor * model_bytes + rows * per_segment + rest
  rows = the rows of a batch that are in the model at the same time
  rest = slot where rows < batch_size       (its growth with the batch size)

with ``runtime``, ``model_factor`` and ``per_segment`` per backend from
``_WORKER_COSTS`` and ``rows`` from ``rows_at_once``, which depends on the
threads a worker gets and so on the worker count itself.
``n_workers=None`` becomes the largest count whose peak fits
90 % of the memory available to this process after the reserve for the parent
and the producers, capped at the physical core count and never below one; an
explicit ``n_workers`` is taken as given. A Mac's GPU gets one worker. The onnx
backend on a CPU starts half the cores' count where the fitting count has one
thread per worker and uses less than ``_ONE_THREAD_SHARE`` of the cores, and one
worker for a batch of ``_ONE_WORKER_ROWS_PER_CORE`` segments per core or more on
up to ``_ONE_WORKER_MAX_CORES`` cores, unless ``prefetch_ratio`` is 0.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import psutil

from birdnet.core.backends import (
  TF_BACKEND_LIB_ARG,
  OnnxBackend,
  PBBackend,
  TFBackend,
  TorchBackend,
  VersionedAcousticBackendProtocol,
  VersionedBackendProtocol,
  cpu_threads_per_worker,
  uses_mac_gpu,
)
from birdnet.globals import LIBRARY_LITERT, MODEL_PRECISION_FP16
from birdnet.utils.logging_utils import get_logger_for_package

_LOGGER = get_logger_for_package(__name__)

_MIB = 2**20
_CGROUP_ROOT = Path("/sys/fs/cgroup")
_PROC_SELF_CGROUP = Path("/proc/self/cgroup")
# cgroup v1 reports "no limit" as a number near 2**63.
_CGROUP_V1_NO_LIMIT = 2**60
# Kept back for the parent process and the performance tracker. Peak working set
# in the setup below: the parent grows 1-2 MiB during a run (57 MiB with
# show_stats="benchmark") and the tracker takes 46 MiB; the rest is for the queue
# readers' buffers and the first growth steps of the result tensor, which can
# outgrow this on a large corpus.
_PARENT_RESERVE_BYTES = 128 * _MIB
# Kept back per producer, on top of the batch it builds. Peak working set of one
# producer at batch_size=1, Windows 11, spawn, Python 3.13, numpy 2.5, scipy
# 1.18, 14 logical cores, n_workers=1, 2.4 tf/pb and 3.0 tf/onnx alike: 45 MiB
# reading at the model's rate, 111 MiB when it resamples (scipy); its commit is
# 31 and 86 MiB (2.4 tf, 3.0 onnx). Not measured: Linux, macOS, array inputs.
_PRODUCER_RESERVE_BYTES = 128 * _MIB
# Ring slots a producer holds privately while it builds a batch: the stacked
# batch and the resample temporaries. Measured 1.2 slots of growth from batch
# size 1 to 256 in the setup above, resampling or not, and 2.0 slots on Linux
# from 1 to 64, 256 and 512 (max RssAnon; 2.4 from 25 MiB, 3.0 from 73 MiB).
_PRODUCER_SLOTS = 2.0
# The estimates below are up to 5 % under the largest measured worker.
_PLANNING_FRACTION = 0.9


@dataclass(frozen=True)
class WorkerCost:
  runtime_bytes: int
  model_factor: float
  per_segment_bytes: int

  def estimate(self, model_bytes: int, batch_size: int) -> int:
    return int(
      self.runtime_bytes
      + self.model_factor * model_bytes
      + batch_size * self.per_segment_bytes
    )


# Max RssAnon of one worker, Linux x86_64, spawn, Python 3.13, TensorFlow 2.21,
# LiteRT 2.4, fp32 models, 12 workers on 12 cores at batch size 1. With XNNPACK,
# which keeps its own packed copy of the weights: tflite 304 MiB for 2.4 (49 MiB
# model) and 579 MiB for 3.0 (328 MiB model), litert 99 and 374 MiB; onnx 3.0
# 544 MiB (329 MiB model, onnxruntime 1.32). With onnxruntime 1.24: pb 2.4
# ~700 MiB (56 MiB model) and pb 3.0 ~1800 MiB (520 MiB model); batch 8 added
# 12-18 MiB per segment. An int8 file (2.4, 39 MiB) held less than its estimate:
# 246 MiB on tflite, 42 on litert. By batch size, one thread: pb 2.4 891 MiB at
# 16 and 1714 at 64; onnx 3.0 with 12 threads 631 MiB at 8 and 696 at 11; pt 3.0
# (329 MiB model, torch 2.15) with one thread 730 MiB up to 64 and 761 at 256,
# with 3 threads 799 at 3 and 860 at 256, with 12 threads 925 at 8, 989 at 12
# and 1159 at 256. Not measured: Perch V2 and GPU devices.
# "other" is any backend outside this module's classes, such as the test stub.
_WORKER_COSTS: dict[str, WorkerCost] = {
  "tflite": WorkerCost(235 * _MIB, 1.2, 15 * _MIB),
  "litert": WorkerCost(60 * _MIB, 1.2, 15 * _MIB),
  "pb": WorkerCost(550 * _MIB, 2.4, 18 * _MIB),
  "onnx": WorkerCost(150 * _MIB, 1.1, 15 * _MIB),
  "pt": WorkerCost(300 * _MIB, 1.2, 30 * _MIB),
  "other": WorkerCost(30 * _MIB, 1.2, 15 * _MIB),
}

# A worker of a half-precision model holds more than one of the full-precision
# model, from a file of half the size. In the setup above: tflite 396 MiB for
# 2.4 (25 MiB file) and 607 MiB for 3.0 (164 MiB file), litert 194 and 403 MiB,
# onnx 3.0 573 MiB (166 MiB file).
_FP16_WORKER_COSTS: dict[str, WorkerCost] = {
  "tflite": WorkerCost(345 * _MIB, 1.6, 15 * _MIB),
  "litert": WorkerCost(145 * _MIB, 1.5, 15 * _MIB),
  "onnx": WorkerCost(150 * _MIB, 2.5, 15 * _MIB),
}

# TensorFlow's interpreter holds the model file in private memory on Windows.
# Unique set per worker there (Windows 11, TensorFlow 2.21, 12 workers): 900 MiB
# for 3.0 and 340 MiB for 2.4, where a LiteRT worker holds 380 and 100 MiB.
_TFLITE_FILE_COPIES_ON_WINDOWS = 1.0

# A worker that does not have all rows of a batch in the model at once still
# grows with the batch size when it predicts, by up to half a ring slot in the
# setup above: tflite 2.4 from 305 MiB at batch size 1 to 359 at 256 and 409 at
# 512, onnx 3.0 with two threads from 545 to 638 at 512.
_BATCH_SLOTS = 1.0

# A worker on a GPU has the whole batch in the model. What a pt worker holds in
# host memory there is not measured.
_GPU_WORKER_COSTS: dict[str, WorkerCost] = {
  "pt": WorkerCost(300 * _MIB, 1.2, 15 * _MIB),
}

# A Mac's GPU shares the host's memory. One onnx worker on CoreML peaked at 603,
# 705 and 842 MiB at batch size 1, 8 and 16 (3.0 fp32, M1).
_MAC_GPU_WORKER_COSTS: dict[str, WorkerCost] = {
  "onnx": WorkerCost(240 * _MIB, 1.1, 14 * _MIB),
}

# 3.0 fp32 onnx on CoreML on an M1 ran 96, 138 and 129 times real time at batch
# size 1, 8 and 16.
_MAC_GPU_BATCH_SIZE = 8

# An onnx worker count above half the cores has one thread per worker and
# leaves the other cores idle. Half the cores' count with two threads each ran
# 24 % faster than 4 workers on 6 equal cores and level with 5, 4 to 7 % faster
# than 5 workers on 4 P + 4 E cores and 1 to 3 % slower than 6 (acoustic 3.0).
_ONE_THREAD_SHARE = Fraction(4, 5)

# One onnx worker with every core as a thread runs a row of the batch on each,
# on one copy of the model. From this many rows per core it ran 3 % behind a
# worker per core with the same batch on 4 cores, level on 4 P + 4 E and 6 %
# ahead on 12 (76.5 seg/s in 0.7 GiB against 72.0 in 6.1); with 4 rows per core
# it was 6 % behind on 4 cores (acoustic 3.0).
_ONE_WORKER_ROWS_PER_CORE = 8
# Not measured on more cores, where the one copy of the weights would also lie
# in the memory of one NUMA node.
_ONE_WORKER_MAX_CORES = 12


def _read_int(path: Path) -> int | None:
  try:
    text = path.read_text().strip()
  except (OSError, ValueError):
    return None
  if text == "max":
    return None
  try:
    return int(text)
  except ValueError:
    return None


def _read_stat(path: Path, key: str) -> int:
  try:
    for line in path.read_text().splitlines():
      name, _, value = line.partition(" ")
      if name == key:
        return int(value)
  except (OSError, ValueError):
    pass
  return 0


def cgroup_memory_available(
  cgroup_root: Path = _CGROUP_ROOT, proc_self_cgroup: Path = _PROC_SELF_CGROUP
) -> int | None:
  """Bytes left under the tightest cgroup memory limit, ``None`` without one.

  Page cache counts as free, since the kernel reclaims it before it kills;
  shared memory, which it cannot reclaim, does not. A container whose
  ``/proc/self/cgroup`` names a path the mounted hierarchy does not have (the
  mount is the container's own cgroup) is read at the mount root.
  """
  try:
    lines = proc_self_cgroup.read_text().splitlines()
  except (OSError, ValueError):
    return None
  available: int | None = None

  def narrow(limit: int, used: int) -> None:
    nonlocal available
    left = max(0, limit - max(0, used))
    available = left if available is None else min(available, left)

  for line in lines:
    _, _, rest = line.partition(":")
    controllers, _, path = rest.partition(":")
    rel = path.strip("/")
    if controllers == "":
      base = cgroup_root / rel if rel else cgroup_root
      # A path the mount does not have (a container's own cgroup mounted as
      # the root) is harmless: the walk ends at the mount root either way.
      for d in (base, *base.parents):
        limit = _read_int(d / "memory.max")
        if limit is not None:
          stat = d / "memory.stat"
          cache = _read_stat(stat, "file") - _read_stat(stat, "shmem")
          narrow(limit, (_read_int(d / "memory.current") or 0) - cache)
        if d == cgroup_root:
          break
    elif "memory" in controllers.split(","):
      d = cgroup_root / "memory" / rel if rel else cgroup_root / "memory"
      if not d.is_dir():
        d = cgroup_root / "memory"
      stat = d / "memory.stat"
      limits = [
        _read_int(d / "memory.limit_in_bytes"),
        _read_stat(stat, "hierarchical_memory_limit") or None,
      ]
      real = [lim for lim in limits if lim is not None and lim < _CGROUP_V1_NO_LIMIT]
      if real:
        cache = _read_stat(stat, "total_cache") - _read_stat(stat, "total_shmem")
        narrow(min(real), (_read_int(d / "memory.usage_in_bytes") or 0) - cache)
  return available


def host_memory_available() -> int:
  return int(psutil.virtual_memory().available)


def available_memory() -> tuple[int, str]:
  """What this process may still allocate, and which view set it."""
  host = host_memory_available()
  cgroup = cgroup_memory_available()
  if cgroup is not None and cgroup < host:
    return cgroup, "cgroup limit"
  return host, "host"


def available_memory_bytes() -> int:
  return available_memory()[0]


def physical_cores() -> int:
  return psutil.cpu_count(logical=False) or 1


def model_bytes(model_path: Path) -> int:
  """Size of the model on disk: one file, or every file of a SavedModel directory."""
  try:
    if model_path.is_dir():
      return sum(p.stat().st_size for p in model_path.rglob("*") if p.is_file())
    return model_path.stat().st_size
  except OSError:
    return 0


def cost_key(
  backend_type: type[VersionedBackendProtocol], backend_kwargs: dict[str, Any]
) -> str:
  if issubclass(backend_type, PBBackend):
    return "pb"
  if issubclass(backend_type, TFBackend):
    litert = backend_kwargs.get(TF_BACKEND_LIB_ARG) == LIBRARY_LITERT
    return "litert" if litert else "tflite"
  if issubclass(backend_type, OnnxBackend):
    return "onnx"
  if issubclass(backend_type, TorchBackend):
    return "pt"
  return "other"


def default_batch_size(
  backend_type: type[VersionedAcousticBackendProtocol], device: str | list[str]
) -> int:
  """The batch size for ``batch_size=None``."""
  if not uses_mac_gpu(device):
    return 1
  limit = backend_type.max_batch_size()
  return _MAC_GPU_BATCH_SIZE if limit is None else min(limit, _MAC_GPU_BATCH_SIZE)


def rows_at_once(
  backend_type: type[VersionedBackendProtocol], batch_size: int, cpu_threads: int
) -> int:
  """How many rows of a batch a CPU worker has in the model at the same time.

  A tflite worker runs them one by one. An onnx worker runs a batch with fewer
  rows than it has threads as one, and of a larger one a row on every thread. A
  pt worker runs every row in a call of its own, one on every thread.
  """
  if issubclass(backend_type, TFBackend) and backend_type.runs_rows_one_by_one():
    return 1
  if issubclass(backend_type, (OnnxBackend, TorchBackend)):
    return min(batch_size, cpu_threads)
  return batch_size


def estimate_worker_bytes(
  backend_type: type[VersionedBackendProtocol],
  backend_kwargs: dict[str, Any],
  model_bytes: int,
  batch_size: int,
  on_mac_gpu: bool = False,
  platform: str = sys.platform,
  cpu_threads: int | None = None,
  slot_bytes: int = 0,
) -> int:
  """Peak private memory of one worker: runtime import, model, one batch.

  With the ``cpu_threads`` of a CPU worker the batch counts by its rows in the
  model at once, plus ``_BATCH_SLOTS`` of ``slot_bytes`` where those are fewer
  than the batch. Without them the whole batch is in the model, as on a GPU.
  """
  key = cost_key(backend_type, backend_kwargs)
  cost = _WORKER_COSTS[key]
  if backend_type.precision() == MODEL_PRECISION_FP16:
    cost = _FP16_WORKER_COSTS.get(key, cost)
  rows = batch_size
  if cpu_threads is not None and not on_mac_gpu:
    rows = rows_at_once(backend_type, batch_size, cpu_threads)
  else:
    cost = _GPU_WORKER_COSTS.get(key, cost)
  if on_mac_gpu:
    cost = _MAC_GPU_WORKER_COSTS.get(key, cost)
  estimate = cost.estimate(model_bytes, rows)
  if rows < batch_size:
    estimate += int(_BATCH_SLOTS * slot_bytes)
  if key == "tflite" and platform == "win32":
    estimate += int(_TFLITE_FILE_COPIES_ON_WINDOWS * model_bytes)
  return estimate


def per_worker_bytes(worker_bytes: int, slot_bytes: int, prefetch_ratio: int) -> int:
  """A worker and the ring slots it brings with it."""
  return worker_bytes + (1 + prefetch_ratio) * slot_bytes


def reserve_bytes(n_producers: int, slot_bytes: int) -> int:
  """Kept back from the workers' budget: the parent and every producer."""
  producer = _PRODUCER_RESERVE_BYTES + int(_PRODUCER_SLOTS * slot_bytes)
  return _PARENT_RESERVE_BYTES + n_producers * producer


def fit_n_workers(
  *,
  n_cores: int,
  available_bytes: int,
  n_producers: int,
  worker_bytes: int,
  slot_bytes: int,
  prefetch_ratio: int,
) -> int:
  """The largest worker count up to ``n_cores`` whose estimated peak fits."""
  per_worker = per_worker_bytes(worker_bytes, slot_bytes, prefetch_ratio)
  reserve = reserve_bytes(n_producers, slot_bytes)
  budget = int((available_bytes - reserve) * _PLANNING_FRACTION)
  fitting = budget // per_worker if per_worker > 0 else n_cores
  return max(1, min(n_cores, int(fitting)))


def default_n_workers(
  *,
  backend_type: type[VersionedBackendProtocol],
  backend_kwargs: dict[str, Any],
  model_path: Path,
  n_producers: int,
  batch_size: int,
  prefetch_ratio: int,
  segment_samples: int,
  device: str | list[str] = "CPU",
) -> int:
  """The worker count for ``n_workers=None``, logged with its reasons at INFO."""
  if isinstance(device, list):
    _LOGGER.info(
      f"n_workers defaulted to {len(device)}: one for each entry of the device list."
    )
    # An empty list is left for the device validation to name.
    return max(1, len(device))
  n_cores = physical_cores()
  available, source = available_memory()
  model = model_bytes(model_path)
  if uses_mac_gpu(device):
    # A second onnx worker ran 12 % faster on an M1, for twice the memory.
    worker = estimate_worker_bytes(
      backend_type, backend_kwargs, model, batch_size, on_mac_gpu=True
    )
    _LOGGER.info(
      f"n_workers defaulted to 1 (one for the Mac's GPU): it needs about "
      f"{worker // _MIB} MiB, {available // _MIB} MiB available ({source})."
    )
    return 1
  slot = batch_size * segment_samples * 4
  # With a single ring slot the producer and the one worker take turns: 73 seg/s
  # against 76 with two slots (12 cores, batch size 96).
  if (
    issubclass(backend_type, OnnxBackend)
    and "GPU" not in device
    and 2 <= n_cores <= _ONE_WORKER_MAX_CORES
    and batch_size >= _ONE_WORKER_ROWS_PER_CORE * n_cores
    and prefetch_ratio >= 1
  ):
    worker = estimate_worker_bytes(
      backend_type,
      backend_kwargs,
      model,
      batch_size,
      cpu_threads=n_cores,
      slot_bytes=slot,
    )
    _LOGGER.info(
      f"n_workers defaulted to 1 (batch size {batch_size} holds "
      f"{_ONE_WORKER_ROWS_PER_CORE} segments or more for each of the {n_cores} "
      f"cores, which one worker runs on {n_cores} threads): it needs about "
      f"{worker // _MIB} MiB, {available // _MIB} MiB available ({source})."
    )
    return 1

  def worker_of(n_workers: int) -> int:
    threads = None if "GPU" in device else cpu_threads_per_worker(n_workers, n_cores)
    return estimate_worker_bytes(
      backend_type,
      backend_kwargs,
      model,
      batch_size,
      cpu_threads=threads,
      slot_bytes=slot,
    )

  def fits(n_workers: int) -> bool:
    return n_workers <= fit_n_workers(
      n_cores=n_workers,
      available_bytes=available,
      n_producers=n_producers,
      worker_bytes=worker_of(n_workers),
      slot_bytes=slot,
      prefetch_ratio=prefetch_ratio,
    )

  # Fewer workers get more threads each, which can make each of them larger.
  n_workers = n_cores
  while n_workers > 1 and not fits(n_workers):
    n_workers -= 1
  at_cores = n_cores * per_worker_bytes(worker_of(n_cores), slot, prefetch_ratio)
  decision = (
    "one per physical core"
    if n_workers == n_cores
    else f"{n_cores} would need ~{at_cores // _MIB} MiB"
  )
  half = n_cores // 2
  if (
    issubclass(backend_type, OnnxBackend)
    and "GPU" not in device
    and half < n_workers < _ONE_THREAD_SHARE * n_cores
    and fits(half)
  ):
    decision += (
      f"; {n_workers} fit but leave {n_cores - n_workers} of {n_cores} cores "
      f"idle, hence {half} with {cpu_threads_per_worker(half, n_cores)} threads "
      f"per worker"
    )
    n_workers = half
  per_worker = per_worker_bytes(worker_of(n_workers), slot, prefetch_ratio)
  producers = "1 producer" if n_producers == 1 else f"{n_producers} producers"
  _LOGGER.info(
    f"n_workers defaulted to {n_workers} ({decision}): {available // _MIB} MiB "
    f"available ({source}); {_PLANNING_FRACTION * 100:.0f} % of what is left "
    f"after {reserve_bytes(n_producers, slot) // _MIB} MiB for the parent and "
    f"{producers} goes to workers of ~{per_worker // _MIB} MiB each "
    f"({cost_key(backend_type, backend_kwargs)} backend, {model // _MIB} MiB "
    f"model, batch size {batch_size}, "
    f"{1 + prefetch_ratio} ring slots of {slot / _MIB:.1f} MiB)."
  )
  return n_workers
