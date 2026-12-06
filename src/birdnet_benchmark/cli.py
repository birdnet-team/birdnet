import json
import logging
import os
import platform
import sys
from argparse import ArgumentParser, Namespace
from collections import OrderedDict
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from pathlib import Path

import numpy as np
import psutil

import birdnet
import birdnet.model_loader
from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats
from birdnet.acoustic.inference.core.prediction.prediction_result import (
  AcousticPredictionResultBase,
)
from birdnet.acoustic.models.base import AcousticModelBase
from birdnet.core.backends import litert_installed, tf_installed
from birdnet.core.start_method import resolve_start_method
from birdnet.globals import (
  ACOUSTIC_MODEL_VERSION_V2_4,
  LIBRARY_TFLITE,
  MODEL_BACKEND_PB,
  MODEL_BACKEND_TF,
  MODEL_PRECISION_FP32,
  MODEL_TYPE_ACOUSTIC,
  VALID_ACOUSTIC_MODEL_VERSIONS,
  VALID_LIBRARY_TYPES,
  VALID_MODEL_BACKENDS,
  VALID_MODEL_PRECISIONS,
)
from birdnet.model_loader import load_perch_v2
from birdnet.utils.local_data import get_benchmark_dir, get_package_version
from birdnet.utils.logging_utils import get_package_logger
from birdnet_benchmark.argparse_helper import (
  ConvertToSetAction,
  parse_float,
  parse_non_empty_or_whitespace,
  parse_non_negative_integer,
  parse_path,
  parse_positive_float,
  parse_positive_integer,
)

CUSTOM_SPECIES = None

NO_SEGMENT_ANALYZED = (
  "birdnet-benchmark: no segment was analyzed, most likely because no input could "
  "be read as audio, so no benchmark statistics were written."
)


def run_benchmark() -> None:
  args: list[str] = sys.argv[1:]
  run_benchmark_from_args(args)


def run_benchmark_from_args(args: list[str]) -> None:
  # faulthandler.enable(file=sys.stderr, all_threads=True)
  logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s (%(levelname)s): %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
  )

  root = get_package_logger()
  root.setLevel(logging.DEBUG)

  os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

  ns: Namespace = build_parser().parse_args(args)
  if ns.workers is None:
    ns.workers = psutil.cpu_count(logical=False) or 4
  run_benchmark_from_ns(ns)


def build_parser() -> ArgumentParser:
  """Return the parser of ``birdnet-benchmark``; building it has no side effects."""
  parser = ArgumentParser(
    prog="birdnet-benchmark",
    description=(
      "Run an acoustic model on audio files and report its throughput and memory use."
    ),
  )

  parser.add_argument(
    "inputs",
    type=parse_path,
    nargs="+",
    metavar="FILE_OR_FOLDER",
    help="input files/folders",
    action=ConvertToSetAction,
  )

  parser.add_argument(
    "-m",
    "--model-version",
    type=str,
    choices=VALID_ACOUSTIC_MODEL_VERSIONS,
    help=(
      "acoustic model version: 2.4 runs on the tf and pb backends, 3.0 also on "
      f"onnx and pt (default: {ACOUSTIC_MODEL_VERSION_V2_4})"
    ),
    default=ACOUSTIC_MODEL_VERSION_V2_4,
  )

  parser.add_argument(
    "-b",
    "--backend",
    type=str,
    choices=VALID_MODEL_BACKENDS,
    help=(
      "backend that runs the model: tf runs on the CPU only, onnx and pt need "
      f"version 3.0 (default: {MODEL_BACKEND_TF})"
    ),
    default=MODEL_BACKEND_TF,
  )

  parser.add_argument(
    "--tf-library",
    type=str,
    choices=VALID_LIBRARY_TYPES,
    help=(
      "interpreter of the tf backend: tflite (part of TensorFlow) or litert (the "
      "ai-edge-litert package); the other backends ignore it "
      f"(default: {LIBRARY_TFLITE})"
    ),
    default=LIBRARY_TFLITE,
  )

  parser.add_argument(
    "--precision",
    type=str,
    choices=VALID_MODEL_PRECISIONS,
    help=(
      "precision of the model file: fp16 exists for the tf and onnx backends, int8 "
      f"only for 2.4 on tf (default: {MODEL_PRECISION_FP32})"
    ),
    default=MODEL_PRECISION_FP32,
  )

  parser.add_argument(
    "-p",
    "--producers",
    type=parse_positive_integer,
    metavar="PRODUCERS",
    help="number of producers which will read the input files (default: 1)",
    default=1,
  )

  parser.add_argument(
    "-w",
    "--workers",
    type=parse_positive_integer,
    metavar="WORKERS",
    help=(
      "number of worker processes that run the model (default: the number of "
      "physical cores, or 4 if it cannot be determined)"
    ),
    default=None,
  )

  parser.add_argument(
    "-k",
    "--top-k",
    type=parse_positive_integer,
    metavar="K",
    help=(
      "number of classes kept per segment, those with the highest scores among the "
      "classes that pass -c (default: 5)"
    ),
    default=5,
  )

  parser.add_argument(
    "-s",
    "--batch-size",
    type=parse_positive_integer,
    metavar="BATCH-SIZE",
    help="number of audio segments per inference call (default: 1)",
    default=1,
  )

  parser.add_argument(
    "--half-precision",
    action="store_true",
    help=(
      "store the scores as float16: the model's outputs are cast after inference, "
      "which itself runs at the precision of the model file (see --precision)"
    ),
    default=False,
  )

  parser.add_argument(
    "-d",
    "--devices",
    type=parse_non_empty_or_whitespace,
    nargs="+",
    metavar="DEVICE",
    help=(
      "device of the workers, such as CPU, GPU, GPU:0 or GPU:1 (GPUs need the pb, "
      "onnx or pt backend): one value for all workers, or one value per worker, in "
      "which case their number must equal --workers; with --use-perch the first "
      "value must be CPU or GPU (default: CPU)"
    ),
    default=["CPU"],
  )

  parser.add_argument(
    "-o",
    "--overlap",
    type=parse_float,
    metavar="OVERLAP",
    help="overlap duration in seconds for audio segments (default: 0, no overlap)",
    default=0.0,
  )

  parser.add_argument(
    "-c",
    "--confidence",
    type=parse_float,
    metavar="THRESHOLD",
    help=(
      "minimum score a class needs in a segment to be reported; with --use-perch "
      "it is a logit, since Perch's outputs are not passed through a sigmoid "
      "(default: 0.1)"
    ),
    default=0.1,
  )

  parser.add_argument(
    "--prefetch-ratio",
    type=parse_non_negative_integer,
    metavar="RATIO",
    help=(
      "batches per worker that the producers may prepare ahead, 0 for none, so the "
      "buffer between producers and workers holds WORKERS * (1 + RATIO) batches "
      "(default: 1)"
    ),
    default=1,
  )

  parser.add_argument(
    "--speed",
    type=parse_positive_float,
    metavar="SPEED",
    help=(
      "factor by which the recordings are sped up before the analysis, so that each "
      "segment covers SPEED times the segment length of a recording (default: 1.0)"
    ),
    default=1.0,
  )

  parser.add_argument(
    "--show-stats",
    type=str,
    choices=["progress", "benchmark"],
    help=(
      "either choice prints a status line about once per second and writes "
      "benchmark_stats.json and benchmark_stats.txt to the acoustic-benchmarks "
      "folder in birdnet's app data folder, replacing the last run's; at the end, "
      "progress prints a short summary; benchmark prints a detailed one and saves "
      "the run's statistics, results and log in a session folder there; statistics "
      "cannot be turned off, since the command reads them (default: benchmark)"
    ),
    default="benchmark",
  )

  parser.add_argument(
    "--use-perch",
    action="store_true",
    help=(
      "benchmark the Perch v2 model instead of a BirdNET model; needs -b pb and "
      "--precision fp32, and ignores -m and --tf-library"
    ),
    default=False,
  )

  return parser


@dataclass
class BenchmarkResultContainer:
  ns: Namespace
  model: AcousticModelBase
  apply_sigmoid: bool
  start_method: str
  output: AcousticPredictionResultBase | None = None
  stats: AcousticProgressStats | None = None


def run_benchmark_from_ns(ns: Namespace) -> None:
  model: AcousticModelBase
  apply_sigmoid = True
  sigmoid_sensitivity: float | None = 1.0
  if ns.use_perch:
    if ns.backend != MODEL_BACKEND_PB:
      raise ValueError(
        "The Perch v2 model is only available with the Protobuf backend."
      )
    if ns.precision != MODEL_PRECISION_FP32:
      raise ValueError("The Perch v2 model only supports 'fp32' precision.")

    first_device = ns.devices[0] if len(ns.devices) > 0 else "CPU"
    model = load_perch_v2(device=first_device)
    # Perch's own defaults: its logits are not made for a sigmoid.
    apply_sigmoid = False
    sigmoid_sensitivity = None
  else:
    load_kwargs: dict[str, str] = {}
    if ns.backend == MODEL_BACKEND_TF:
      load_kwargs["library"] = ns.tf_library
    model = birdnet.model_loader.load(
      MODEL_TYPE_ACOUSTIC,
      ns.model_version,
      ns.backend,
      precision=ns.precision,
      **load_kwargs,
    )

  # Resolved as the session resolves it: the global start method can differ.
  result_container = BenchmarkResultContainer(
    ns, model, apply_sigmoid, resolve_start_method()
  )

  show_stats_fn = partial(show_progress_stats, result_container=result_container)
  result_container.output = model.predict(
    ns.inputs,
    top_k=ns.top_k,
    n_producers=ns.producers,
    n_workers=ns.workers,
    batch_size=ns.batch_size,
    overlap_duration_s=ns.overlap,
    speed=ns.speed,
    default_confidence_threshold=ns.confidence,
    custom_confidence_thresholds=None,
    apply_sigmoid=apply_sigmoid,
    sigmoid_sensitivity=sigmoid_sensitivity,
    custom_species_list=CUSTOM_SPECIES,
    half_precision=ns.half_precision,
    max_audio_duration_min=None,
    show_stats=ns.show_stats,
    device=ns.devices if len(ns.devices) > 1 else ns.devices[0],
    prefetch_ratio=ns.prefetch_ratio,
    progress_callback=show_stats_fn,
    bandpass_fmin=model.get_sig_fmin(),
    bandpass_fmax=model.get_sig_fmax(),
  )

  save_statistics(result_container)


def show_progress_stats(
  info: AcousticProgressStats, result_container: BenchmarkResultContainer
) -> None:
  output_msg_fields = [
    f"MEM: {info.memory_usage_MiB:.0f} M",
    f"BUF: {info.buffer_stats.filled_slots}/{info.buffer_stats.slots}",
    f"P-SPEED: {info.producer_stats.speed_xrt:.0f} xRT "
    f"[{info.producer_stats.speed_seg_per_s:.0f} seg/s]",
    f"P-WAIT: {info.producer_stats.wait_ms:.2f} ms",
    f"P-BATCH: {info.producer_stats.batch_ms:.2f} ms",
    f"P-SEARCH: {info.producer_stats.search_ms:.2f} ms",
    f"P-FLUSH: {info.producer_stats.flush_ms:.2f} ms",
  ]
  if info.worker_stats is not None:
    output_msg_fields.extend(
      [
        f"W-SPEED: {info.worker_stats.speed_xrt:.0f} xRT "
        f"[{info.worker_stats.speed_seg_per_s:.0f} seg/s]",
        f"W-WAIT: {info.worker_stats.wait_ms:.2f} ms",
        f"W-SEARCH: {info.worker_stats.search_ms:.2f} ms",
        f"W-JOB: {info.worker_stats.job_ms:.2f} ms",
        f"W-COPY: {info.worker_stats.copy_ms:.2f} ms",
        f"W-INFER: {info.worker_stats.inference_ms:.2f} ms",
        f"W-ADD: {info.worker_stats.add_ms:.2f} ms",
        f"BUSY: {info.worker_stats.busy}/{info.worker_stats.workers}",
      ]
    )
  else:
    # Only the closing update of a run in which no worker finished a batch.
    output_msg_fields.append("W: no batch analyzed")

  output_msg_fields.extend(
    [
      f"PROG: {info.progress_pct:.1f} %",
      f"ETA: {info.est_remaining_time_hhmmss or '...'}",
      f"Status: {info.finished}",
    ]
  )

  output_msg = "; ".join(output_msg_fields)
  print(output_msg, file=sys.stdout)  # noqa: T201

  if info.finished:
    result_container.stats = info


def save_statistics(result_container: BenchmarkResultContainer) -> None:
  assert result_container.output is not None
  assert result_container.stats is not None
  assert result_container.stats.finished

  ns = result_container.ns
  stats = result_container.stats
  output = result_container.output
  model = result_container.model

  # A run without an analyzed batch closes with none of these.
  if (
    stats.worker_stats is None
    or stats.speed_xrt is None
    or stats.speed_seg_per_s is None
  ):
    print(NO_SEGMENT_ANALYZED, file=sys.stderr)  # noqa: T201
    raise SystemExit(1)

  output_folder = get_benchmark_dir("acoustic", "predictions")

  result_json = OrderedDict()

  input_stats = OrderedDict()
  input_stats["n_files"] = output.input_durations.shape[0]
  input_stats["total_duration"] = str(
    timedelta(seconds=float(np.sum(output.input_durations, dtype=np.float64)))
  )
  input_stats["average_duration"] = str(
    timedelta(seconds=float(output.input_durations.mean()))
  )
  input_stats["min_duration"] = str(
    timedelta(seconds=float(output.input_durations.min()))
  )
  input_stats["max_duration"] = str(
    timedelta(seconds=float(output.input_durations.max()))
  )
  file_formats = ", ".join(sorted({Path(x).suffix[1:].upper() for x in output.inputs}))
  input_stats["file_formats"] = file_formats
  result_json["input"] = input_stats

  params = OrderedDict()
  params["n_producers"] = ns.producers
  params["n_workers"] = ns.workers
  params["batch_size"] = ns.batch_size
  params["overlap_duration_s"] = ns.overlap
  params["speed"] = ns.speed
  params["half_precision"] = ns.half_precision
  params["devices"] = ns.devices
  params["prefetch_ratio"] = ns.prefetch_ratio
  params["top_k"] = ns.top_k
  params["confidence_threshold"] = ns.confidence
  params["apply_sigmoid"] = result_container.apply_sigmoid
  params["sigmoid_sensitivity"] = 1.0 if result_container.apply_sigmoid else None
  params["custom_species"] = CUSTOM_SPECIES
  result_json["params"] = params

  # computer stats
  # hardware stats
  hw_stats = OrderedDict()
  hw_stats["host"] = platform.node()
  hw_stats["cpu"] = platform.processor()
  hw_stats["cpu_physical_cores"] = psutil.cpu_count(logical=False) or -1
  hw_stats["cpu_logical_cores"] = psutil.cpu_count(logical=True) or -1
  hw_stats["ram_GiB"] = psutil.virtual_memory().total / 1024**3
  result_json["hardware"] = hw_stats

  # software stats
  sw_stats = OrderedDict()
  sw_stats["start_method"] = result_container.start_method
  sw_stats["os"] = f"{platform.system()} {platform.release()}"
  sw_stats["python_version"] = platform.python_version()
  sw_stats["python_implementation"] = platform.python_implementation()
  sw_stats["package_version"] = get_package_version()
  sw_stats["tf_available"] = tf_installed()
  sw_stats["litert_available"] = litert_installed()
  result_json["software"] = sw_stats

  # model stats
  model_stats = OrderedDict()
  model_stats["path"] = str(model.model_path.absolute())
  model_stats["type"] = MODEL_TYPE_ACOUSTIC
  model_stats["version"] = model.get_version()
  model_stats["n_species"] = model.n_species
  model_stats["sig_fmin"] = model.get_sig_fmin()
  model_stats["sig_fmax"] = model.get_sig_fmax()
  model_stats["sample_rate"] = model.get_sample_rate()
  model_stats["segment_size_s"] = model.get_segment_size_s()
  model_stats["segment_size_samples"] = model.get_segment_size_samples()
  model_stats["is_custom"] = model.is_custom_model
  model_stats["sigmoid_sensitivity"] = 1.0
  result_json["model"] = model_stats

  # backend stats
  backend_stats = OrderedDict()
  backend_stats["type"] = model.backend_type.name()
  backend_stats["precision"] = model._backend_type.precision()
  backend_stats["supports_encoding"] = model._backend_type.supports_encoding()
  backend_stats["custom_kwargs"] = model.backend_kwargs
  result_json["backend"] = backend_stats

  # processing stats
  proc_stats = OrderedDict()
  proc_stats["wall_time_s"] = stats.wall_time_s
  proc_stats["wall_time_hhmmss"] = str(timedelta(seconds=stats.wall_time_s))
  proc_stats["speed_xrt"] = stats.speed_xrt
  proc_stats["speed_rtf"] = 1 / stats.speed_xrt
  proc_stats["speed_seg_per_s"] = stats.speed_seg_per_s
  proc_stats["cpu_usage_max_pct"] = stats.cpu_usage_max_pct
  proc_stats["memory_usage_max_MiB"] = stats.memory_usage_max_MiB
  proc_stats["processed_segments"] = stats.processed_segments
  proc_stats["processed_batches"] = stats.processed_batches

  proc_buffer = OrderedDict()
  proc_buffer["n_slots"] = stats.buffer_stats.slots
  proc_buffer["median_filled_slots"] = stats.buffer_stats.filled_slots
  proc_buffer["median_busy_slots"] = stats.buffer_stats.busy_slots
  proc_buffer["median_preloaded_slots"] = stats.buffer_stats.preloaded_slots
  proc_buffer["median_free_slots"] = stats.buffer_stats.free_slots
  proc_stats["buffer"] = proc_buffer

  proc_prod = OrderedDict()
  proc_prod["speed_xrt"] = stats.producer_stats.speed_xrt
  proc_prod["speed_rtf"] = 1 / stats.producer_stats.speed_xrt
  proc_prod["speed_seg_per_s"] = stats.producer_stats.speed_seg_per_s
  proc_prod["median_wait_ms"] = stats.producer_stats.wait_ms
  proc_prod["median_batch_ms"] = stats.producer_stats.batch_ms
  proc_prod["median_search_ms"] = stats.producer_stats.search_ms
  proc_prod["median_flush_ms"] = stats.producer_stats.flush_ms
  proc_stats["producer"] = proc_prod

  proc_worker = OrderedDict()
  proc_worker["speed_xrt"] = stats.worker_stats.speed_xrt
  proc_worker["speed_rtf"] = 1 / stats.worker_stats.speed_xrt
  proc_worker["speed_seg_per_s"] = stats.worker_stats.speed_seg_per_s
  # proc_worker["speed_min_per_s"] = stats.worker_stats.speed_seg_per_s
  proc_worker["median_wait_ms"] = stats.worker_stats.wait_ms
  proc_worker["median_search_ms"] = stats.worker_stats.search_ms
  proc_worker["median_job_ms"] = stats.worker_stats.job_ms
  proc_worker["median_copy_ms"] = stats.worker_stats.copy_ms
  proc_worker["median_inference_ms"] = stats.worker_stats.inference_ms
  proc_worker["median_add_ms"] = stats.worker_stats.add_ms
  proc_worker["median_busy"] = stats.worker_stats.busy
  proc_stats["worker"] = proc_worker
  result_json["processing"] = proc_stats

  output_stats = OrderedDict()
  output_stats["memory_size_MiB"] = output.memory_size_MiB
  output_stats["n_unprocessable_inputs"] = len(output.unprocessable_inputs)
  result_json["output"] = output_stats

  stats_json_path = output_folder / "benchmark_stats.json"
  with stats_json_path.open("w", encoding="utf8") as f:
    json.dump(result_json, f, indent=2)
  print(f"Saved benchmark statistics to: {stats_json_path.absolute()}")  # noqa: T201

  summary = (
    f"-------------------------------\n"
    f"------ Benchmark summary ------\n"
    f"-------------------------------\n"
    # f"Start time: {bmm.time_begin}\n"
    # f"End time:   {bmm.time_end}\n"
    f"Wall time:  {proc_stats['wall_time_hhmmss']}\n"
    f"Input: {input_stats['n_files']} file(s) ({input_stats['file_formats']})\n"
    f"  Total duration: {input_stats['total_duration']}\n"
    f"  Average duration: {input_stats['average_duration']}\n"
    f"  Minimum duration (single file): {input_stats['min_duration']}\n"
    f"  Maximum duration (single file): {input_stats['max_duration']}\n"
    f"Producer(s): {params['n_producers']}\n"
    f"Buffer: {proc_buffer['median_filled_slots']:.1f}/{proc_buffer['n_slots']} "
    "filled slots (median)\n"
    f"Busy workers: {proc_worker['median_busy']:.1f}/{params['n_workers']} (median)\n"
    f"  Median wait time for next batch: {proc_worker['median_wait_ms']:.3f} ms\n"
    f"Memory usage:\n"
    f"  Program: {proc_stats['memory_usage_max_MiB']:.2f} M (total max)\n"
    # f"  Buffer: {bmm.mem_shm_size_total_MiB:.2f} M (shared memory)\n"
    f"  Result: {output_stats['memory_size_MiB']:.2f} M (NumPy)\n"
    f"Performance:\n"
    f"  {proc_stats['speed_xrt']:.0f} x real-time (RTF: {proc_stats['speed_rtf']:.8f})\n"  # noqa: E501
    f"  {proc_stats['speed_seg_per_s']:.0f} segments/s\n"
    f"Worker performance:\n"
    f"  {proc_worker['speed_xrt']:.0f} x real-time (RTF: {proc_worker['speed_rtf']:.8f})\n"  # noqa: E501
    f"  {proc_worker['speed_seg_per_s']:.0f} segments/s\n"
  )

  stats_human_readable_out = output_folder / "benchmark_stats.txt"
  stats_human_readable_out.write_text(summary, encoding="utf8")
  print(f"Saved benchmark statistics to: {stats_human_readable_out.absolute()}")  # noqa: T201

  return
  # print("Saving result using internal format (.npz)...")
  # result.save(result_npz)
  # saved_files = [result_npz]
  # saved_files += strategy.save_results_extra(result, benchmark_run_dir, prepend)

  # summary += (
  #   f"-------------------------------\n"
  #   f"Benchmark folder:\n"
  #   f"  {benchmark_run_dir.absolute()}\n"
  #   f"Statistics results written to:\n"
  #   f"  {stats_human_readable_out.absolute()}\n"
  #   f"  {stats_out_json.absolute()}\n"
  #   f"  {all_sessions_meta_df_out.absolute()}\n"
  #   f"Prediction results written to:\n"
  # )
  # for saved_file in saved_files:
  #   summary += f"  {saved_file.absolute()}\n"
  # summary += (
  #   f"Session log file:\n  {resources.logging_resources.session_log_file.absolute()}\n"  # noqa: E501
  # )
