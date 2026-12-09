import os
import subprocess
import sys

import numpy as np
import pytest

from birdnet.geo.inference.prediction_result import GeoPredictionResult
from birdnet.geo.models.base import GeoModelBase
from birdnet.model_loader import load
from birdnet_tests.helper import (
  ensure_gpu_or_skip,
  ensure_litert_or_skip,
  ensure_onnxruntime_gpu_or_skip,
  ensure_onnxruntime_or_skip,
  ensure_tf_2_20_or_skip,
  ensure_torch_gpu_or_skip,
  ensure_torch_or_skip,
  ensure_v3_0_torch_backend_or_skip,
)

# What the result reports about the call (path, version, coordinates, week) is
# pinned on the fake in geo_models/base_py/test_geo_predict_forwards_its_arguments.py,
# the dtype the session returns in geo_models/inference/session_py/
# test_half_precision.py.

_N_CLASSES = 17_612


def _load(
  backend: str, precision: str = "fp32", library: str = "tflite"
) -> GeoModelBase:
  kwargs: dict = {"precision": precision}
  if backend == "onnx":
    ensure_onnxruntime_or_skip()
  elif backend == "pt":
    ensure_torch_or_skip()
    # Its TorchScript archive is of the 3.0 files' format.
    ensure_v3_0_torch_backend_or_skip()
  elif backend == "pb":
    # TensorFlow 2.16 loads it but cannot run its StableHLO; 2.20 can.
    ensure_tf_2_20_or_skip()
  elif backend == "tf":
    if library == "litert":
      ensure_litert_or_skip()
    kwargs["library"] = library
  return load("geo", "4.0", backend, **kwargs)


_SMOKE_CASES = [
  pytest.param("tf", "CPU", True, id="tf-fp32-half"),
  pytest.param("pb", "CPU", True, id="pb-half"),
  pytest.param("onnx", "CPU", True, marks=pytest.mark.no_tf, id="onnx-fp32-half"),
  pytest.param("pt", "CPU", True, marks=pytest.mark.no_tf, id="pt-half"),
  pytest.param("pt", "GPU", False, marks=pytest.mark.gpu, id="pt-gpu"),
  pytest.param("onnx", "GPU", False, marks=pytest.mark.gpu, id="onnx-gpu"),
]


@pytest.mark.parametrize(("backend", "device", "half_precision"), _SMOKE_CASES)
def test_predict_shape_and_dtype(
  backend: str, device: str, half_precision: bool
) -> None:
  if device == "GPU":
    ensure_gpu_or_skip()
    if backend == "onnx":
      ensure_onnxruntime_gpu_or_skip()
    elif backend == "pt":
      ensure_torch_gpu_or_skip()
  model = _load(backend)

  result = model.predict(
    20, 50, week=1, min_confidence=0.03, half_precision=half_precision, device=device
  )

  assert result.species_probs.shape == (_N_CLASSES,)
  assert result.species_probs.dtype == (np.float16 if half_precision else np.float32)


# --- pb with oneDNN on and off ---

_PREDICT_PB = """
import sys

from birdnet.model_loader import load

device = sys.argv[1]
model = load("geo", "4.0", "pb", precision="fp32")
result = model.predict(20, 50, week=1, min_confidence=0.03, device=device)
print(result.species_probs.shape, result.species_probs.dtype)
"""


def _predict_pb(device: str, onednn_opts: str) -> subprocess.CompletedProcess[str]:
  """In a fresh interpreter: TensorFlow reads the variable once per process."""
  ensure_tf_2_20_or_skip()
  return subprocess.run(
    [sys.executable, "-c", _PREDICT_PB, device],
    env={**os.environ, "TF_ENABLE_ONEDNN_OPTS": onednn_opts},
    capture_output=True,
    text=True,
    timeout=300,
  )


def test_pb_on_cpu_runs_with_onednn_on() -> None:
  # Forced on, so the run does not depend on the runner's CPU; a TensorFlow
  # built without oneDNN ignores the variable.
  out = _predict_pb("CPU", "1")

  assert out.returncode == 0, out.stderr
  assert f"({_N_CLASSES},) float32" in out.stdout.splitlines(), out.stdout


@pytest.mark.gpu
def test_pb_on_gpu_runs_with_onednn_off() -> None:
  ensure_gpu_or_skip()

  out = _predict_pb("GPU", "0")

  assert out.returncode == 0, out.stderr
  assert f"({_N_CLASSES},) float32" in out.stdout.splitlines(), out.stdout


# --- Calibration ---

# Absolute anchors (Ithaca, NY, late January): an abundant winter resident near
# 1, an absent species near 0. Catches squashed outputs and species-list drift,
# which the cross-backend test below cannot when every backend is off together.
# Keyed by sci-name prefix because common names come from the replaceable taxonomy.
_CALIBRATION_LAT = 42.5
_CALIBRATION_LON = -76.45
_CALIBRATION_WEEK = 4
_RESIDENT_PREFIX = "Spinus tristis_"  # American Goldfinch: 0.9352 (fp32)
_ABSENT_PREFIX = "Dromaius novaehollandiae_"  # Emu: 0.0000 (fp32)


def _species_prob(result: GeoPredictionResult, sci_name_prefix: str) -> float:
  species = [str(s) for s in result.species_list]
  matches = [i for i, s in enumerate(species) if s.startswith(sci_name_prefix)]
  assert len(matches) == 1, f"expected exactly one match: {sci_name_prefix}"
  slot = int(np.where(np.asarray(result.species_ids) == matches[0])[0][0])
  return float(np.asarray(result.species_probs)[slot])


@pytest.mark.parametrize(
  ("backend", "precision", "library"),
  [
    pytest.param("onnx", "fp32", None, marks=pytest.mark.no_tf),
    pytest.param("onnx", "fp16", None, marks=pytest.mark.no_tf),
    # 0.9409 for the resident.
    pytest.param("onnx", "int8", None, marks=pytest.mark.no_tf),
    ("pb", "fp32", None),
    pytest.param("pt", "fp32", None, marks=pytest.mark.no_tf),
    ("tf", "fp32", "tflite"),
    ("tf", "fp16", "tflite"),
    pytest.param("tf", "fp32", "litert", marks=pytest.mark.litert),
    pytest.param("tf", "fp16", "litert", marks=pytest.mark.litert),
  ],
)
def test_calibration_anchor_scores(
  backend: str, precision: str, library: str | None
) -> None:
  model = _load(backend, precision, library or "tflite")

  result = model.predict(
    _CALIBRATION_LAT, _CALIBRATION_LON, week=_CALIBRATION_WEEK, min_confidence=0.0
  )

  assert result.model_version == "4.0"
  assert result.model_precision == precision
  resident = _species_prob(result, _RESIDENT_PREFIX)
  absent = _species_prob(result, _ABSENT_PREFIX)
  # Two-sided: logits of a model that lost its sigmoid pass one-sided bounds.
  assert 0.9 < resident <= 1.0, f"resident species scored {resident}"
  assert 0.0 <= absent < 0.01, f"absent species scored {absent}"


# --- Agreement between the backends ---

# A week and a whole year: the tf and pb exports take one row a call, so the
# year also covers the session handing them its 48 weeks one by one.
_PLACES = ((50.83, 12.92, 22), (-33.9, 151.2, None))

# Measured against onnx fp32 on x86-64: 3e-6 for the fp32 files, 1.5e-3 for the
# fp16 ones, 5.5e-2 for int8. The fp32 bound tells an fp16 file from an fp32 one.
_FP32_ATOL = 1e-4
_FP16_ATOL = 1e-2
_INT8_ATOL = 0.2


@pytest.mark.parametrize(
  ("backend", "precision", "library", "atol"),
  [
    pytest.param("pt", "fp32", None, _FP32_ATOL, marks=pytest.mark.no_tf),
    pytest.param("onnx", "fp16", None, _FP16_ATOL, marks=pytest.mark.no_tf),
    pytest.param("onnx", "int8", None, _INT8_ATOL, marks=pytest.mark.no_tf),
    ("pb", "fp32", None, _FP32_ATOL),
    ("tf", "fp32", "tflite", _FP32_ATOL),
    ("tf", "fp16", "tflite", _FP16_ATOL),
    pytest.param("tf", "fp32", "litert", _FP32_ATOL, marks=pytest.mark.litert),
    pytest.param("tf", "fp16", "litert", _FP16_ATOL, marks=pytest.mark.litert),
  ],
)
def test_backend_matches_onnx_fp32(
  backend: str, precision: str, library: str | None, atol: float
) -> None:
  """Same species order, same scores: what catches a lost or doubled sigmoid, a
  species list out of step with the outputs, or a year assembled in another order."""
  reference = _load("onnx")
  model = _load(backend, precision, library or "tflite")

  assert list(model.species_list) == list(reference.species_list)

  for latitude, longitude, week in _PLACES:
    result = model.predict(latitude, longitude, week=week, min_confidence=0.0)
    expected = reference.predict(latitude, longitude, week=week, min_confidence=0.0)
    assert result.week == (-1 if week is None else week)
    np.testing.assert_allclose(
      result.species_probs,
      expected.species_probs,
      rtol=0,
      atol=atol,
      err_msg=f"{backend} {precision} and onnx fp32 disagree at "
      f"({latitude}, {longitude}, week={week})",
    )


@pytest.mark.no_tf
def test_the_year_average_is_the_mean_of_the_weeks() -> None:
  model = _load("onnx")

  with model.predict_session(min_confidence=0.0) as session:
    weeks = np.stack(
      [session.run(50.83, 12.92, week=week).species_probs for week in range(1, 49)]
    )
    year_max = session.run(50.83, 12.92).species_probs
    year_average = session.run(
      50.83, 12.92, year_round_aggregation="average"
    ).species_probs

  np.testing.assert_allclose(year_max, weeks.max(axis=0), rtol=0, atol=1e-6)
  np.testing.assert_allclose(year_average, weeks.mean(axis=0), rtol=0, atol=1e-6)
