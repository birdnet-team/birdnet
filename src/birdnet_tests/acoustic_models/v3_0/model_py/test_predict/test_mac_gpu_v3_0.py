"""The 3.0 onnx model on the GPU of a Mac with Apple silicon, through CoreML.

Skipped anywhere else. What CoreML and macOS store for the model goes to a folder
of this run, which is removed at the end: 1 GB for each batch size, so every test
runs at the default of eight, and 1 GB more for the model that is mended.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from birdnet.acoustic.inference.core.prediction.prediction_result import (
  AcousticPredictionResultBase,
)
from birdnet.acoustic.models.v3_0.model import AcousticModelV3_0
from birdnet.core import backends, coreml
from birdnet_tests.acoustic_models.v3_0.model_py.conftest import (
  load_v3_0,
  onnx_fp32_encoding,
  onnx_fp32_prediction,
)
from birdnet_tests.helper import (
  assert_encoding_result_is_close,
  assert_prediction_result_is_close,
  ensure_onnxruntime_or_skip,
)
from birdnet_tests.test_files import TEST_FILE_LONG, TEST_FILE_SHORT

pytestmark = [pytest.mark.gpu, pytest.mark.no_tf]

# The largest differences to the CPU on an M1 (macOS 15.1, onnxruntime 1.27) were
# 2.3e-5 for the scores and 9.2e-5 for the embeddings.
_SCORE_BOUNDS = {"max_abs_diff": 1e-4, "mean_abs_diff": 1e-5}
_EMBEDDING_BOUND = 5e-4


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
  ensure_onnxruntime_or_skip()
  import onnxruntime

  if (
    not backends.on_apple_silicon()
    or coreml.COREML_PROVIDER not in onnxruntime.get_available_providers()
  ):
    pytest.skip("no Mac with Apple silicon and CoreML")
  root = tmp_path_factory.mktemp("mac_gpu")
  (root / "home" / "Library" / "Caches").mkdir(parents=True)
  with pytest.MonkeyPatch.context() as patch:
    # Where macOS keeps its own copy of a model, for the processes started here.
    patch.setenv("CFFIXED_USER_HOME", str(root / "home"))
    patch.setattr(coreml, "get_birdnet_app_data_folder", lambda: root / "data")
    try:
      yield root
    finally:
      shutil.rmtree(root, ignore_errors=True)


def _predict(
  model: AcousticModelV3_0, file: Path, **kwargs: object
) -> AcousticPredictionResultBase:
  with model.predict_session(
    top_k=None,
    default_confidence_threshold=-float("inf"),
    **kwargs,  # type: ignore[arg-type]
  ) as session:
    return session.run(file)


@pytest.mark.usefixtures("stores")
def test_a_short_batch_gets_the_scores_of_the_cpu() -> None:
  """Three segments, run as one batch of eight."""
  model = load_v3_0("onnx")

  with model.predict_session(
    top_k=None, default_confidence_threshold=-float("inf"), device="GPU"
  ) as session:
    processing = session._conf.processing_conf
    result = session.run(TEST_FILE_SHORT)

  assert (processing.workers, processing.batch_size) == (1, 8)
  assert_prediction_result_is_close(result, onnx_fp32_prediction(), **_SCORE_BOUNDS)


@pytest.mark.usefixtures("stores")
def test_full_batches_get_the_scores_of_the_cpu() -> None:
  """Forty segments: five batches of eight."""
  model = load_v3_0("onnx")

  result = _predict(model, TEST_FILE_LONG, device="GPU")

  assert result.species_probs.shape[1] == 40
  assert_prediction_result_is_close(
    result, _predict(model, TEST_FILE_LONG, n_workers=1), **_SCORE_BOUNDS
  )


@pytest.mark.usefixtures("stores")
def test_embeddings_are_those_of_the_cpu() -> None:
  with load_v3_0("onnx").encode_session(device="GPU") as session:
    result = session.run(TEST_FILE_SHORT)

  assert_encoding_result_is_close(
    result, onnx_fp32_encoding(), max_abs_diff=_EMBEDDING_BOUND
  )


@pytest.mark.usefixtures("stores")
def test_two_workers_share_the_gpu() -> None:
  model = load_v3_0("onnx")

  result = _predict(model, TEST_FILE_LONG, device=["GPU", "GPU:0"])

  assert_prediction_result_is_close(
    result, _predict(model, TEST_FILE_LONG, n_workers=1), **_SCORE_BOUNDS
  )


def test_a_copy_that_macos_emptied_is_built_again_in_the_same_folder(
  stores: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  """As macOS leaves its copy when the disk runs low: no file but `model.milhash`."""
  model = load_v3_0("onnx")
  _predict(model, TEST_FILE_SHORT, device="GPU")
  home = stores / "home"
  purgeable = [p for p in home.rglob("*") if p.is_file() and p.name != "model.milhash"]
  if not purgeable:
    pytest.skip("macOS kept no copy of the model on this machine")
  for file in purgeable:
    file.unlink()
  folders = sorted((stores / "data" / "coreml-v1").glob("*/[0-9]*"))

  monkeypatch.setattr(logging.getLogger("birdnet"), "propagate", True)
  with caplog.at_level(logging.WARNING, logger="birdnet"):
    result = _predict(model, TEST_FILE_SHORT, device="GPU")

  assert not any("preparing it again" in r.getMessage() for r in caplog.records)
  assert sorted((stores / "data" / "coreml-v1").glob("*/[0-9]*")) == folders
  assert any(p.is_file() and p.name != "model.milhash" for p in home.rglob("*"))
  assert_prediction_result_is_close(result, onnx_fp32_prediction(), **_SCORE_BOUNDS)


def test_a_damaged_copy_of_macos_is_mended_at_the_next_start(
  stores: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
  """macOS aborts every start of a model whose copy lost a file.

  The process that tries the start is the one that is ended here, which leaves
  a crash report of macOS behind.
  """
  model = load_v3_0("onnx")
  _predict(model, TEST_FILE_SHORT, device="GPU")
  manifests = list((stores / "home").rglob("*.mpsgraphpackage/manifest.plist"))
  if not manifests:
    pytest.skip("macOS made no GPU copy of the model on this machine")
  for manifest in manifests:
    manifest.unlink()

  # The package logger does not propagate; before pytest 9.1 caplog only saw
  # records that reached the root logger.
  monkeypatch.setattr(logging.getLogger("birdnet"), "propagate", True)
  with caplog.at_level(logging.WARNING, logger="birdnet"):
    result = _predict(model, TEST_FILE_SHORT, device="GPU")

  assert any("preparing it again" in r.getMessage() for r in caplog.records)
  assert_prediction_result_is_close(result, onnx_fp32_prediction(), **_SCORE_BOUNDS)


def test_another_segment_length_is_refused_before_anything_is_prepared(
  stores: Path,
) -> None:
  prepared = stores / "data" / "coreml-v1"
  before = sorted(prepared.iterdir()) if prepared.exists() else None

  with pytest.raises(ValueError, match="segments of 3.0 s only"):
    load_v3_0("onnx").predict_session(device="GPU", segment_size_s=5.0)

  assert (sorted(prepared.iterdir()) if prepared.exists() else None) == before
