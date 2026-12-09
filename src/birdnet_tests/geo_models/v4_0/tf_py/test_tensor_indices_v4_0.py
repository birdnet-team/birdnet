"""The geo v4.0 TF backends read their tensor indices from the model file.

The output's index differs between the fp32 and the fp16 export, so nothing is
pinned per precision: a backend takes the file's only input and only output.
"""

from pathlib import Path

import numpy as np
import pytest

from birdnet.core.backends import LIBRARY_TYPES, TFBackend, load_tf_model
from birdnet.geo.models.v4_0.tf import (
  GeoTFBackendFP16V4_0,
  GeoTFBackendFP32V4_0,
  GeoTFDownloaderV4_0,
)
from birdnet.globals import MODEL_PRECISION_FP16, MODEL_PRECISION_FP32, MODEL_PRECISIONS
from birdnet_tests.helper import ensure_litert_or_skip

_BACKENDS: dict[MODEL_PRECISIONS, type[TFBackend]] = {
  MODEL_PRECISION_FP32: GeoTFBackendFP32V4_0,
  MODEL_PRECISION_FP16: GeoTFBackendFP16V4_0,
}


class _Interpreter:
  def __init__(self, inputs: list[int], outputs: list[int]) -> None:
    self._inputs = inputs
    self._outputs = outputs

  def get_input_details(self) -> list[dict[str, int]]:
    return [{"index": index} for index in self._inputs]

  def get_output_details(self) -> list[dict[str, int]]:
    return [{"index": index} for index in self._outputs]


def _backend(backend_type: type[TFBackend], tmp_path: Path) -> TFBackend:
  return backend_type(
    tmp_path / "model.tflite", "CPU", False, inference_library="tflite"
  )


@pytest.mark.no_tf
@pytest.mark.parametrize("backend_type", list(_BACKENDS.values()))
def test_the_only_input_and_the_only_output_are_taken(
  backend_type: type[TFBackend], tmp_path: Path
) -> None:
  backend = _backend(backend_type, tmp_path)

  indices = backend._resolve_tensor_indices(_Interpreter([4], [526]))  # type: ignore[arg-type]

  assert indices == (4, 526, None)
  assert not backend_type.supports_encoding()


@pytest.mark.no_tf
@pytest.mark.parametrize(
  ("inputs", "outputs"), [([0], [7, 8]), ([0, 1], [7]), ([0], []), ([], [7])]
)
def test_a_file_with_another_number_of_tensors_is_refused(
  inputs: list[int], outputs: list[int], tmp_path: Path
) -> None:
  backend = _backend(GeoTFBackendFP32V4_0, tmp_path)

  with pytest.raises(ValueError) as raised:
    backend._resolve_tensor_indices(_Interpreter(inputs, outputs))  # type: ignore[arg-type]

  assert str(raised.value) == (
    f"Model '{(tmp_path / 'model.tflite').absolute()}' has {len(inputs)} inputs and "
    f"{len(outputs)} outputs, but a geo 4.0 model has one of each."
  )


_REAL_CASES = [
  pytest.param(precision, library, marks=marks, id=f"{precision}-{library}")
  for library, marks in (("tflite", []), ("litert", [pytest.mark.litert]))
  for precision in _BACKENDS
]


@pytest.mark.load_model
@pytest.mark.parametrize(("precision", "library"), _REAL_CASES)
def test_the_official_file_has_one_row_in_and_one_score_per_species_out(
  precision: MODEL_PRECISIONS, library: LIBRARY_TYPES
) -> None:
  if library == "litert":
    ensure_litert_or_skip()
  model_path, species_list = GeoTFDownloaderV4_0.get_model_path_and_labels(
    "en_us", precision
  )
  interpreter = load_tf_model(model_path, library, allocate_tensors=True)
  (input_detail,) = interpreter.get_input_details()
  (output_detail,) = interpreter.get_output_details()
  backend = _BACKENDS[precision](model_path, "CPU", False, inference_library=library)

  backend.load()

  assert backend._input_idx == input_detail["index"]
  assert backend._prediction_idx == output_detail["index"]
  assert backend.n_species == len(species_list)
  assert list(output_detail["shape"]) == [1, len(species_list)]
  # The batch dimension is fixed, which is what max_batch_size() == 1 reports;
  # a later export that leaves it open can drop that limit.
  assert list(input_detail["shape_signature"]) == [1, 3]
  assert _BACKENDS[precision].max_batch_size() == 1
  scores = backend.predict(np.array([[50.83, 12.92, 22.0]], dtype=np.float32))
  assert scores.shape == (1, len(species_list))
  with pytest.raises((RuntimeError, ValueError), match="dimension 0"):
    backend.predict(np.zeros((2, 3), dtype=np.float32))
