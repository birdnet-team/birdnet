"""A 3.0 model refuses a segment_size_s that is no positive, finite number."""

import math
from pathlib import Path

import pytest
from ordered_set import OrderedSet

from birdnet.acoustic.models.v3_0.model import AcousticModelV3_0
from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxBackendFP32V3_0
from birdnet.acoustic.models.v3_0.pb import AcousticPBBackendFP32V3_0
from birdnet.core.backends import VersionedAcousticBackendProtocol

pytestmark = pytest.mark.no_tf

# An export that takes any length and one with a fixed input.
BACKENDS = [AcousticOnnxBackendFP32V3_0, AcousticPBBackendFP32V3_0]


def _model(
  tmp_path: Path, backend_type: type[VersionedAcousticBackendProtocol]
) -> AcousticModelV3_0:
  model_path = tmp_path / "model"
  model_path.write_bytes(b"fake")
  return AcousticModelV3_0.load(model_path, OrderedSet(["species_a"]), backend_type, {})


@pytest.mark.parametrize("segment_size_s", [0, 0.0, -3.0, math.nan, math.inf])
@pytest.mark.parametrize("backend_type", BACKENDS, ids=lambda b: b.__name__)
def test_a_segment_size_that_is_not_positive_is_refused(
  tmp_path: Path,
  backend_type: type[VersionedAcousticBackendProtocol],
  segment_size_s: float,
) -> None:
  model = _model(tmp_path, backend_type)
  message = r"^segment_size_s must be a positive, finite number$"
  with pytest.raises(ValueError, match=message):
    model.predict_session(top_k=None, segment_size_s=segment_size_s)
  with pytest.raises(ValueError, match=message):
    model.encode_session(segment_size_s=segment_size_s)


@pytest.mark.parametrize("segment_size_s", ["3.0", None, [3.0]])
@pytest.mark.parametrize("backend_type", BACKENDS, ids=lambda b: b.__name__)
def test_a_segment_size_that_is_no_number_is_refused(
  tmp_path: Path,
  backend_type: type[VersionedAcousticBackendProtocol],
  segment_size_s: object,
) -> None:
  model = _model(tmp_path, backend_type)
  message = r"^segment_size_s must be a number$"
  with pytest.raises(TypeError, match=message):
    model.predict_session(top_k=None, segment_size_s=segment_size_s)  # type: ignore[arg-type]
  with pytest.raises(TypeError, match=message):
    model.encode_session(segment_size_s=segment_size_s)  # type: ignore[arg-type]
