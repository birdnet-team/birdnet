"""The ``n_workers`` docstrings give the bounds that the default worker count uses."""

from __future__ import annotations

import inspect

import pytest

import birdnet.acoustic.inference.memory as memory
from birdnet.acoustic.models.v3_0.model import AcousticModelV3_0

pytestmark = pytest.mark.no_tf


@pytest.mark.parametrize(
  "method",
  [
    "predict_session",
    "encode_session",
    "predict",
    "encode",
    "predict_arrays",
    "encode_arrays",
  ],
)
def test_the_docstring_names_the_bounds_of_the_one_onnx_worker(method: str) -> None:
  docstring = inspect.getdoc(getattr(AcousticModelV3_0, method))
  assert docstring is not None

  assert (
    f"With a ``batch_size`` of {memory._ONE_WORKER_ROWS_PER_CORE} segments per "
    "physical core or more it starts one worker on a machine with up to "
    f"{memory._ONE_WORKER_MAX_CORES} cores"
  ) in " ".join(docstring.split())
