"""A geo session's run() outside its with block says what to do."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from birdnet.geo.inference.session import GeoPredictionSession
from birdnet_tests.geo_models.inference.test_geo_session import (
  FakeGeoBackend,
  create_geo_session,
)

pytestmark = pytest.mark.no_tf

_NOT_OPEN = r"^This session is not open: call run\(\) inside a 'with session:' block\.$"


def _session(tmp_path: Path) -> GeoPredictionSession:
  model_path = tmp_path / "geo-model.bin"
  model_path.touch()
  FakeGeoBackend.configure(
    prediction_batch=np.array([[0.1, 0.8, 0.9]], dtype=np.float32),
    week_inputs=(1.0,),
  )
  return create_geo_session(model_path)


def test_a_session_never_entered_refuses_to_run(tmp_path: Path) -> None:
  session = _session(tmp_path)

  with pytest.raises(RuntimeError, match=_NOT_OPEN):
    session.run(20, 50, week=4)

  # Refused before anything changed, so the session still opens and runs.
  with session:
    result = session.run(20, 50, week=4)
  assert result.week == 4


def test_a_session_whose_block_ended_refuses_to_run(tmp_path: Path) -> None:
  session = _session(tmp_path)
  with session:
    session.run(20, 50, week=4)

  with pytest.raises(RuntimeError, match=_NOT_OPEN):
    session.run(20, 50, week=4)
