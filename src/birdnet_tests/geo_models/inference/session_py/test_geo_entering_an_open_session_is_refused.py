"""A nested 'with session:' of a geo session is refused and leaves it as it was."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from birdnet_tests.geo_models.inference.test_geo_session import (
  FakeGeoBackend,
  create_geo_session,
)

pytestmark = pytest.mark.no_tf

_ALREADY_OPEN = (
  r"^This session is already open: 'with session:' cannot be nested\. Use the "
  r"open session, or create another one with predict_session\(\.\.\)\.$"
)


def test_entering_an_open_session_again_is_refused(tmp_path: Path) -> None:
  model_path = tmp_path / "geo-model.bin"
  model_path.touch()
  FakeGeoBackend.configure(
    prediction_batch=np.array([[0.1, 0.8, 0.9]], dtype=np.float32),
    week_inputs=(1.0,),
  )
  session = create_geo_session(model_path)

  with session:
    before = (session._backend, session._backend_loader)

    with pytest.raises(RuntimeError, match=_ALREADY_OPEN), session:
      pass

    # Refused before anything changed: the open session keeps its backend.
    after = (session._backend, session._backend_loader)
    assert all(a is b for a, b in zip(after, before, strict=True))
    assert FakeGeoBackend.unload_calls == 0
    result = session.run(20, 50, week=4)

  assert result.week == 4
  assert FakeGeoBackend.unload_calls == 1
