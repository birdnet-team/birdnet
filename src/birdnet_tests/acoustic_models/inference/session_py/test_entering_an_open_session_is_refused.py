"""A nested 'with session:' is refused and leaves the open session as it was."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from birdnet.acoustic.inference.session import (
  AcousticEncodingSession,
  AcousticPredictionSession,
)
from birdnet_tests.fake_acoustic_backend import (
  fake_encode_session,
  fake_predict_session,
)

pytestmark = pytest.mark.no_tf

_SAMPLE_RATE = 48_000
_ALREADY_OPEN = (
  r"^This session is already open: 'with session:' cannot be nested\. Use the "
  r"open session, or create another one with predict_session\(\.\.\) or "
  r"encode_session\(\.\.\)\.$"
)

_Session = AcousticPredictionSession | AcousticEncodingSession


@pytest.mark.parametrize(
  "factory", [fake_predict_session, fake_encode_session], ids=["predict", "encode"]
)
def test_entering_an_open_session_again_is_refused(
  tmp_path: Path, factory: Callable[..., _Session]
) -> None:
  samples = (np.zeros(_SAMPLE_RATE * 3, np.float32), _SAMPLE_RATE)
  session = factory(tmp_path, n_workers=1)

  with session:
    before = (session._process_manager, session._resource_manager, session._conf)

    with pytest.raises(RuntimeError, match=_ALREADY_OPEN), session:
      pass

    # Refused before anything changed: the open session keeps its pipeline.
    after = (session._process_manager, session._resource_manager, session._conf)
    assert all(a is b for a, b in zip(after, before, strict=True))
    result = session.run_arrays(samples)

  assert result.n_inputs == 1
