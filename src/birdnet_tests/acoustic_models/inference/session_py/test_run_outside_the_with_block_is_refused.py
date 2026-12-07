"""run() and run_arrays() outside the session's with block say what to do."""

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
  write_marked_audio,
)

pytestmark = pytest.mark.no_tf

_SAMPLE_RATE = 48_000
_NOT_OPEN = (
  r"^This session is not open: call run\(\) and run_arrays\(\) inside a "
  r"'with session:' block\.$"
)

_FACTORIES = pytest.mark.parametrize(
  "factory", [fake_predict_session, fake_encode_session], ids=["predict", "encode"]
)
_METHODS = pytest.mark.parametrize("method", ["run", "run_arrays"])

_Session = AcousticPredictionSession | AcousticEncodingSession


def _call(session: _Session, method: str, tmp_path: Path) -> object:
  if method == "run":
    return session.run(write_marked_audio(tmp_path / "a.wav", 1))
  return session.run_arrays((np.zeros(_SAMPLE_RATE * 3, np.float32), _SAMPLE_RATE))


@_FACTORIES
@_METHODS
def test_a_session_never_entered_refuses_to_run(
  tmp_path: Path, factory: Callable[..., _Session], method: str
) -> None:
  session = factory(tmp_path, n_workers=1)

  with pytest.raises(RuntimeError, match=_NOT_OPEN):
    _call(session, method, tmp_path)

  # Refused before anything changed, so the session still opens and runs.
  with session:
    _call(session, method, tmp_path)


@_FACTORIES
@_METHODS
def test_a_session_whose_block_ended_refuses_to_run(
  tmp_path: Path, factory: Callable[..., _Session], method: str
) -> None:
  session = factory(tmp_path, n_workers=1)
  with session:
    _call(session, method, tmp_path)

  with pytest.raises(RuntimeError, match=_NOT_OPEN):
    _call(session, method, tmp_path)
