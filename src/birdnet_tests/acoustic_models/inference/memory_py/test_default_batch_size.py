"""``batch_size=None`` is 8 on a Mac's GPU and 1 anywhere else."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

import birdnet.acoustic.inference.memory as memory
import birdnet.acoustic.models.v3_0.model as model_module
import birdnet.core.backends as backends
from birdnet.acoustic.models.v3_0.model import AcousticModelV3_0
from birdnet_tests.fake_acoustic_backend import (
  FakeAcousticBackend,
  fake_encode_session,
  fake_predict_session,
)

pytestmark = pytest.mark.no_tf

_SESSIONS = [fake_predict_session, fake_encode_session]


@pytest.mark.parametrize("make_session", _SESSIONS)
@pytest.mark.parametrize(
  ("macos", "device", "expected"),
  [
    (True, "GPU", 8),
    (True, "GPU:0", 8),
    (True, ["GPU", "CPU"], 8),
    (True, "CPU", 1),
    (False, "GPU", 1),
    (False, "CPU", 1),
  ],
)
def test_the_default_follows_the_device(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  make_session: type,
  macos: bool,
  device: str | list[str],
  expected: int,
) -> None:
  monkeypatch.setattr(backends, "mac_machine", lambda: "arm64" if macos else None)
  session = make_session(tmp_path, batch_size=None, device=device)
  assert session._conf.processing_conf.batch_size == expected


@pytest.mark.parametrize("make_session", _SESSIONS)
def test_an_explicit_batch_size_is_kept(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_session: type
) -> None:
  monkeypatch.setattr(backends, "mac_machine", lambda: "arm64")
  session = make_session(tmp_path, batch_size=1, device="GPU")
  assert session._conf.processing_conf.batch_size == 1


@pytest.mark.parametrize("batch_size", [0, -1])
def test_an_explicit_batch_size_is_still_checked(
  tmp_path: Path, batch_size: int
) -> None:
  with pytest.raises(ValueError, match="batch size must be >= 1"):
    fake_predict_session(tmp_path, batch_size=batch_size)


@pytest.mark.parametrize(("limit", "expected"), [(1, 1), (4, 4), (8, 8), (16, 8)])
def test_a_static_batch_dimension_limits_the_default(
  monkeypatch: pytest.MonkeyPatch, limit: int, expected: int
) -> None:
  monkeypatch.setattr(backends, "mac_machine", lambda: "arm64")
  backend = type(
    "_StaticBatch",
    (FakeAcousticBackend,),
    {"max_batch_size": classmethod(lambda _cls: limit)},
  )
  assert memory.default_batch_size(backend, "GPU") == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
  "method",
  [
    name
    for name, member in inspect.getmembers(AcousticModelV3_0, inspect.isfunction)
    if "batch_size" in inspect.signature(member).parameters
  ],
)
def test_the_3_0_methods_leave_the_batch_size_to_the_session(method: str) -> None:
  signature = inspect.signature(getattr(AcousticModelV3_0, method))
  assert signature.parameters["batch_size"].default is None


_SESSION_CLASS = {
  "encode": "AcousticEncodingSession",
  "predict": "AcousticPredictionSession",
}


@pytest.mark.parametrize("given", [None, 3])
@pytest.mark.parametrize("method", ["encode_session", "predict_session"])
def test_the_3_0_methods_pass_the_batch_size_on(
  monkeypatch: pytest.MonkeyPatch, method: str, given: int | None
) -> None:
  passed: dict[str, object] = {}
  session = _SESSION_CLASS[method.removesuffix("_session")]
  monkeypatch.setattr(model_module, session, lambda **kwargs: passed.update(kwargs))
  model = AcousticModelV3_0.__new__(AcousticModelV3_0)
  for name in (
    "_species_list",
    "_model_path",
    "_is_custom_model",
    "_backend_type",
    "_backend_kwargs",
  ):
    setattr(model, name, FakeAcousticBackend if name == "_backend_type" else None)
  getattr(model, method)(**({} if given is None else {"batch_size": given}))
  assert passed["batch_size"] == given
