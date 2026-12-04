"""On a Mac's GPU a session prepares the onnx model for CoreML before it starts.

The platform, the installed runtime and the preparation are faked, so these run
everywhere; the real thing runs in ``test_mac_gpu_v3_0.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import birdnet.acoustic.inference.session as session_module
from birdnet.acoustic.inference.configs import InferenceConfig
from birdnet.acoustic.models.v3_0.onnx import AcousticOnnxBackendFP32V3_0
from birdnet.core import backends, coreml
from birdnet.core.backends import COREML_ARG
from birdnet.core.coreml import CoreMLError, CoreMLModel
from birdnet_tests.fake_acoustic_backend import (
  DEFAULT_EMB_DIM,
  DEFAULT_N_SPECIES,
  FakeAcousticBackend,
  fake_encode_session,
  fake_predict_session,
)
from birdnet_tests.helper import ensure_onnxruntime_or_skip

pytestmark = pytest.mark.no_tf

_SESSIONS = [fake_predict_session, fake_encode_session]


class _Onnx(AcousticOnnxBackendFP32V3_0):
  n_species_out = DEFAULT_N_SPECIES
  emb_dim_out = DEFAULT_EMB_DIM


class _Stop(Exception):
  """Ends `__enter__` where it would set the pipeline up."""


class _Host:
  def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
    ensure_onnxruntime_or_skip()
    import onnxruntime

    self.prepared: list[tuple] = []
    self.set_up: list[InferenceConfig] = []
    self.failure: Exception | None = None
    monkeypatch.setattr(backends, "mac_machine", lambda: "arm64")
    monkeypatch.setattr(
      onnxruntime,
      "get_available_providers",
      lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(session_module, "resolve_start_method", lambda: "spawn")
    monkeypatch.setattr(coreml, "prepare", self._prepare)
    monkeypatch.setattr(session_module, "ResourceManager", self._set_up)

  def _prepare(self, model_path: Path, batch_size: int, samples: int) -> CoreMLModel:
    self.prepared.append((model_path, batch_size, samples))
    if self.failure is not None:
      raise self.failure
    return CoreMLModel(model_path.parent / "cache", batch_size, samples, 6, 10)

  def _set_up(self, conf: InferenceConfig) -> None:
    self.set_up.append(conf)
    raise _Stop


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> _Host:
  return _Host(monkeypatch)


def _mac_gpu_session(make_session: Callable, tmp_path: Path, **kwargs: object):  # noqa: ANN202
  defaults = {"backend": _Onnx, "device": "GPU", "model_sample_rate": 32_000}
  return make_session(tmp_path, **{**defaults, **kwargs})


@pytest.mark.parametrize("make_session", _SESSIONS)
def test_the_workers_get_the_model_as_it_was_prepared(
  tmp_path: Path, host: _Host, make_session: Callable
) -> None:
  session = _mac_gpu_session(make_session, tmp_path, batch_size=None, n_workers=None)
  given = session._conf.model_conf.backend_kwargs

  with pytest.raises(_Stop):
    session.__enter__()

  model_path = session._conf.model_conf.path
  assert host.prepared == [(model_path, 8, 96_000)]
  [conf] = host.set_up
  assert conf.model_conf.backend_kwargs == {
    **given,
    COREML_ARG: CoreMLModel(model_path.parent / "cache", 8, 96_000, 6, 10),
  }
  assert conf.processing_conf.workers == 1
  # The model's own arguments, which its next session starts from.
  assert COREML_ARG not in given


def test_the_model_is_prepared_at_the_batch_size_asked_for(
  tmp_path: Path, host: _Host
) -> None:
  session = _mac_gpu_session(fake_predict_session, tmp_path, batch_size=4)

  with pytest.raises(_Stop):
    session.__enter__()

  assert [batch_size for _path, batch_size, _samples in host.prepared] == [4]


def test_nothing_is_prepared_before_the_session_is_entered(
  tmp_path: Path, host: _Host
) -> None:
  _mac_gpu_session(fake_predict_session, tmp_path)

  assert host.prepared == []


def test_a_model_that_cannot_be_prepared_ends_the_start_before_anything_is_set_up(
  tmp_path: Path, host: _Host
) -> None:
  host.failure = CoreMLError("does not start. Pass device='CPU' to run on the CPU.")
  session = _mac_gpu_session(fake_predict_session, tmp_path)

  with pytest.raises(CoreMLError, match="device='CPU'"):
    session.__enter__()

  assert host.set_up == []


@pytest.mark.parametrize(
  ("machine", "kwargs"),
  [
    ("arm64", {"device": "CPU"}),
    ("arm64", {"backend": FakeAcousticBackend}),
    (None, {}),
  ],
  ids=["the CPU of a Mac", "another backend", "another system"],
)
def test_nothing_is_prepared_where_coreml_runs_no_worker(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  host: _Host,
  machine: str | None,
  kwargs: dict[str, object],
) -> None:
  monkeypatch.setattr(backends, "mac_machine", lambda: machine)
  session = _mac_gpu_session(fake_predict_session, tmp_path, **kwargs)
  given = session._conf

  with pytest.raises(_Stop):
    session.__enter__()

  assert host.prepared == []
  assert host.set_up == [given]


@pytest.mark.parametrize("make_session", _SESSIONS)
@pytest.mark.parametrize(
  ("kwargs", "message"),
  [
    ({"model_sample_rate": 48_000}, "segment_size_s=3.0 is not available"),
    ({"model_is_custom": True}, "not available for this model on a Mac"),
    ({"device": ["GPU", "GPU:1"], "n_workers": 2}, "a Mac has one GPU"),
  ],
  ids=["segment length", "custom model", "second GPU"],
)
def test_a_session_rejects_what_coreml_cannot_do(
  tmp_path: Path,
  host: _Host,
  make_session: Callable,
  kwargs: dict[str, object],
  message: str,
) -> None:
  with pytest.raises(ValueError, match=message):
    _mac_gpu_session(make_session, tmp_path, **kwargs)


@pytest.mark.parametrize("make_session", _SESSIONS)
def test_a_session_rejects_a_start_method_that_forks(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  host: _Host,
  make_session: Callable,
) -> None:
  monkeypatch.setattr(session_module, "resolve_start_method", lambda: "forkserver")

  with pytest.raises(ValueError, match="the method in use is 'forkserver'"):
    _mac_gpu_session(make_session, tmp_path)


@pytest.mark.parametrize("make_session", _SESSIONS)
def test_the_start_method_that_was_checked_is_the_one_the_session_uses(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  host: _Host,
  make_session: Callable,
) -> None:
  monkeypatch.setattr(session_module, "resolve_start_method", lambda: "forkserver")

  session = _mac_gpu_session(make_session, tmp_path, device="CPU")

  assert session._conf.start_method == "forkserver"
