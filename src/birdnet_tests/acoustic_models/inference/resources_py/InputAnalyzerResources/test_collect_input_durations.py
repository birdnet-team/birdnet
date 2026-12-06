from types import SimpleNamespace

import numpy as np
import pytest

from birdnet.acoustic.inference.resources import InputAnalyzerResources

pytestmark = pytest.mark.no_tf


def _resources() -> InputAnalyzerResources:
  config = SimpleNamespace(
    start_method="spawn",
    model_conf=SimpleNamespace(segment_size_s=3.0),
    processing_conf=SimpleNamespace(
      max_audio_duration_min=None, overlap_duration_s=0.0, speed=1.0
    ),
  )
  return InputAnalyzerResources.create(config)  # type: ignore[arg-type]


def _collect(durations: list[float]) -> np.ndarray:
  resources = _resources()
  resources.analyzer_queue.put(durations)
  resources.collect_input_durations()
  return resources.input_durations


def test_lengths_below_2048_s_are_not_rounded_to_float16() -> None:
  durations = _collect([600.2, 1500.3, 5.0])

  assert durations.dtype == np.float32
  np.testing.assert_allclose(durations, [600.2, 1500.3, 5.0], rtol=0, atol=1e-3)


def test_longer_lengths_keep_the_wider_dtype() -> None:
  assert _collect([2**24 + 0.5]).dtype == np.float64
