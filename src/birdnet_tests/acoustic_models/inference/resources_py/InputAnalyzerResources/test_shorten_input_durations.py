"""An input that ended before its announced length gets the duration it decoded to."""

from types import SimpleNamespace

import numpy as np
import pytest

from birdnet.acoustic.inference.resources import InputAnalyzerResources

pytestmark = pytest.mark.no_tf


def _resources(durations: list[float]) -> InputAnalyzerResources:
  config = SimpleNamespace(
    start_method="spawn",
    model_conf=SimpleNamespace(segment_size_s=3.0),
    processing_conf=SimpleNamespace(
      max_audio_duration_min=None, overlap_duration_s=0.0, speed=1.0
    ),
  )
  resources = InputAnalyzerResources.create(config)  # type: ignore[arg-type]
  resources.analyzer_queue.put(durations)
  resources.collect_input_durations()
  return resources


def test_the_named_inputs_get_their_decoded_durations() -> None:
  resources = _resources([21.5895, 5.0, 10.336])

  resources.shorten_input_durations({2: 6.24, 0: 19.224})

  expected = np.array([19.224, 5.0, 6.24], dtype=np.float32)
  np.testing.assert_array_equal(resources.input_durations, expected)
  assert resources.input_durations.dtype == np.float32


def test_no_decoded_duration_changes_nothing() -> None:
  resources = _resources([21.5895, 5.0])

  resources.shorten_input_durations({})

  expected = np.array([21.5895, 5.0], dtype=np.float32)
  np.testing.assert_array_equal(resources.input_durations, expected)
