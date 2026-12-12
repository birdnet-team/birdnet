"""The session keeps the union of every producer's report.

A report is the set of inputs the producer could not process and the duration
of each input that ended before its announced length. Which producer reads
which input depends on timing, so a session test cannot pin this: one producer
regularly drains every unreadable input while the other waits on the ring.
"""

from types import SimpleNamespace

import pytest

from birdnet.acoustic.inference.resources import ProducerResources

pytestmark = pytest.mark.no_tf


def _resources(n_producers: int) -> ProducerResources:
  config = SimpleNamespace(
    start_method="spawn", processing_conf=SimpleNamespace(producers=n_producers)
  )
  return ProducerResources.create(config)  # type: ignore[arg-type]


def test_every_producers_report_is_kept() -> None:
  resources = _resources(3)

  resources.store_unprocessed_inputs(
    [({1}, {4: 6.24}), (set(), {}), ({3, 1}, {0: 19.224})]
  )

  assert resources.unprocessed_inputs == {1, 3}
  assert resources.decoded_durations == {4: 6.24, 0: 19.224}


def test_reset_forgets_the_last_runs_reports() -> None:
  resources = _resources(2)
  resources.store_unprocessed_inputs([({0}, {1: 6.24}), ({2}, {})])

  resources.reset()

  with pytest.raises(AssertionError):
    _ = resources.unprocessed_inputs
  with pytest.raises(AssertionError):
    _ = resources.decoded_durations


@pytest.mark.parametrize(
  "report", [{1}, ({1},), ({1}, {}, {}), ([1], {}), ({1}, [(4, 6.24)]), 42, None]
)
def test_a_report_of_another_shape_is_rejected(report: object) -> None:
  resources = _resources(2)

  with pytest.raises(RuntimeError, match="delivered something else's message"):
    resources.store_unprocessed_inputs([(set(), {}), report])

  with pytest.raises(AssertionError):
    _ = resources.unprocessed_inputs
  with pytest.raises(AssertionError):
    _ = resources.decoded_durations
