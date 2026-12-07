"""Cuts lie on the start times a result reports, also for a hop between two samples.

A result reports segment ``i`` at ``i * hop``. At 11025 Hz a hop of 1.5 s is
16537.5 samples: stepped by 16537 whole samples, the cuts of an hour run 109 ms
ahead of their reported times and end in a segment that starts where the file
ends. The cuts are also the ones ``get_n_segments`` counts for the input
analyzer; a difference of one leaves a run with a segment more or less than it
announced.
"""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from itertools import product

import pytest

from birdnet.acoustic.inference.core.producer import get_segments_with_overlap_samples
from birdnet.utils.segments import duration_as_samples, get_hop_samples, get_n_segments

pytestmark = pytest.mark.no_tf

_RATES = (8_000, 11_025, 22_050, 44_100, 48_000, 96_000)
_SEGMENTS_S = (3.0, 5.0, 1.5)
_OVERLAPS_S = (0.0, 0.5, 0.75, 1.001, 1.5, 2.1, 2.5, 2.7, 2.9, 2.95)
_SPEEDS = (1.0, 0.5, 2.0, 4.0, 1 / 7, 1 / 3, 1.5)

Case = tuple[int, int, Fraction, float]


def _cases() -> Iterator[Case]:
  """Lengths within two samples of a whole number of hops: (n, segment, hop, speed).

  The hop is worked out here, as the results' time axis has it, and not taken
  from the code under test.
  """
  for sr, segment_s, overlap_s, speed in product(
    _RATES, _SEGMENTS_S, _OVERLAPS_S, _SPEEDS
  ):
    if overlap_s >= segment_s:
      continue
    segment = duration_as_samples(segment_s, sr)
    hop = (Fraction(str(segment_s)) - Fraction(str(overlap_s))) * sr
    for k in (1, 2, 7, 40):
      around = round(k * hop * speed)
      for n_samples in range(around - 2, around + 3):
        if n_samples >= 2 and 1 / segment <= speed <= n_samples:
          yield n_samples, segment, hop, speed


def _cuts(case: Case) -> list[tuple[int, int, int]]:
  n_samples, segment, hop, speed = case
  return list(
    get_segments_with_overlap_samples(n_samples, segment, hop_samples=hop, speed=speed)
  )


def test_the_grid_holds_hops_between_two_samples_and_whole_ones() -> None:
  denominators = {hop.denominator for _, _, hop, _ in _cases()}

  # Whole samples, halves (1.5 s at 11025 Hz), quarters (0.75 s at 11025 Hz) and
  # hops no float holds: 1.001 s at 44100, 22050 and 11025 Hz.
  assert denominators == {1, 2, 4, 10, 20, 40}
  assert sum(1 for _ in _cases()) > 15_000


def test_cuts_are_the_ones_get_n_segments_counts() -> None:
  for case in _cases():
    n_samples, _, hop, speed = case
    assert len(_cuts(case)) == get_n_segments(n_samples, hop, speed), case


def test_a_cut_starts_at_the_sample_nearest_to_its_reported_time() -> None:
  for case in _cases():
    _, _, hop, speed = case
    if speed != 1.0:
      continue
    for i, (start, _, _) in enumerate(_cuts(case)):
      assert abs(start - i * hop) <= Fraction(1, 2), (case, i)


def test_a_cut_at_any_speed_is_within_half_a_sped_up_sample_and_a_file_sample() -> None:
  # Half a sample of the sped-up audio, and one of the file for mapping it back:
  # three samples of the file at speed 4.
  for case in _cases():
    _, _, hop, speed = case
    exact_speed = Fraction(speed)
    allowed = exact_speed / 2 + 1 + Fraction(1, 10**6)
    for i, (start, _, _) in enumerate(_cuts(case)):
      assert abs(start - i * hop * exact_speed) <= allowed, (case, i)


def test_no_cut_starts_where_its_input_ends() -> None:
  for case in _cases():
    n_samples, _, hop, speed = case
    last = len(_cuts(case)) - 1
    assert last * hop < Fraction(n_samples) / Fraction(speed), case


def test_cuts_cover_the_input_from_its_first_sample_to_its_last() -> None:
  for case in _cases():
    n_samples = case[0]
    cuts = _cuts(case)
    assert cuts[0][0] == 0, case
    assert cuts[-1][1] == n_samples, case
    for start, end, target_n_samples in cuts:
      assert 0 <= start < end <= n_samples, case
      assert target_n_samples >= 1, case


def test_a_hop_of_whole_samples_is_stepped_by_whole_samples() -> None:
  n_checked = 0
  for case in _cases():
    n_samples, segment, hop, speed = case
    if speed != 1.0 or hop.denominator != 1:
      continue
    stepped = [
      (start, min(start + segment, n_samples), min(start + segment, n_samples) - start)
      for start in range(0, n_samples, int(hop))
    ]
    assert _cuts(case) == stepped, case
    n_checked += 1
  assert n_checked > 1_000


def test_a_minute_at_11025_hz_with_half_overlap() -> None:
  sr = 11_025
  hop = get_hop_samples(3.0, 1.5, sr)

  cuts = list(get_segments_with_overlap_samples(60 * sr, 3 * sr, hop_samples=hop))

  assert len(cuts) == 40
  assert cuts[:3] == [
    (0, 33_075, 33_075),
    (16_538, 49_613, 33_075),
    (33_075, 66_150, 33_075),
  ]
  assert cuts[-1] == (644_962, 661_500, 16_538)


def test_an_hour_at_11025_hz_with_half_overlap_ends_on_its_last_reported_time() -> None:
  sr = 11_025
  hop = get_hop_samples(3.0, 1.5, sr)

  cuts = list(get_segments_with_overlap_samples(3_600 * sr, 3 * sr, hop_samples=hop))

  assert len(cuts) == 2_400
  # Reported at 3598.5 s, sample 39673462.5.
  assert cuts[-1][0] == 39_673_462
