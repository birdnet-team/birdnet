from fractions import Fraction

import pytest

from birdnet.utils.segments import get_hop_samples, get_segment_start_samples

pytestmark = pytest.mark.no_tf


def test_a_start_is_the_sample_nearest_to_its_place() -> None:
  hop = Fraction(33_075, 2)  # 1.5 s at 11025 Hz

  starts = [get_segment_start_samples(i, hop) for i in range(5)]

  # 16537.5 and 49612.5 lie between two samples and go to the even one.
  assert starts == [0, 16_538, 33_075, 49_612, 66_150]


def test_a_hop_of_whole_samples_steps_by_whole_samples() -> None:
  starts = [get_segment_start_samples(i, 144_000) for i in range(4)]

  assert starts == [0, 144_000, 288_000, 432_000]


def test_a_start_stays_within_half_a_sample_of_its_place_after_a_day() -> None:
  hop = get_hop_samples(3.0, 2.9, 11_025)  # 1102.5 samples
  a_day = 24 * 36_000

  for i in (1, 2, 3, 35_999, a_day - 1, a_day):
    assert abs(get_segment_start_samples(i, hop) - i * hop) <= Fraction(1, 2)
