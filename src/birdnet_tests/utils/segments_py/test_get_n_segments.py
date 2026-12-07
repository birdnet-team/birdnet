from fractions import Fraction
from itertools import product

import pytest

from birdnet.utils.segments import (
  get_hop_samples,
  get_n_segments,
  get_n_segments_speed,
)

pytestmark = pytest.mark.no_tf


@pytest.mark.parametrize(
  ("sample_rate", "overlap_s", "duration_s", "expected"),
  [
    (11_025, 1.5, 60, 40),
    (11_025, 1.5, 3_600, 2_400),
    (11_025, 1.5, 86_400, 57_600),
    (11_025, 2.9, 3_600, 36_000),
    (22_050, 2.75, 3_600, 14_400),
    (48_000, 2.7, 60, 200),
    (48_000, 2.7, 3_600, 12_000),
  ],
)
def test_a_whole_number_of_hops_gives_that_many_segments(
  sample_rate: int, overlap_s: float, duration_s: int, expected: int
) -> None:
  hop = get_hop_samples(3.0, overlap_s, sample_rate)

  assert get_n_segments(duration_s * sample_rate, hop, 1.0) == expected


def test_one_sample_past_a_hop_starts_another_segment() -> None:
  hop = get_hop_samples(3.0, 0.0, 48_000)

  assert get_n_segments(20 * 144_000, hop, 1.0) == 20
  assert get_n_segments(20 * 144_000 + 1, hop, 1.0) == 21


def test_no_samples_give_no_segment() -> None:
  assert get_n_segments(0, 144_000, 1.0) == 0
  # Under half a sample per hop the first guess is below zero.
  assert get_n_segments(0, Fraction(1, 4), 1.0) == 0


def test_a_place_half_a_sample_below_the_end_counts_when_it_rounds_down() -> None:
  hop = get_hop_samples(3.0, 1.5, 11_025)  # 16537.5 samples

  # Segment 3 belongs at 49612.5 and starts at 49612, inside 49613 samples.
  assert get_n_segments(49_613, hop, 1.0) == 4
  # Segment 1 belongs at 16537.5 and starts at 16538, where 16538 samples end.
  assert get_n_segments(16_538, hop, 1.0) == 1


def test_a_hop_no_float_holds_is_counted_exactly() -> None:
  hop = get_hop_samples(3.0, 1.001, 44_100)  # 88155.9 samples

  # Segment 45 belongs at 3967015.5 and starts at 3967016, where the input ends;
  # as a float the hop puts it at 3967015, a 46th segment of one sample.
  assert get_n_segments(3_967_016, hop, 1.0) == 45
  # Segment 125 belongs at 11019487.5; as a float the hop counts it and cuts 125.
  assert get_n_segments(11_019_488, hop, 1.0) == 125


def test_sped_up_audio_gets_no_segment_at_its_end() -> None:
  # 6615 samples at double speed are 3307.5, the place of segment 1. A hop held
  # as a float is a hair below 3307.5 and puts a second segment there.
  hop = get_hop_samples(3.0, 2.7, 11_025)

  assert get_n_segments(6_615, hop, 2.0) == 1


def test_speed_scales_the_count() -> None:
  n_samples = 40 * 144_000

  assert get_n_segments(n_samples, 144_000, 1.0) == 40
  assert get_n_segments(n_samples, 144_000, 2.0) == 20
  assert get_n_segments(n_samples, 144_000, 0.5) == 80


def test_the_count_stays_within_what_a_maximum_duration_reserves() -> None:
  # InputAnalyzerResources reserves get_n_segments_speed(max duration) segments.
  rates = (8_000, 11_025, 22_050, 44_100, 48_000, 96_000)
  segments_s = (3.0, 5.0, 1.5)
  overlaps_s = (0.0, 0.5, 0.75, 1.001, 1.5, 2.1, 2.5, 2.7, 2.9, 2.95)
  speeds = (1.0, 0.5, 2.0, 4.0, 1 / 7, 1 / 3, 1.5)

  n_checked = 0
  for sr, segment_s, overlap_s, speed in product(rates, segments_s, overlaps_s, speeds):
    if overlap_s >= segment_s:
      continue
    hop = get_hop_samples(segment_s, overlap_s, sr)
    for k in (1, 2, 7, 40, 200):
      around = round(k * hop * speed)
      for n_samples in range(max(around - 2, 1), around + 3):
        reserved = get_n_segments_speed(n_samples / sr, segment_s, overlap_s, speed)
        assert get_n_segments(n_samples, hop, speed) <= reserved, (
          sr,
          segment_s,
          overlap_s,
          speed,
          n_samples,
        )
        n_checked += 1
  assert n_checked > 20_000
