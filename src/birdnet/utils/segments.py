"""Segment arithmetic: hops, segment counts and sample counts under a speed."""

from __future__ import annotations

import math
from fractions import Fraction


def apply_speed_to_duration(duration_s: float, speed: float) -> float:
  assert speed > 0
  scaled_duration = duration_s * speed
  return scaled_duration


def apply_speed_to_samples(samples: int, speed: float) -> int:
  assert speed > 0
  scaled_samples = round(samples * speed)
  return scaled_samples


def get_hop_duration_s(
  segment_size_s: float, overlap_duration_s: float, speed: float
) -> float:
  assert speed > 0
  assert segment_size_s > overlap_duration_s
  hop_duration_s = apply_speed_to_duration(segment_size_s - overlap_duration_s, speed)
  assert hop_duration_s > 0
  return hop_duration_s


def get_n_segments_speed(
  duration_s: float, segment_size_s: float, overlap_duration_s: float, speed: float
) -> int:
  hop_duration_s = get_hop_duration_s(segment_size_s, overlap_duration_s, speed)
  n_segments = math.ceil(duration_s / hop_duration_s)
  return n_segments


def duration_as_samples(duration_s: float, sample_rate: int) -> int:
  return round(duration_s * sample_rate)


def get_hop_samples(
  segment_size_s: float, overlap_duration_s: float, sample_rate: int
) -> Fraction:
  """The hop between two segments in samples of the sped-up audio, exact.

  1.5 s are 16537.5 samples at 11025 Hz, which a hop in whole samples cannot
  follow. A float counts as the decimal number it prints as, so 2.7 is 27/10.
  """
  hop_samples = (
    Fraction(str(segment_size_s)) - Fraction(str(overlap_duration_s))
  ) * sample_rate
  assert hop_samples > 0
  return hop_samples


def get_segment_start_samples(segment_index: int, hop_samples: Fraction | int) -> int:
  """The sample of the sped-up audio a segment starts at.

  It is the sample nearest to the segment's reported start time.
  """
  return round(segment_index * hop_samples)


def get_n_segments(n_samples: int, hop_samples: Fraction | int, speed: float) -> int:
  """The number of segments an input of ``n_samples`` samples is cut into.

  A segment exists while its start lies in the sped-up audio, which is how the
  producer cuts.
  """
  assert hop_samples > 0
  n_samples_scaled = apply_speed_to_samples(n_samples, 1 / speed)
  if n_samples_scaled <= 0:
    return 0
  # The starts whose exact place lies more than half a sample below the length.
  # One exactly half a sample below it counts when it rounds down: the loop's.
  n_segments = math.ceil((n_samples_scaled - Fraction(1, 2)) / hop_samples)
  while get_segment_start_samples(n_segments, hop_samples) < n_samples_scaled:
    n_segments += 1
  return n_segments
