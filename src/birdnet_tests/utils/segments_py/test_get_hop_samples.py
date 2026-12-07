from fractions import Fraction

import numpy as np
import pytest

from birdnet.utils.segments import get_hop_samples

pytestmark = pytest.mark.no_tf


def test_a_hop_between_two_samples_stays_exact() -> None:
  assert get_hop_samples(3.0, 1.5, 11_025) == Fraction(33_075, 2)


def test_a_hop_no_float_holds_stays_exact() -> None:
  # 88155.9 samples: the nearest float is not this number.
  assert get_hop_samples(3.0, 1.001, 44_100) == Fraction(881_559, 10)


def test_a_float_counts_as_the_decimal_it_prints_as() -> None:
  # In floats 3 - 2.7 is 0.2999999999999998, a hair below 14400 samples.
  assert get_hop_samples(3.0, 2.7, 48_000) == 14_400


def test_whole_numbers_and_numpy_scalars_are_taken() -> None:
  assert get_hop_samples(3, 0, 48_000) == 144_000
  assert get_hop_samples(np.float32(3.0), np.float64(0.5), 48_000) == 120_000
