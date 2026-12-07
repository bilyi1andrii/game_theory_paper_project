"""
Tests of random profiles
"""

import numpy as np

from gt_voting.profiles import sphere_profile


def test_rows_are_rankings_and_seeds_repeat():
    first, again = (sphere_profile(np.random.default_rng(1), 100, 5) for _ in range(2))
    assert (np.sort(first, axis=1) == np.arange(5)).all()
    assert (first == again).all()
