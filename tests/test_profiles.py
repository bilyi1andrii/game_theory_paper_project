"""
Tests of random profiles
"""

import numpy as np

from gt_voting.profiles import impartial_culture_profile, sphere_profile


def test_rows_are_rankings_and_seeds_repeat():
    for make in (sphere_profile, impartial_culture_profile):
        first, again = (make(np.random.default_rng(1), 100, 5) for _ in range(2))
        assert (np.sort(first, axis=1) == np.arange(5)).all()
        assert (first == again).all()
