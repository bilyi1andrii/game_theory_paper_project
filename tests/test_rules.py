"""
Tests of voting rules
"""

import numpy as np
from helpers import FIGURE_6, ballots_from

from gt_voting.margins import condorcet_winner, margin_matrix, preference_matrix
from gt_voting.profiles import sphere_profile
from gt_voting.rules import borda, irv, minimax, plurality, schulze, schulze_wv_scalar

PAIRWISE_RULES = (borda, minimax, schulze, schulze_wv_scalar)


def test_rules_disagree():
    ballots = ballots_from({"ABCD": 42, "BCDA": 26, "CDBA": 15, "DCBA": 17})
    assert plurality(ballots) == 0
    assert irv(ballots) == 3
    assert [rule(preference_matrix(ballots)) for rule in PAIRWISE_RULES] == [1] * 4


def test_ties():
    # IRV must drop C first, dropping A or B gives another winner
    ballots = ballots_from({"ABC": 1, "BCA": 1, "CAB": 1})
    assert plurality(ballots) == irv(ballots) == 0
    assert [rule(preference_matrix(ballots)) for rule in PAIRWISE_RULES] == [0] * 4


def test_schulze():
    ballots = ballots_from(
        {
            "ACBED": 5,
            "ADECB": 5,
            "BEDAC": 8,
            "CABED": 3,
            "CAEBD": 7,
            "CBADE": 2,
            "DCEBA": 7,
            "EBADC": 8,
        }
    )
    for rule in (schulze, schulze_wv_scalar):
        assert rule(preference_matrix(ballots)) == 4
        assert rule(FIGURE_6) == 1


def test_condorcet_winner_is_elected():
    for seed in range(30):
        N = preference_matrix(sphere_profile(np.random.default_rng(seed), 100, 5))
        x = condorcet_winner(margin_matrix(N))
        if x is not None:
            assert minimax(N) == schulze(N) == schulze_wv_scalar(N) == x
