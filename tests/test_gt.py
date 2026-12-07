"""
Tests of GT solver
"""

import numpy as np
import pytest
from helpers import FIGURE_6, ballots_from
from scipy.optimize import linprog

from gt_voting.gt import gt_strategy, gtd_winner, solve_lp
from gt_voting.margins import condorcet_winner, margin_matrix, preference_matrix
from gt_voting.profiles import sphere_profile
from gt_voting.tolerances import SUPPORT_THRESHOLD


def margins_from(m, edges):
    """
    {"AB": 10, ...} -> margin matrix, where A beats B by 10
    """
    M = np.zeros((m, m))
    for (x, y), weight in edges.items():
        i, j = "ABCD".index(x), "ABCD".index(y)
        M[i, j], M[j, i] = weight, -weight
    return M


def exploitability(M, p):
    """
    Best expected margin of any single candidate against p, 0 iff p is optimal
    """
    return (M @ p).max()


def solve_lp_shifted(M):
    """
    LP as in paper with transpose fixed: minimize sum(p) subject to (M + w)^T p >= 1
    """
    w = np.abs(M).max() + 1
    p = linprog(np.ones(len(M)), A_ub=-(M + w).T, b_ub=-np.ones(len(M))).x
    return p / p.sum()


def random_margins(n, count=30, m=5):
    """
    Margin matrices of random sphere profiles
    """
    for seed in range(count):
        ballots = sphere_profile(np.random.default_rng(seed), n, m)
        yield margin_matrix(preference_matrix(ballots))


EXAMPLE = ballots_from({"ABCD": 40, "BCAD": 30, "CABD": 20, "CBAD": 10})


def test_section_1_1():
    N = preference_matrix(EXAMPLE)
    assert N.tolist() == [
        [0, 60, 40, 100],
        [40, 0, 70, 100],
        [60, 30, 0, 100],
        [0, 0, 0, 0],
    ]
    result = gt_strategy(margin_matrix(N))
    assert result.unique
    np.testing.assert_allclose(result.p, [0.5, 0.25, 0.25, 0], atol=1e-9)


def test_lp_as_printed_elects_the_worst_candidate():
    M = margin_matrix(preference_matrix(EXAMPLE))
    w = np.abs(M).max() + 1
    p = linprog(np.ones(4), A_ub=-(M + w), b_ub=-np.ones(4)).x * w
    np.testing.assert_allclose(p, [0, 0, 0, 1], atol=1e-9)


def test_three_cycle():
    rng = np.random.default_rng(0)
    for a, b, c in rng.uniform(1, 100, (5, 3)):
        M = margins_from(3, {"AB": c, "BC": a, "CA": b})
        np.testing.assert_allclose(
            gt_strategy(M).p, np.array([a, b, c]) / (a + b + c), atol=1e-9
        )


APPENDIX_B = {
    "2_0": ({}, [0.5, 0.5]),
    "2_1": ({"AB": 10}, [1, 0]),
    "3_0": ({}, [1 / 3, 1 / 3, 1 / 3]),
    "3_1": ({"BC": 10}, [0.5, 0.5, 0]),
    "3_2a": ({"AC": 10, "BC": 20}, [0.5, 0.5, 0]),
    "3_2b": ({"AB": 10, "AC": 20}, [1, 0, 0]),
    "3_3a": ({"AB": 10, "BC": 10, "CA": 10}, [1 / 3, 1 / 3, 1 / 3]),
    "3_3b": ({"AB": 20, "BC": 30, "CA": 50}, [0.3, 0.5, 0.2]),
    "4_2a": ({"AC": 20, "BD": 10}, [0.5, 0.5, 0, 0]),
    "4_3a": ({"AC": 10, "CD": 10, "DA": 10}, [0.25, 0.25, 0.25, 0.25]),
    "4_3b": ({"AC": 20, "CD": 30, "DA": 50}, [0.217391, 0.275362, 0.362319, 0.144928]),
    "4_4a": ({"BA": 10, "AC": 10, "CD": 10, "DA": 10}, [0, 0.5, 0.5, 0]),
    "4_4b": ({"BA": 10, "AC": 20, "CD": 30, "DA": 50}, [0, 2 / 3, 1 / 3, 0]),
    "4_4c": ({"BA": 10, "AC": 20, "CD": 30, "DB": 50}, [0.6, 0, 0, 0.4]),
    "4_5a": (
        {"BA": 10, "AC": 10, "CD": 10, "DA": 10, "DB": 10},
        [0.222222, 0.166667, 0.388889, 0.222222],
    ),
    "4_5b": (
        {"AB": 10, "AC": 10, "BD": 10, "CD": 10, "DA": 10},
        [1 / 3, 1 / 6, 1 / 6, 1 / 3],
    ),
    "4_6a": (
        {"AB": 10, "AC": 10, "BD": 10, "CB": 10, "CD": 10, "DA": 10},
        [1 / 3, 0, 1 / 3, 1 / 3],
    ),
}


@pytest.mark.parametrize("edges, expected", APPENDIX_B.values(), ids=APPENDIX_B.keys())
def test_appendix_b(edges, expected):
    M = margins_from(len(expected), edges)
    np.testing.assert_allclose(gt_strategy(M).p, expected, atol=1e-5)


def test_figure_6():
    M = margin_matrix(FIGURE_6)
    result = gt_strategy(M)
    assert result.unique
    np.testing.assert_allclose(result.p, [1 / 3, 0, 0.4, 4 / 15, 0], atol=1e-9)
    assert gtd_winner(result.p) == 2
    assert M[2, 1] == 2
    assert result.p @ M[:, 1] == pytest.approx(1.733333, abs=1e-6)


def test_random_profiles():
    for M in random_margins(n=100):
        result = gt_strategy(M)
        assert exploitability(M, result.p) < 1e-6
        support = result.p >= SUPPORT_THRESHOLD
        assert np.abs((M @ result.p)[support]).max() < 1e-6
        x = condorcet_winner(M)
        if x is not None:
            assert result.p[x] == pytest.approx(1)
        assert result.p @ result.p <= solve_lp(M) @ solve_lp(M) + 1e-9
        assert exploitability(M, solve_lp_shifted(M)) < 1e-6


def test_odd_number_of_voters_gives_unique_strategy():
    assert all(gt_strategy(M).unique for M in random_margins(n=101))
