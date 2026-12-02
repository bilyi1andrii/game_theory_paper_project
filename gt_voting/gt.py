"""
Optimal mixed strategies of margin game, GT and GTD winners
"""

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy.optimize import linprog

from gt_voting.tolerances import (
    GTD_TIE_TOL,
    LP_FEASIBILITY_TOL,
    SUPPORT_THRESHOLD,
    UNIQUENESS_TOL,
)


@dataclass
class GTResult:
    """
    GT strategy p and whether it is the only optimal one
    """

    p: np.ndarray
    unique: bool

    @property
    def support(self) -> np.ndarray:
        """
        Mask of candidates that can win
        """
        return self.p >= SUPPORT_THRESHOLD


def _linprog(c: np.ndarray, **constraints) -> np.ndarray:
    options = {
        "primal_feasibility_tolerance": LP_FEASIBILITY_TOL,
        "dual_feasibility_tolerance": LP_FEASIBILITY_TOL,
    }
    result = linprog(c, method="highs", options=options, **constraints)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def _normalize(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0, None)
    return p / p.sum()


def solve_lp(M: np.ndarray) -> np.ndarray:
    """
    Some optimal strategy: maximize v subject to M^T p >= v, p a distribution

    Entry y of M^T p is expected margin of p against candidate y
    """
    m = len(M)
    x = _linprog(
        np.r_[np.zeros(m), -1],
        A_ub=np.c_[-M.T, np.ones(m)],
        b_ub=np.zeros(m),
        A_eq=[np.r_[np.ones(m), 0]],
        b_eq=[1],
        bounds=[(0, None)] * m + [(None, None)],
    )
    return _normalize(x[:m])


def solve_lp_shifted(M: np.ndarray) -> np.ndarray:
    """
    Minimize sum(p) subject to (M + w)^T p >= 1
    """
    m = len(M)
    w = np.abs(M).max() + 1
    return _normalize(_linprog(np.ones(m), A_ub=-(M + w).T, b_ub=-np.ones(m)))


def optimal_ranges(M: np.ndarray) -> np.ndarray:
    """
    Smallest and largest p[x] over all optimal strategies, shape (m, 2)
    """
    m = len(M)
    # Symmetric game has value 0, so p is optimal iff M^T p >= 0
    polytope = {"A_ub": -M.T, "b_ub": np.zeros(m), "A_eq": np.ones((1, m)), "b_eq": [1]}
    return np.array(
        [
            [_linprog(s * e, **polytope)[x] for s in (1, -1)]
            for x, e in enumerate(np.eye(m))
        ]
    )


def solve_balanced_qp(M: np.ndarray) -> np.ndarray:
    """
    Optimal strategy with smallest sum of squares
    """
    p = cp.Variable(len(M))
    scaled = M / max(np.abs(M).max(), 1)
    constraints = [cp.NonNeg(p), cp.Zero(cp.sum(p) - 1), cp.NonNeg(scaled.T @ p)]
    problem = cp.Problem(cp.Minimize(cp.sum_squares(p)), constraints)
    problem.solve(
        solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12
    )
    if p.value is None:
        raise RuntimeError(f"QP failed: {problem.status}")
    return _normalize(p.value)


def gt_strategy(M: np.ndarray) -> GTResult:
    """
    Optimal strategy, or most balanced one if there are several
    """
    ranges = optimal_ranges(M)
    # Unique iff no p[x] can change while p stays optimal
    unique = bool((ranges[:, 1] - ranges[:, 0] < UNIQUENESS_TOL).all())
    return GTResult(solve_lp(M) if unique else solve_balanced_qp(M), unique)


def exploitability(M: np.ndarray, p: np.ndarray) -> float:
    """
    Best expected margin of any single candidate against p, 0 iff p is optimal
    """
    return float((M @ p).max())


def gtd_winner(p: np.ndarray) -> int:
    """
    Candidate with largest probability, first one if tied
    """
    return int(np.flatnonzero(p >= p.max() - GTD_TIE_TOL)[0])


def gt_sample(p: np.ndarray, rng: np.random.Generator) -> int:
    """
    One random GT winner
    """
    return int(rng.choice(len(p), p=p))


def gt_expected_margin(M: np.ndarray, p: np.ndarray, y: int) -> float:
    """
    Expected margin of GT winner over candidate y
    """
    return float(p @ M[:, y])
