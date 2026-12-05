"""
Recreated tables and their distance from paper's numbers
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from gt_voting.experiment import Results
from gt_voting.paper import SYSTEMS
from gt_voting.tolerances import SUPPORT_THRESHOLD

PerProfile = Callable[[Results, str, str], np.ndarray]


def outcome(results: Results, system: str) -> np.ndarray:
    """
    Winners of system, shape (profiles, m)

    GTS marks several winners, GT (exact) gives GT's probabilities
    """
    if system == "GT (exact)":
        return results["p"]
    if system == "GTS":
        return results["p"] >= SUPPORT_THRESHOLD
    return np.eye(results["p"].shape[1], dtype=bool)[results[system]]


def margins(results: Results, x: str, y: str) -> np.ndarray:
    """
    Margin of winner of x over winner of y in every profile
    """
    M = results["N"] - results["N"].transpose(0, 2, 1)
    return np.einsum("ki,kij,kj->k", outcome(results, x), M, outcome(results, y))


def agreement(results: Results, x: str, y: str) -> np.ndarray:
    """
    Whether x and y share a winner in every profile
    """
    return (outcome(results, x) & outcome(results, y)).any(axis=1)


def _table(function, results: Results, systems: list[str]) -> pd.DataFrame:
    values = [[function(results, x, y).sum() for y in systems] for x in systems]
    return pd.DataFrame(values, index=systems, columns=systems)


def margin_table(results: Results) -> pd.DataFrame:
    """
    Sum of margins over all profiles
    """
    return _table(margins, results, SYSTEMS)


def agreement_table(results: Results) -> pd.DataFrame:
    """
    Number of profiles where two systems agree
    """
    return _table(agreement, results, SYSTEMS + ["GTS"])


def standard_error(values: np.ndarray) -> float:
    """
    Standard error of sum of values over profiles
    """
    return float(np.sqrt(len(values)) * np.std(values, ddof=1))


def z_score(values: np.ndarray, target: float) -> float:
    """
    Difference between sum of values and paper's number, in standard errors

    Paper's number has same random error as ours, so error of difference is
    sqrt(2) times standard error of our sum
    """
    error = np.sqrt(2) * standard_error(values)
    return (values.sum() - target) / error if error > 0 else np.nan


def z_table(
    function: PerProfile, results: Results, target: pd.DataFrame
) -> pd.DataFrame:
    """
    z_score of every entry of target table, rows and columns are same systems
    """
    systems = [str(name) for name in target.index]
    values = target.to_numpy()
    z = [
        [z_score(function(results, x, y), values[i, j]) for j, y in enumerate(systems)]
        for i, x in enumerate(systems)
    ]
    return pd.DataFrame(z, index=systems, columns=systems)


def gt_random_vs_exact(results: Results) -> pd.DataFrame:
    """
    Total margin of GT over each system, with one random draw and exact average

    Error is half-width of 95% confidence interval
    """
    rows = {}
    for system in SYSTEMS[:-1]:
        random = margins(results, "GT", system)
        exact = margins(results, "GT (exact)", system)
        rows[system] = {
            "random": random.sum(),
            "random error": 1.96 * standard_error(random),
            "exact": exact.sum(),
            "exact error": 1.96 * standard_error(exact),
        }
    # Adding 0 turns -0.0 into 0.0
    return pd.DataFrame(rows).T.round(1) + 0.0


def shares(results: Results) -> dict[str, float]:
    """
    Percent of profiles with Condorcet winner and with unique strategy
    """
    return {
        "Condorcet winner (%)": 100 * np.mean(results["condorcet"] >= 0),
        "unique strategy (%)": 100 * np.mean(results["unique"]),
    }
