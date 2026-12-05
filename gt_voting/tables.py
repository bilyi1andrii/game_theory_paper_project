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
    Mask of winners of system, shape (profiles, m), GTS has several
    """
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


def z_score(values: np.ndarray, target: float) -> float:
    """
    Difference between sum of values and paper's number, in standard errors

    Paper's number has same random error as ours, so error of difference is
    sqrt(2) times standard error of our sum
    """
    error = np.sqrt(2 * len(values)) * np.std(values, ddof=1)
    return (values.sum() - target) / error if error > 0 else np.nan


def z_table(function: PerProfile, results: Results, target: pd.DataFrame) -> pd.DataFrame:
    """
    z_score of every entry of target table
    """
    return pd.DataFrame(
        [
            [z_score(function(results, x, y), target.loc[x, y]) for y in target]
            for x in target.index
        ],
        index=target.index,
        columns=target.columns,
    )
