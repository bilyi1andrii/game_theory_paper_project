"""
Simulated elections and their results
"""

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gt_voting import rules
from gt_voting.gt import gt_sample, gt_strategy, gtd_winner
from gt_voting.margins import condorcet_winner, margin_matrix, preference_matrix
from gt_voting.profiles import sphere_profile

Results = dict[str, np.ndarray]


@dataclass(frozen=True)
class Config:
    """
    Parameters of simulation
    """

    n_profiles: int = 10_000
    n: int = 100
    m: int = 5
    d: int = 3
    seed: int = 2010


def analyze_profile(ballots: np.ndarray, rng: np.random.Generator) -> dict:
    """
    Winners of all systems and GT strategy for one profile
    """
    N = preference_matrix(ballots)
    M = margin_matrix(N)
    gt = gt_strategy(M)
    condorcet = condorcet_winner(M)
    return {
        "plurality": rules.plurality(ballots),
        "IRV": rules.irv(ballots),
        "Borda": rules.borda(N),
        "minimax": rules.minimax(N),
        "Schulze": rules.schulze(N),
        "GTD": gtd_winner(gt.p),
        "GT": gt_sample(gt.p, rng),
        "condorcet": -1 if condorcet is None else condorcet,
        "unique": gt.unique,
        "N": N,
        "p": gt.p,
    }


def analyze(profiles: Iterable[tuple[np.ndarray, np.random.Generator]]) -> Results:
    """
    Per-profile results, one array per field
    """
    rows = [analyze_profile(ballots, rng) for ballots, rng in profiles]
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def sphere_profiles(config: Config) -> Iterator[tuple[np.ndarray, np.random.Generator]]:
    """
    Profiles with separate random streams for ballots and for GT draw
    """
    for seed in np.random.SeedSequence(config.seed).spawn(config.n_profiles):
        ballots = sphere_profile(
            np.random.default_rng(seed), config.n, config.m, config.d
        )
        yield ballots, np.random.default_rng(seed.spawn(1)[0])


def to_frame(results: Results) -> pd.DataFrame:
    """
    One row per profile, arrays split into columns like N[0], N[1], ...
    """
    columns = {}
    for key, values in results.items():
        if values.ndim == 1:
            columns[key] = values
            continue
        for i, column in enumerate(values.reshape(len(values), -1).T):
            columns[f"{key}[{i}]"] = column
    return pd.DataFrame(columns)


def from_frame(frame: pd.DataFrame, m: int) -> Results:
    """
    Inverse of to_frame
    """
    results = {}
    for key in dict.fromkeys(str(column).split("[", maxsplit=1)[0] for column in frame):
        if key in frame:
            results[key] = frame[key].to_numpy()
            continue
        values = frame.filter(like=f"{key}[").to_numpy()
        shape = (m, m) if values.shape[1] == m * m else (m,)
        results[key] = values.reshape(len(frame), *shape)
    return results


def load_or_run(config: Config, folder: Path) -> Results:
    """
    Load results if they were saved with same config, otherwise simulate and save
    """
    data_file, config_file = folder / "profiles.csv", folder / "config.csv"
    if data_file.exists():
        saved = pd.read_csv(config_file, index_col=0)["value"].to_dict()
        if saved == asdict(config):
            frame = pd.read_csv(data_file, float_precision="round_trip")
            return from_frame(frame, config.m)
    results = analyze(sphere_profiles(config))
    folder.mkdir(parents=True, exist_ok=True)
    to_frame(results).to_csv(data_file, index=False)
    pd.Series(asdict(config), name="value").to_csv(config_file, index_label="key")
    return results
