"""
Election profiles: int arrays of shape (n, m), one ranking per row, best first
"""

import numpy as np


def _sphere_points(rng: np.random.Generator, k: int, d: int) -> np.ndarray:
    """
    k uniform points on unit sphere in R^d (normalized Gaussians)
    """
    x = rng.standard_normal((k, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def sphere_profile(rng: np.random.Generator, n: int, m: int, d: int = 3) -> np.ndarray:
    """
    Voters and candidates are random points, voters rank by distance
    """
    candidates = _sphere_points(rng, m, d)
    voters = _sphere_points(rng, n, d)
    # |v - c|^2 = 2 - 2 dot(v, c) on unit sphere, so closer = larger dot product
    return np.argsort(-voters @ candidates.T, axis=1, kind="stable")


def impartial_culture_profile(rng: np.random.Generator, n: int, m: int) -> np.ndarray:
    """
    Every voter picks uniformly random ranking
    """
    return rng.permuted(np.tile(np.arange(m), (n, 1)), axis=1)
