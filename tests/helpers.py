"""
Shared test data
"""

import numpy as np


def ballots_from(counts):
    """
    {"ABC": 2, ...} -> ballot array
    """
    return np.array(
        [["ABCDE".index(c) for c in b] for b, k in counts.items() for _ in range(k)]
    )


FIGURE_6 = np.array(
    [
        [0, 18, 11, 21, 21],
        [12, 0, 14, 17, 19],
        [19, 16, 0, 10, 10],
        [9, 13, 20, 0, 30],
        [9, 11, 20, 0, 0],
    ]
)
