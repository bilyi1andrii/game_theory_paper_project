"""Numerical tolerances."""

# Candidate x is in the support iff p(x) is at least this value.
SUPPORT_THRESHOLD: float = 1e-6

# The optimal strategy is unique iff max p(x) - min p(x) over all optimal
# strategies is below this value for every candidate x.
UNIQUENESS_TOL: float = 1e-7

# Allowed constraint violation in the LP solver. Must be well below
# UNIQUENESS_TOL, or solver error could look like non-uniqueness.
LP_FEASIBILITY_TOL: float = 1e-10

# Probabilities this close to the maximum count as tied in GTD.
GTD_TIE_TOL: float = 1e-9

# The LP and QP solutions count as equal if their L1 distance is below this.
AUTHORS_UNIQUE_L1_TOL: float = 0.02
