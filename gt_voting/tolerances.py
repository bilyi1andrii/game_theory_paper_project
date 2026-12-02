"""
Numerical tolerances
"""

# Candidate x is in support iff p(x) >= this value
SUPPORT_THRESHOLD: float = 1e-6

# Optimal strategy is unique iff max p(x) - min p(x) over all optimal
# strategies is below this value for every x
UNIQUENESS_TOL: float = 1e-7

# Allowed LP constraint violation, must be well below UNIQUENESS_TOL,
# or solver error could look like non-uniqueness
LP_FEASIBILITY_TOL: float = 1e-10

# Probabilities this close to maximum count as tied in GTD,
# must be above QP solver error (about 1e-6)
GTD_TIE_TOL: float = 1e-5

# LP and QP solutions count as equal if their L1 distance is below this
AUTHORS_UNIQUE_L1_TOL: float = 0.02
