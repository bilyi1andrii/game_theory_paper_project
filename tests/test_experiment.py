"""
Tests of simulation and tables
"""

from gt_voting.experiment import Config, analyze, from_frame, sphere_profiles, to_frame
from gt_voting.tables import agreement_table, margin_table

CONFIG = Config(n_profiles=40)


def test_tables_seeds_and_saving():
    results, again = (analyze(sphere_profiles(CONFIG)) for _ in range(2))
    loaded = from_frame(to_frame(results), CONFIG.m)
    for key, values in results.items():
        assert (values == again[key]).all() and (values == loaded[key]).all()

    margin = margin_table(results).to_numpy()
    assert (margin == -margin.T).all()
    agree = agreement_table(results).to_numpy()
    assert (agree == agree.T).all()
    assert (agree.diagonal() == CONFIG.n_profiles).all()
