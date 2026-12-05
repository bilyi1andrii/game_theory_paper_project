"""
Main experiment: 10,000 sphere profiles, 5 candidates, 100 voters
"""

from pathlib import Path

import pandas as pd

from gt_voting import paper, plots, tables
from gt_voting.experiment import Config, load_or_run

FOLDER = Path("results")


def main() -> None:
    """
    Run simulation, save tables and figures, print shares
    """
    results = load_or_run(Config(), FOLDER)
    tables.margin_table(results).to_csv(FOLDER / "table_margins.csv")
    tables.agreement_table(results).to_csv(FOLDER / "table_agreement.csv")
    z_margins = tables.z_table(tables.margins, results, paper.MARGINS)
    z_agreement = tables.z_table(tables.agreement, results, paper.AGREEMENT)
    plots.closeness_tables(z_margins, z_agreement, FOLDER / "closeness_tables.png")
    plots.closeness_histogram(
        z_margins, z_agreement, FOLDER / "closeness_histogram.png"
    )
    gt = tables.gt_random_vs_exact(results)
    gt.to_csv(FOLDER / "table_gt_random_vs_exact.csv")
    plots.gt_random_vs_exact(gt, FOLDER / "gt_random_vs_exact.png")

    odd = load_or_run(Config(n=101), FOLDER / "101_voters")
    voters = pd.DataFrame({100: tables.shares(results), 101: tables.shares(odd)}).T
    voters.rename_axis("voters").to_csv(FOLDER / "table_voters.csv")

    shares = {
        "Condorcet winner": (results["condorcet"] >= 0, paper.CONDORCET),
        "Unique strategy": (results["unique"], paper.UNIQUE),
    }
    for name, (values, target) in shares.items():
        z = tables.z_score(values, target)
        print(f"{name}: {values.sum()} (paper {target}), z = {z:.2f}")


if __name__ == "__main__":
    main()
