# GT voting system: replication of Rivest & Shen (2010)

Rivest and Shen propose GT, a voting system that treats an election as a
two-player zero-sum game and picks the winner by a lottery that no other system
can beat on average. This repository implements GT and recreates the paper's
comparison of GT with other voting systems.

- Paper: [An Optimal Single-Winner Preferential Voting System Based on Game Theory](https://people.csail.mit.edu/rivest/gt/latest_full.pdf)
- Report: [Report Link](gt_project_report_bilyi_kyrylova.pdf)

## Team
- Andrii Bilyi: https://github.com/bilyi1andrii
- Iryna Kyrylova: https://github.com/hhafiya


## What we recreate

- **Figure 4**: total margins between plurality, IRV, Borda, minimax, Schulze,
  GTD and GT over 10,000 random elections
- **Figure 5**: how often each pair of systems picks the same winner
- Additionally: GT with exact averaging vs one random draw, and 100 vs 101 voters

## Setup

Python 3.13:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/run_main.py # experiment
python -m pytest # tests
```

## Output

All files go to `results/`.

| File | Contents |
|---|---|
| `table_margins.csv` | Recreated Figure 4 |
| `table_agreement.csv` | Recreated Figure 5 |
| `closeness_tables.png` | Distance of every entry from paper's, in standard errors |
| `closeness_histogram.png` | All these distances against what luck alone would give |
| `table_gt_random_vs_exact.csv`, `gt_random_vs_exact.png` | GT with one random draw vs exact average |
| `table_voters.csv` | Condorcet winners and unique GT lotteries with 100 vs 101 voters |
| `profiles.csv`, `config.csv` | Raw results of every election and run settings |

## Code

| Module | Purpose |
|---|---|
| `profiles.py` | Random elections: voters and candidates on a sphere |
| `margins.py` | Pairwise preference and margin matrices |
| `gt.py` | GT lottery, uniqueness test, GT and GTD winners |
| `rules.py` | Plurality, IRV, Borda, minimax, Schulze |
| `experiment.py` | Runs all systems on many elections, saves and loads results |
| `tables.py` | Recreated tables and comparison with paper |
| `plots.py` | Figures |
| `paper.py` | Numbers reported in paper |
| `tolerances.py` | Numerical tolerances |
