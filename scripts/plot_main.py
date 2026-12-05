"""
Figure 2 of the report: score difference to RushK on the test shifts, with paired 95% confidence intervals.
(written with AI assistance)

    python scripts/plot_main.py                       # reads results/two_main/, writes reports/final/fig_main.pdf
    python scripts/plot_main.py --name two_main --reference rushk --out reports/final/fig_main.pdf
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from barista.evaluation.metrics import paired_difference

LABELS = {"rollout": "Rollout (full)", "rollout_order": "Rollout, order only", "rollout_shot": "Rollout, shot only",
          "dqn": "DQN", "gcmu": "GcMu", "alwaysk": "AlwaysK", "fifo": "FIFO", "mcts": "MCTS", "rushk": "RushK", "beliefk": "BeliefK"}
BLUE, GREY = "#1f5fa8", "#555555"


def load(name):
    """All CSVs of one experiment; only seeds that every policy has (same rule as evaluate_all.py --merge)."""
    files = sorted((Path("results") / name).glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(["policy", "seed"], keep="last")
    n = df.policy.nunique()
    return df.groupby("seed").filter(lambda g: len(g) == n)


def main():
    parser = argparse.ArgumentParser(description="Dot-and-whisker plot of paired score differences.")
    parser.add_argument("--name", default="two_main")
    parser.add_argument("--reference", default="rushk")
    parser.add_argument("--out", default="reports/final/fig_main.pdf")
    args = parser.parse_args()

    df = load(args.name)
    diff = paired_difference(df, args.reference).sort_values("mean_diff").reset_index(drop=True)
    print(f"{df.seed.nunique()} seeds")
    print(diff.round(1).to_string(index=False))

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.45, 2.3))                      # one IEEE column
    for y, row in diff.iterrows():
        color = BLUE if row.policy.startswith("rollout") else GREY
        ax.errorbar(row.mean_diff, y, xerr=row.ci95, fmt="o", color=color, markersize=4, capsize=2.5, linewidth=1.2)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(diff)))
    ax.set_yticklabels([LABELS.get(p, p) for p in diff.policy])
    ax.set_ylim(-0.6, len(diff) - 0.4)
    ax.set_xlabel(f"Score difference to {LABELS.get(args.reference, args.reference)} per shift")
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.4)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print("saved:", out, "and", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
