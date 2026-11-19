"""
Metrics computed from episode events.

"""

import numpy as np
import pandas as pd


def episode_metrics(events, G, config):
    """Dict of metrics for one episode (wait times converted to minutes)."""

    tpm = config["derived"]["ticks_per_min"]
    alpha = config["reward"]["alpha"]
    cost = config["reward"]
    waits = [e["wait"] for e in events if e["type"] == "deliver"]
    n_balk = sum(1 for e in events if e["type"] == "balk")
    n_waste = sum(1 for e in events if e["type"] == "waste")
    delivered = len(waits)
    wait_cost = alpha * sum(w**2 for w in waits)
    return {
        "delivered": delivered,
        "mean_wait_min": np.mean(waits) / tpm if waits else float("nan"),
        "p95_wait_min": np.percentile(waits, 95) / tpm if waits else float("nan"),
        "wait_cost": alpha * sum(w**2 for w in waits),
        "balk_rate": n_balk / (len(waits) + n_balk) if len(waits) + n_balk > 0 else 0.0,
        "waste": n_waste,
        "return": G,
        "score": 100
        * (
            cost["R0"] * delivered
            - wait_cost
            - cost["c_balk"] * n_balk
            - cost["c_waste"] * n_waste
        ),
    }


def summary(df):
    """Mean and 95% CI half-width (1.96 * std / sqrt(n)) per policy and metric."""
    ...
    metric_cols = [c for c in df.columns if c not in ("policy", "seed")]
    g = df.groupby("policy")[metric_cols]
    mean = g.mean()
    ci = 1.96 * g.std() / np.sqrt(g.count())
    table = mean.round(3).astype(str) + "±" + ci.round(3).astype(str)
    return table


def paired_difference(df, reference, metric="score"):
    p = df.pivot(index="seed", columns="policy", values=metric)
    rows = []
    for policy in p.columns:
        if policy == reference:
            continue
        d = p[policy] - p[reference]
        rows.append(
            {
                "policy": policy,
                "mean_diff": d.mean(),
                "ci95": 1.96 * d.std() / np.sqrt(len(d)),
                "wins": (d > 0).mean(),
            }
        )
    return pd.DataFrame(rows)
