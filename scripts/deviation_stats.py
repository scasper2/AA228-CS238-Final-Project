"""
Where does a rollout policy deviate from its base rule? (analysis for the report, written with AI assistance)

Plays shifts with a rollout policy and records every decision in which it does not take the base rule's
action: what the base rule wanted, what the rollout did, and, when an order is started, whether the
station after the coffee machine was free at that moment.

    python scripts/deviation_stats.py --config configs/two_machines.yaml --policy rollout_order --seeds 1030 1062

Output: a summary on the screen and results/deviations/<policy>_<start>-<end>.json with every deviation.
"""
import argparse
import collections
import json
from multiprocessing import Pool
from pathlib import Path

from barista.env.cafe_env import CafeEnv
from barista.env.recipes import RECIPES
from barista.policies.base import make_policy
from barista.utils.config import load_config


def kind(env, action):
    if action == env.WAIT:
        return "wait"
    if action == env.PRE_SHOT:
        return "shot"
    order = env.orders[action]
    if not order.in_dispenser():
        return "start"
    return "deliver" if order.next_target() == "deliver" else "move"


def next_station_free(env, action):
    """For starting an order: is the station after the coffee machine free right now (True for espresso)?"""
    recipe = RECIPES[env.orders[action].drink]
    return len(recipe) == 1 or env._free_unit(recipe[1]) is not None


def play(job):
    config_path, policy_name, seed = job
    config = load_config(config_path)
    env = CafeEnv(config)
    env.reset(seed)
    policy = make_policy(policy_name, config)
    policy.reset()
    decisions, deviations = 0, []
    while not env.done():
        action, base = policy.act(env), policy.base.act(env)
        decisions += 1
        if action != base:
            row = {"seed": seed, "t": env.t, "base": kind(env, base), "rollout": kind(env, action),
                   "in_rush": bool(env._rush[0] <= env.t < env._rush[1]),
                   "base_drink": env.orders[base].drink if base < env.N_MAX else None,
                   "rollout_drink": env.orders[action].drink if action < env.N_MAX else None}
            if row["base"] == "start":
                row["base_next_free"] = next_station_free(env, base)
            if row["rollout"] == "start":
                row["rollout_next_free"] = next_station_free(env, action)
            deviations.append(row)
        env.step(action)
    return {"seed": seed, "decisions": decisions, "deviations": deviations}


def main():
    parser = argparse.ArgumentParser(description="Count and classify a rollout policy's deviations from its base rule.")
    parser.add_argument("--config", default="configs/two_machines.yaml")
    parser.add_argument("--policy", default="rollout_order")
    parser.add_argument("--seeds", nargs=2, type=int, metavar=("START", "END"), required=True)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()

    jobs = [(args.config, args.policy, seed) for seed in range(args.seeds[0], args.seeds[1])]
    with Pool(args.processes) as pool:
        shifts = pool.map(play, jobs)
    path = Path("results") / "deviations" / f"{args.policy}_{args.seeds[0]}-{args.seeds[1]}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(shifts))

    dev = [d for s in shifts for d in s["deviations"]]
    total = sum(s["decisions"] for s in shifts)
    print(f"{len(shifts)} shifts, {total} decisions, {len(dev)} deviations "
          f"({len(dev) / len(shifts):.1f} per shift, {100 * len(dev) / total:.2f}% of the decisions)")
    print(f"during the rush: {sum(d['in_rush'] for d in dev)} of {len(dev)}")
    print("base rule -> rollout:")
    for (base, rollout), n in collections.Counter((d["base"], d["rollout"]) for d in dev).most_common():
        print(f"  {base:8s} -> {rollout:8s} {n:4d}  ({100 * n / max(len(dev), 1):.0f}%)")
    swaps = [d for d in dev if d["base"] == "start" and d["rollout"] == "start"]
    if swaps:
        print(f"start -> start ({len(swaps)}): another order is started than the oldest")
        print(f"  oldest order's next station occupied:  {sum(not d['base_next_free'] for d in swaps)}")
        print(f"  chosen order's next station free:      {sum(d['rollout_next_free'] for d in swaps)}")
        print(f"  both:                                  {sum(not d['base_next_free'] and d['rollout_next_free'] for d in swaps)}")
        postponed = collections.Counter(d["base_drink"] for d in swaps)
        print("  postponed drink:", dict(postponed.most_common()))
    print("saved:", path)


if __name__ == "__main__":
    main()
