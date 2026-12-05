"""
Train the semi-MDP Double DQN agent.

    python scripts/train_dqn.py --steps 1500000                                    # -> results/dqn/
    python scripts/train_dqn.py --config configs/two_machines.yaml --steps 1500000 # -> results/dqn_two/
    python scripts/train_dqn.py --steps 1500000 --hidden --name dqn_hidden         # hidden rush

Options: --seed (0), --lr (overrides dqn.lr), --name (checkpoint folder results/<name>/),
--guide <policy> (half of the exploration steps follow that rule instead of a random action).

Output next to dqn.checkpoint: best.pt (best mean score on validation seeds 2000-2009, checked
every 20 episodes), last.pt and log.csv (episode, step, eps, score, loss, val_score).
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from barista.env.cafe_env import CafeEnv
from barista.env.observation import encode, mask, obs_dim
from barista.evaluation.metrics import episode_metrics
from barista.policies.dqn.agent import DQNAgent
from barista.policies.dqn.replay_buffer import ReplayBuffer
from barista.utils.config import load_config
from barista.utils.seeding import seed_everything, train_seed
from barista.policies.base import make_policy

VALIDATION_SEEDS = range(2000, 2010)
WARMUP = 5000
VALIDATE_EVERY = 20
GUIDE_SHARE = 0.5


def greedy_score(agent, config, seeds):
    """Mean undiscounted score of the agent without exploration."""
    scores = []
    for seed in seeds:
        env = CafeEnv(config)
        env.reset(seed)
        events = []
        while not env.done():
            a = agent.act(encode(env), mask(env), eps=0.0)
            _, R, done, info = env.step(a)
            events.extend(info["events"])
        scores.append(episode_metrics(events, 0.0, config)["score"])
    return float(np.mean(scores))


def train(config, total_steps, seed=0, guide=None):

    seed_everything(seed)
    d = config["dqn"]
    out = Path(d["checkpoint"]).parent
    out.mkdir(parents=True, exist_ok=True)
    agent = DQNAgent(config, seed)
    buffer = ReplayBuffer(
        d["buffer_size"], obs_dim(config), config["derived"]["n_actions"], seed
    )
    env = CafeEnv(config)
    decay_steps = d["eps_decay_fraction"] * total_steps
    step, episode, best = 0, 0, -float("inf")
    rng = np.random.default_rng(seed)
    guide_policy = make_policy(guide, config) if guide else None
    with open(out / "log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "step", "eps", "score", "loss", "val_score"])
    while step < total_steps:
        env.reset(train_seed(episode))
        obs, m = encode(env), mask(env)
        events, losses = [], []
        while not env.done() and step < total_steps:
            eps = max(
                d["eps_end"],
                d["eps_start"] - (d["eps_start"] - d["eps_end"]) * step / decay_steps,
            )

            if rng.random() < eps:
                if guide_policy and rng.random() < GUIDE_SHARE:
                    a = guide_policy.act(env)
                else:
                    a = agent.act(obs, m, eps=1.0)
            else:
                a = agent.act(obs, m, eps=0.0)

            _, R, done, info = env.step(a)
            obs2, m2 = encode(env), mask(env)
            buffer.add(obs, a, R, obs2, done, info["tau"], m2)
            obs, m = obs2, m2
            events.extend(info["events"])
            step += 1
            if len(buffer) >= WARMUP:
                losses.append(agent.update(buffer.sample(d["batch_size"])))
        episode += 1
        score = episode_metrics(events, 0.0, config)["score"]
        val = ""
        if episode % VALIDATE_EVERY == 0:
            val = greedy_score(agent, config, VALIDATION_SEEDS)
            if val > best:
                best = val
                agent.save(d["checkpoint"])
        mean_loss = round(float(np.mean(losses)), 5) if losses else ""
        with open(out / "log.csv", "a", newline="") as f:
            csv.writer(f).writerow(
                [episode, step, round(eps, 3), round(score, 1), mean_loss, val]
            )
        print(
            f"episode {episode}  step {step}  eps {eps:.2f}  score {score:.0f}  val {val}"
        )
    agent.save(out / "last.pt")


def main():
    parser = argparse.ArgumentParser(description="Run DQN")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--guide", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hidden", action="store_true")
    args = parser.parse_args()
    overrides = {}
    if args.name:
        overrides["dqn.checkpoint"] = f"results/{args.name}/best.pt"
    if args.lr is not None:
        overrides["dqn.lr"] = args.lr
    if args.hidden:
        overrides["demand.rush_start_range_min"] = [10, 30]
    config = load_config(args.config, overrides or None)
    steps = args.steps if args.steps is not None else config["dqn"]["total_steps"]
    train(config, steps, args.seed, args.guide)


if __name__ == "__main__":
    main()
