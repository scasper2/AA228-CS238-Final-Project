# AA228-CS238-Final-Project

**Anticipatory Order Scheduling for a Robotic Barista under Stochastic Demand**
Simon Casper, Joshua Holmberg

A single robot arm serves a random stream of coffee orders using four dispensers (coffee, water,
milk, foam). The arm picks macro actions (start / advance / deliver order *i*, pre-pull an espresso
shot, wait) to minimize a convex wait cost while customers with hidden patience types may abandon
the queue. We compare heuristic baselines (FIFO, SJF, generalized cμ rule) with **MCTS** and **DQN**.

## Setup

Requires Python ≥ 3.10 (3.11 or 3.12 recommended).

```bash
bash setup_env.sh            # creates .venv, installs requirements + this package (editable)
source .venv/bin/activate    # every new terminal
pytest                       # run tests
```

Manual alternative:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

In VS Code / Jupyter, select the interpreter `.venv/bin/python` or the kernel "Python (barista)".

## Structure

```
configs/default.yaml           all parameters (timing, demand, rewards, MCTS, DQN)
src/barista/
  env/
    cafe_env.py                simulator + shared API: reset / step / valid_actions / clone
    entities.py                Order, dispenser state, shot buffer
    recipes.py                 drinks, recipes, dispense times
    demand.py                  arrival rate lambda(t), drink mix, patience types
    belief.py                  belief update over hidden patience type (POMDP part)
    observation.py             observation vector + action mask for DQN
  policies/
    base.py                    common Policy interface
    heuristics.py              Random, FIFO, SJF, GcMu, Anticipatory
    mcts.py                    open-loop UCT with root sampling
    dqn/                       network, replay buffer, semi-MDP Double DQN agent
  evaluation/
    runner.py                  common-random-number evaluation loop
    metrics.py                 wait (mean, p95), abandonment, throughput, waste
    plots.py                   figures for status update / report
  utils/                       config loading, seeding
scripts/                       entry points (baselines, MCTS, DQN training, sweeps)
tests/                         sanity tests (each file describes what to check)
notebooks/                     exploration
results/                       experiment outputs (git-ignored)
reports/                       proposal, status update, final report (LaTeX)
```

Every module currently contains only a docstring with a TODO list describing what to implement.

## Shared env API (agree on this first)

```
env.reset(seed)            -> obs
env.step(a)                -> obs, R, done, info      # info["tau"] = ticks elapsed
env.valid_actions()        -> list[int]
env.clone()                -> deep copy (MCTS)
```

## Suggested order of work

1. `env/` + `tests/` (single order timing, masking, belief, telescoping reward)
2. `policies/heuristics.py` + `evaluation/` → baseline table; tune load so rho ≈ 0.8–0.9 in the rush
3. `policies/mcts.py` → `scripts/run_mcts.py`
4. `policies/dqn/` → `scripts/train_dqn.py`
5. `scripts/evaluate_all.py`, `scripts/sweep_load.py` → figures for the report
