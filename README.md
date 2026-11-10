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

## Env API (agreed)

```
CafeEnv(config: dict)                      # all parameters from configs/*.yaml, no constants in code
env.reset(seed)            -> obs
env.step(a)                -> obs, R, done, info
env.valid_actions()        -> list[int]
env.valid_mask()           -> np.ndarray[bool]  (len = n_actions)
env.orders_view()          -> read-only list of order info for heuristics / MCTS
env.clone()                -> deep copy incl. RNG state
env.reseed(seed)           -> regenerate FUTURE arrivals (MCTS must not know the future)
env.resample_hidden_types(rng) -> redraw hidden type + residual patience of waiting customers from beliefs
```

### Decisions

1. **Action indices.** `0..N_MAX-1` = `advance(i)` where *i* is the i-th **oldest** open order
   (slots are re-sorted by arrival time after every step), `N_MAX` = `pre_shot`, `N_MAX+1` = `wait`.
2. **Decision epochs.** `step` returns when the arm is free **and** some action other than `wait`
   is valid. Ticks where only `wait` is possible are skipped automatically and counted in `tau`.
   `wait` stays available as a deliberate choice whenever alternatives exist.
3. **Randomness / common random numbers.** `reset(seed)` pre-generates the whole exogenous stream
   for the episode: arrival ticks, drinks, hidden patience types, and patience durations
   (geometric, drawn at arrival instead of a per-tick coin flip). Action-dependent randomness
   (dispense noise, later spills) uses a **separate** generator. Same seed ⇒ same customers for every policy.
4. **Hidden information.** The patience type lives in a private attribute (`_ptype`, `_patience`).
   No policy reads it; only `resample_hidden_types()` touches it. DQN sees only `obs` + mask;
   heuristics and MCTS use `orders_view()` (slot, drink, wait, remaining time, belief).
5. **`step` return value.** Own 4-tuple `(obs, R, done, info)`, not the Gymnasium 5-tuple.
   `R = Σ_k γ^k r_k` is already discounted **inside** the macro action; γ lives in the config.
   `info["tau"]` = ticks elapsed. Closing time (`T_END`) is terminal (`done=True`).
6. **Invalid actions** raise an exception (catches masking bugs instead of silently turning them into `wait`).
7. **Events.** `info["events"]` is a list of dicts
   `{"type": "deliver" | "abandon" | "balk" | "waste", "t": int, "order_id": int, "wait": int}`.
8. **Units.** Everything inside the env is in ticks (dt = 5 s); minutes only in `metrics.py`.

### Modelling choices

- **End of episode:** customers still waiting at `T_END` count as abandoned (−c_abandon).
- **Wait time** = arrival → delivery.
- **Reward normalization:** all rewards divided by `c_abandon` (an abandonment ≈ −1); used for MCTS `c` and DQN.
- **Queue:** `N_MAX = 6`; balking (queue full) is reported **separately** from abandonment.
- **Discount:** γ = 0.99 per tick (≈ 100 ticks ≈ 8 min effective horizon, longer than the 2–6 min patience means).
- **Order progress:** `location` is `None` (queue) or the dispenser the cup stands in; `step` = index of the
  current recipe step; `ready_at` = absolute tick when the **current** dispenser finishes (reset on every move).
  A finished cup stays in its dispenser (blocking it) until the arm moves or delivers it.
- **Dispensers:** free ⇔ `occupant is None` (independent of time). `occupant` is an order id or `"SHOT"`.
  When a cup is placed, `order.ready_at` and `dispenser.busy_until` are set together to `t + MOVE + dispense`.
- **Pre-pulled shots:** `pre_shot` occupies COFFEE with `"SHOT"`; once done, the env moves the shot into the
  buffer automatically (no arm action) and its expiry clock starts. A buffered shot replaces the coffee step;
  an espresso with a buffered shot is delivered directly (MOVE + DELIVER).

## Suggested order of work

1. `env/` + `tests/` (single order timing, masking, belief, telescoping reward)
2. `policies/heuristics.py` + `evaluation/` → baseline table; tune load so rho ≈ 0.8–0.9 in the rush
3. `policies/mcts.py` → `scripts/run_mcts.py`
4. `policies/dqn/` → `scripts/train_dqn.py`
5. `scripts/evaluate_all.py`, `scripts/sweep_load.py` → figures for the report
