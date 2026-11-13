# AA228-CS238-Final-Project

**Anticipatory Order Scheduling for a Robotic Barista under Stochastic Demand**
Simon Casper, Joshua Holmberg

A single robot arm serves a random stream of coffee orders using four dispensers (coffee, water,
milk, foam). The arm picks macro actions (start / advance / deliver order *i*, pre-pull an espresso
shot, wait) to minimize a convex (quadratic) wait cost under random, time-varying demand.
We compare heuristic baselines (FIFO, SJF, generalized cμ rule) with **MCTS** and **DQN**.

> **Model simplified (J, pending S review):** hidden patience types, belief tracking and
> abandonment are removed; every customer is eventually served and long waits are penalized by
> the quadratic wait cost instead. Dispense times are deterministic and there is no action noise.
> The only randomness is the arrival stream (who arrives, when, and what they order).
> See [Proposed simplifications](#proposed-simplifications-for-s-to-review) for the reasoning and the
> remaining cleanup.

## Setup

Requires Python ≥ 3.10 (3.11 or 3.12 recommended).

macOS / Linux:

```bash
bash setup_env.sh            # creates .venv, installs requirements + this package (editable)
source .venv/bin/activate    # every new terminal
pytest                       # run tests
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\activate       # every new terminal
pip install -r requirements.txt
python -m pytest
```

In VS Code / Jupyter, select the `.venv` interpreter or the kernel "Python (barista)".

## Status

| Module | Owner | Status |
|---|---|---|
| `utils/config.py`, `utils/seeding.py` | S | done + tests |
| `env/recipes.py`, `env/entities.py`, `env/demand.py` | S | done + tests |
| `env/cafe_env.py` | J | **done (simplified model)**, checked: single-order timing, telescoping reward, 300 random-policy episodes, clone/reseed |
| `policies/base.py` | J | done (`Policy`, `make_policy`) |
| `tests/test_reward_telescoping.py` | J | done |
| `env/observation.py` | — | stub (`CafeEnv._obs()` returns `None` until this exists; only DQN needs it) |
| `policies/heuristics.py`, `policies/mcts.py` | J | next |
| `policies/dqn/`, `evaluation/`, `scripts/` | — | stubs |
| remaining env tests (single order, masking, clone/seeding, smoke) | J | next (env now exists) |
| `env/belief.py`, `tests/test_belief.py` | — | **to delete** if the simplification is accepted |

## Structure

```
configs/default.yaml           all parameters (timing, demand, rewards, MCTS, DQN)
src/barista/
  env/
    cafe_env.py                simulator + shared API: reset / step / valid_actions / clone / reseed
    entities.py                Order, dispenser state, shot buffer
    recipes.py                 drinks, recipes, dispense times
    demand.py                  arrival rate lambda(t), drink mix, pre-generated arrival stream
    observation.py             observation vector + action mask for DQN
  policies/
    base.py                    common Policy interface + make_policy(name, config)
    heuristics.py              Random, FIFO, SJF, GcMu, Anticipatory
    mcts.py                    open-loop UCT (reseeds future arrivals in each simulation)
    dqn/                       network, replay buffer, semi-MDP Double DQN agent
  evaluation/
    runner.py                  common-random-number evaluation loop
    metrics.py                 wait (mean, p95), balking, throughput, waste
    plots.py                   figures for status update / report
  utils/                       config loading, seeding
scripts/                       entry points (baselines, MCTS, DQN training, sweeps, play.py)
game/                          interactive demo: play the café against the policies (see game/README.md)
tests/                         sanity tests (each file describes what to check)
notebooks/                     exploration
results/                       experiment outputs (git-ignored)
reports/                       proposal, status update, final report (LaTeX)
```

## Play against the policies

```bash
pip install pygame-ce
python scripts/play.py              # or: --watch gcmu to watch a policy play
```

`game/` is a small pixel-art game on top of `CafeEnv`: you carry the cups yourself and compete
with the policies on the same customers. In fair mode the clock waits at every decision point, so
the human plays the same semi-MDP with the same reward (checked in `tests/test_game.py`); results
go to `results/human/`. The GUI was generated with AI assistance (approved by the course staff)
and does not touch the simulator, the policies or the evaluation. Details: [game/README.md](game/README.md).

## Env API

```
CafeEnv(config: dict)                      # all parameters from configs/*.yaml, no constants in code
env.reset(seed)            -> obs
env.step(a)                -> obs, R, done, info
env.valid_actions()        -> list[int]
env.valid_mask()           -> np.ndarray[bool]  (len = n_actions)
env.orders_view()          -> read-only list of per-order dicts for heuristics / MCTS
env.clone()                -> independent deep copy (for MCTS)
env.reseed(seed)           -> redraw every arrival AFTER the current tick (MCTS must not know the future)
```

`orders_view()` returns, oldest first, one dict per open order:
`{"slot", "order_id", "drink", "wait", "remaining", "next", "in_dispenser", "ready"}`
(`wait` and `remaining` in ticks; `next` is the next dispenser name or `"deliver"`).

Policies (`policies/base.py`): `name`, `reset()` at the start of every episode, `act(env) -> int`.
`make_policy(name, config)` looks the class up in `POLICIES` (`RandomPolicy`, `FIFO`, `SJF`, `GcMu`,
`Anticipatory`, `MCTSPolicy`, `DQNPolicy`) and imports it lazily to avoid circular imports.

### Decisions

1. **Action indices.** `0..N_MAX-1` = `advance(i)` where *i* is the i-th **oldest** open order,
   `N_MAX` = `pre_shot`, `N_MAX+1` = `wait`.
2. **Decision epochs.** `step` returns when the arm is free **and** some action other than `wait`
   is valid. Ticks where only `wait` is possible are skipped automatically and counted in `tau`.
   `wait` stays available as a deliberate choice (one tick) whenever alternatives exist.
3. **Randomness / common random numbers.** `reset(seed)` pre-generates the whole arrival stream
   (Bernoulli arrival per tick with p = λ(t)/ticks_per_min, at most one per tick, drink from the mix).
   Everything else is deterministic. Same seed ⇒ same customers for every policy.
4. **`step` return value.** Own 4-tuple `(obs, R, done, info)`, not the Gymnasium 5-tuple.
   `R = Σ_k γ^k r_k` is already discounted **inside** the macro action; γ lives in the config.
   `info["tau"]` = ticks elapsed.
5. **Invalid actions** raise an exception (catches masking bugs instead of silently turning them into `wait`).
6. **Events.** `info["events"]` is a list of dicts
   `{"type": "deliver" | "balk" | "waste", "t": int, "order_id": int, "wait": int}`.
7. **Units.** Everything inside the env is in ticks (dt = 5 s); minutes only in `metrics.py`.

### Modelling choices

- **Timing (deterministic):** placing a cup in dispenser m at tick t keeps the arm busy MOVE ticks and the cup
  is ready at `t + MOVE + dispense[m]`. Delivering keeps the arm busy DELIVER ticks and the customer has the
  drink at `t + DELIVER`. Single-order totals match `recipes.remaining_time_drink`
  (espresso 7, americano 10, cappuccino 12, latte 11 ticks).
- **Reward per tick:** `-alpha*(2w+1)` per open order (w = ticks since arrival, so a wait W costs `alpha*W^2`
  in total), `+R0` per delivery, `-c_balk` per arrival turned away (queue full), `-c_waste` per expired shot.
  All divided by `c_abandon`, which is now only a scale constant (see open questions).
- **End of episode:** arrivals stop at `T_END`; the episode ends once every remaining order is delivered,
  so every wait is fully charged. Safety cap at `3 * T_END`.
- **Wait time** = arrival → delivery (includes preparation).
- **Queue:** `N_MAX = 6`; an arrival that finds the queue full balks.
- **Discount:** γ = 0.99 per tick (≈ 100 ticks ≈ 8 min effective horizon).
- **Order progress:** `location` is `None` (queue / being delivered) or the dispenser the cup stands in;
  `step` = index of the current recipe step; `ready_at` = tick when the current dispenser finishes.
  A finished cup stays in its dispenser (blocking it) until the arm moves or delivers it.
- **Dispensers:** free ⇔ `occupant is None`. `occupant` is an order id or `"SHOT"`.
- **Pre-pulled shots:** `pre_shot` occupies COFFEE with `"SHOT"` (arm busy MOVE); once done, the shot moves into
  the buffer automatically and its expiry clock starts. A buffered shot replaces the coffee step (the next
  dispenser must be free); an espresso with a buffered shot is delivered directly (MOVE + DELIVER).

## Proposed simplifications (for S to review)

**Why.** Customer patience types cannot be validated or calibrated (no data on patience distributions),
at a robot café customers usually order and pay before preparation starts, so walking out is rare, and the
quadratic wait cost already makes long waits disproportionately expensive. Removing them leaves a fully
observed MDP whose uncertainty is the arrival stream, which is enough for the planning comparison, and
`pre_shot` (betting on future demand) stays as the anticipatory decision that should let MCTS / DQN beat
dispatch rules like GcMu.

**Already done in `cafe_env.py`:** no abandonment, no belief updates, no action-noise generator,
no `resample_hidden_types`, no end-of-day abandonment; episode drains the queue after `T_END`.

**Cleanup still needed if accepted (mostly S's modules):**
- delete `env/belief.py` and `tests/test_belief.py`
- `demand.py`: drop `sample_type`, `sample_patience` and the `ptype` / `patience` fields of `Arrival`
- `entities.Order`: drop `belief`, `_ptype`, `_patience` (the env currently passes `0.0, None, None`)
- `configs/default.yaml` + `config.py`: drop `prior_impatient`, `patience_mean_min`, the derived hazards
- update the tests that reference those fields (`test_demand`, `test_config`, `test_entities`)
- `mcts.py`: no root-sampling flag / value-of-information ablation; `metrics.py`: no abandonment rate
- `observation.py`: no belief feature

**Open questions:**
1. Keep `R0`? Every customer is now served eventually, so it adds the same constant for every policy.
2. Rename `c_abandon` to something like `reward_scale` (it no longer prices an abandonment).
3. Load: with a simple oldest-first policy the default rush of 2.0/min gives 7.1% balking
   (mean wait 1.7 min, p95 3.3 min); 1.6/min gives 2.4%, 1.3/min gives 0.5%. Coffee needs at least
   MOVE + 5 = 6 ticks per cup, so the rush saturates near p ≈ 1/6 per tick (2/min). Tune with the baselines.
4. Does the proposal / TA feedback require the POMDP part? If so, explain the change in the status update.

## Suggested order of work

1. remaining env tests (single order timing, masking, clone/seeding, smoke test)
2. `policies/heuristics.py` + `evaluation/` → baseline table; tune load (rho ≈ 0.8–0.9 in the rush)
3. `policies/mcts.py` → `scripts/run_mcts.py`
4. `env/observation.py` + `policies/dqn/` → `scripts/train_dqn.py`
5. `scripts/evaluate_all.py`, `scripts/sweep_load.py` → figures for the report
