# AA228-CS238-Final-Project

**Anticipatory Order Scheduling for a Robotic Barista under Stochastic Demand**
Simon Casper, Joshua Holmberg

A single robot arm serves a random stream of coffee orders using four dispensers (coffee, water,
milk, foam). The arm picks macro actions (start / advance / deliver order *i*, pre-pull an espresso
shot, wait) to minimize a convex (quadratic) wait cost under random, time-varying demand.
We compare heuristic baselines (FIFO, generalized cμ rule, rules that pre-pull shots) with **MCTS** and **DQN**.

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
| `policies/heuristics.py` | S | done + tests: Random, FIFO, GcMu, ShotQueue, AlwaysK, RushK |
| `evaluation/runner.py`, `evaluation/metrics.py`, `scripts/run_baselines.py` | S | done (metrics include the undiscounted `score`) |
| model changes 1 + 2 (see [Model changes](#model-changes-adopted-nov-18)) | S + J | done, `tests/test_shot_capacity.py` |
| `game/`, `scripts/play.py` | S | done + tests (AI-generated, see `game/README.md`) |
| `env/observation.py` | S | next (`CafeEnv._obs()` returns `None` until this exists; only DQN needs it) |
| `policies/mcts.py` | J | next |
| `policies/dqn/`, `evaluation/plots.py`, other scripts | — | stubs |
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
    heuristics.py              Random, FIFO, GcMu, ShotQueue, AlwaysK, RushK
    mcts.py                    open-loop UCT (reseeds future arrivals in each simulation)
    dqn/                       network, replay buffer, semi-MDP Double DQN agent
  evaluation/
    runner.py                  common-random-number evaluation loop
    metrics.py                 wait (mean, p95), balking, waste, discounted return, undiscounted score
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
`make_policy(name, config)` looks the class up in `POLICIES` (`random`, `fifo`, `gcmu`, `shotqueue`,
`alwaysk`, `rushk`; `mcts` and `dqn` are registered but not implemented yet) and imports it lazily to
avoid circular imports.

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
- **Pre-pulled shots:** `pre_shot` occupies COFFEE with `"SHOT"` (arm busy MOVE) for
  `MOVE + dispense[COFFEE] + MOVE` ticks: the last tick moves the finished shot to the shelf, so shots and
  cups have the same machine cycle. Then the shot is in the buffer and its expiry clock starts
  (`shot_expiry_ticks = 12`, i.e. 1 min; an expired shot costs `c_waste = 1.0`). A buffered shot replaces
  the coffee step (the next dispenser must be free); an espresso with a buffered shot is delivered
  directly (MOVE + DELIVER).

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

## Model changes (adopted Nov 18)

**Why.** In the first model the baselines could not be told apart and one trick dominated
(100 evaluation seeds, rush 2.0/min; score = 100 x undiscounted reward). These numbers are from
throw-away heuristics run outside the repo on the old model (S, Nov 13):

| Policy (old model) | Score | vs. FIFO |
|---|---|---|
| FIFO | 2342 | – |
| GcMu | 2312 | −30 ± 41 |
| pull a shot whenever someone waits (coffee machine first) | 4202 | +1860 ± 218 |
| … and always keep 2 shots on the shelf | 4954 | +2612 ± 281 |

- **Sequencing is not a lever.** Every drink needs the same time at the only bottleneck (coffee), so
  oldest-first is close to optimal. Drink-specific coffee times did not separate FIFO and GcMu either.
- **Shots added capacity for free.** A finished cup blocks the coffee machine until the arm moves it
  (7 ticks per coffee, 1.70 drinks/min when saturated); a finished shot left by itself (6 ticks,
  1.98 drinks/min). FIFO and GcMu never pull shots, so MCTS / DQN would have won by finding this one
  trick, not by anticipating demand.

**Adopted**

1. **No free capacity from shots** (`cafe_env.py`, `_apply`): a finished shot needs one more tick to
   reach the shelf. Cups and shots have the same 7-tick machine cycle, and a shot only helps if it was
   pulled *before* the customer came. `tests/test_shot_capacity.py` checks the saturated throughput.
2. **Sharper bet** (`configs/default.yaml`): `shot_expiry_ticks: 12` (1 min) and `c_waste: 1.0`.

**Baselines in the changed model** (our code, `scripts/run_baselines.py`, 100 seeds, mean ± 95% CI;
differences are paired on the same customer streams):

| Policy | Score (rush 2.0) | vs. FIFO | Mean wait (min) | Lost (%) | Wasted shots | vs. FIFO at rush 1.6 |
|---|---|---|---|---|---|---|
| FIFO | 2342 ± 440 | – | 1.72 | 6.5 | 0 | – |
| GcMu | 2312 ± 436 | −30 ± 41 | 1.72 | 6.5 | 0 | −5 ± 17 |
| ShotQueue (shot whenever someone waits) | 2021 ± 442 | −322 ± 45 | 1.82 | 7.0 | 0 | −280 ± 40 |
| AlwaysK (keep 2 shots whenever idle) | 1414 ± 435 | −928 ± 132 | 1.30 | 5.2 | 19.4 | −1365 ± 129 |
| RushK (keep 2 shots from 2 min before the rush to its end) | 2963 ± 431 | +621 ± 88 | 1.55 | 5.4 | 0.9 | +331 ± 97 |
| Random | −3605 ± 631 | −5947 ± 294 | 2.02 | 12.4 | 14.7 | −4206 ± 359 |

Shots while customers queue no longer help, blind stocking hurts, and only stocking at the right time
pays. **RushK is the baseline MCTS and DQN have to beat.** It uses the known rush window.

**Deferred: uncertain rush** (decide once MCTS runs; not tested). The rush start would be random per
episode and hidden from the policies, which brings back partial observability with one hidden variable
and makes a hard-coded rule like RushK impossible.
- config: new optional key `demand.rush_start_range_min: [10, 30]`; the length stays
  `rush_window_min[1] - rush_window_min[0]`. Without the key the window is fixed as today.
- `demand.py`: `sample_rush(rng, config) -> (r0, r1)` in ticks, drawn first from the exogenous
  stream; `arrival_prob(t, rush, config)`; `generate_episode(rng, config, t_start=0, rush=None)`
  draws the window when `rush is None`. Common random numbers still hold (the window belongs to the seed).
- `cafe_env.py`: `reset` keeps the true window private (`self._rush`), like the future arrivals;
  `reseed(seed, rush)` regenerates the future for a given window hypothesis.
- belief (small new module): exact Bayes filter over the possible start ticks from the observed
  arrival / no arrival in every tick. It gives `P(rush now)` and lets MCTS sample a start per
  simulation (root sampling). Passing the true window instead is the fully informed ablation.
- `observation.py` (DQN): no `lam(t)`; use `P(rush now)` or arrival counts of the last 1 / 3 / 5 min.
- baselines: "keep k shots while `P(rush now) > p`" or "while more than n arrivals in the last minute".
- `game/`: hide the rush marker in the day bar and the "RUSH HOUR!" label (they show the true window).
- tests: `test_demand` (window tests), `test_config` (new key and its validation).

**Not planned:** more noise without a decision behind it (random dispense times, spills) and
drink-specific coffee times.

**Evaluation note.** `return` is discounted from t = 0 with γ = 0.99 per tick, so the weight of a reward
halves every 69 ticks (5.8 min) and the rush (ticks 180–420) enters with weights between 0.16 and 0.015.
Report the undiscounted metrics and `score` (both in `metrics.py`); keep γ for planning and learning.

## Suggested order of work

1. `policies/mcts.py` → `scripts/run_mcts.py` (J); `env/observation.py` (S)
2. `policies/dqn/` → `scripts/train_dqn.py` (S)
3. remaining env tests (single order timing, masking, clone/seeding, smoke test) and the cleanup listed under
   "Proposed simplifications"
4. decide on the uncertain rush once MCTS can be compared with RushK
5. `scripts/evaluate_all.py`, `scripts/sweep_load.py`, `evaluation/plots.py` → figures for the report
