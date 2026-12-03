# AA228-CS238-Final-Project

**Anticipatory Order Scheduling for a Robotic Barista under Stochastic Demand**
Simon Casper, Joshua Holmberg

A robot arm serves a random stream of coffee orders using four kinds of dispensers (coffee, water,
milk, foam). The arm picks macro actions (start / advance / deliver order *i*, pre-pull an espresso
shot, wait) to minimize a convex (quadratic) wait cost under random, time-varying demand.
We compare heuristic baselines (FIFO, generalized cμ rule, rules that pre-pull shots) with a
**scenario rollout**, **MCTS** and **DQN**, in three settings: rush window known, rush start hidden
(policies see only a Bayes filter over it), and a café with two coffee machines.

> **Model simplified (J; in use since mid-November, cleanup of the old fields still open):** hidden
> patience types, belief tracking and abandonment are removed; every customer is eventually served and long waits are penalized by
> the quadratic wait cost instead. Dispense times are deterministic and there is no action noise.
> The only randomness is the arrival stream (who arrives, when, and what they order).
> See [Proposed simplifications](#proposed-simplifications-for-s-to-review) for the reasoning and the
> remaining cleanup. The partial observability that exists now is the hidden rush start (see
> [Variants](#variants)), not customer patience.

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

Last updated Nov 25. Open work is in [TODO.md](TODO.md).

| Module | Owner | Status |
|---|---|---|
| `utils/config.py`, `utils/seeding.py` | S | done + tests |
| `env/recipes.py`, `env/entities.py`, `env/demand.py` | S | done + tests |
| `env/cafe_env.py` | J, S | done (simplified model, model changes 1 + 2, hidden rush, several coffee machines) |
| `env/rush_belief.py` | S | done + tests: Bayes filter over the hidden rush start |
| `env/observation.py` | S | done + tests: observation vector and action mask for DQN |
| `policies/base.py` | J | done (`Policy`, `make_policy`) |
| `policies/heuristics.py` | S | done + tests: Random, FIFO, GcMu, ShotQueue, AlwaysK, RushK, BeliefK |
| `policies/rollout.py` | S | done + tests: scenario rollout on top of a base rule; ablations `rollout_shot`, `rollout_order` |
| `policies/mcts.py` | S | done + tests (mechanics); **not evaluated on the evaluation seeds yet** |
| `policies/dqn/`, `scripts/train_dqn.py` | S | done + tests; trained for one machine (fixed and hidden rush); two machines in training |
| `evaluation/runner.py`, `evaluation/metrics.py`, `scripts/run_baselines.py` | S | done + tests |
| `game/`, `scripts/play.py` | S | done + tests (AI-generated, see `game/README.md`); also two machines and hidden rush |
| several arms (`cafe.n_arms`) | S | **config key exists, the env still has one arm** |
| `scripts/evaluate_all.py` | S | done + tests: any policies on a seed range, one CSV per call, planning time, `--merge` |
| `scripts/run_mcts.py`, `sweep_load.py`, `evaluation/plots.py` | — | stubs |
| env tests `test_env_single_order.py`, `test_valid_actions.py`, `test_clone_and_seeding.py` | J | stubs |
| `env/belief.py`, `tests/test_belief.py` (old patience belief, unused) | — | to delete |

`python -m pytest -q`: 335 tests (the 5 DQN tests are skipped where PyTorch is missing).

## Structure

```
configs/default.yaml           all parameters: one coffee machine, rush window known
configs/two_machines.yaml      variant: two coffee machines, demand 1.6 / 3.5 per min
src/barista/
  env/
    cafe_env.py                simulator + shared API: reset / step / valid_actions / clone / reseed
    entities.py                Order, dispenser state, shot buffer
    recipes.py                 drinks, recipes, dispense times
    demand.py                  arrival rate, rush window (fixed or sampled), pre-generated arrival stream
    rush_belief.py             Bayes filter over the hidden rush start (env.belief)
    observation.py             observation vector + action mask for DQN
  policies/
    base.py                    common Policy interface + make_policy(name, config)
    heuristics.py              Random, FIFO, GcMu, ShotQueue, AlwaysK, RushK, BeliefK
    rollout.py                 scenario rollout: every first action on the same sampled futures
    mcts.py                    open-loop UCT (reseeds future arrivals in each simulation)
    dqn/                       network, replay buffer, semi-MDP Double DQN agent
  evaluation/
    runner.py                  common-random-number evaluation loop
    metrics.py                 wait (mean, p95), balking, waste, discounted return, score, paired differences
    plots.py                   figures for the report (stub)
  utils/                       config loading, seeding
scripts/                       entry points (baselines, DQN training, play.py; the rest are stubs)
game/                          interactive demo: play the café against the policies (see game/README.md)
tests/                         one file per module
results/                       experiment outputs (git-ignored)
reports/                       proposal, status update, final report (LaTeX)
```

## Run

```bash
python -m pytest -q                                                    # all tests
python scripts/run_baselines.py                                        # six rules, 100 seeds, one machine
python scripts/run_baselines.py --config configs/two_machines.yaml     # same with two machines
python scripts/train_dqn.py --steps 1500000                            # -> results/dqn/best.pt
python scripts/train_dqn.py --steps 1500000 --hidden --name dqn_hidden # hidden rush
python scripts/train_dqn.py --config configs/two_machines.yaml --steps 1500000   # -> results/dqn_two/
python scripts/evaluate_all.py --config configs/two_machines.yaml --name two_main --policies rollout mcts --seeds 1030 1100
python scripts/evaluate_all.py --name two_main --merge                 # tables for everything in results/two_main/
python scripts/play.py                                                 # the game
python scripts/play.py --config configs/two_machines.yaml --hidden     # the game: two machines, hidden rush
```

`evaluate_all.py` writes every finished shift at once, so several terminals can share one experiment
(`--name`) with different seed ranges or policies; `--merge` keeps the seeds every policy has, and
`--hidden` switches the hidden rush on. Older tables were made with the snippet below (any set of
policies on the same customers, with paired differences). Overrides use dotted keys; the hidden rush is one override:

```python
from barista.utils.config import load_config
from barista.utils.seeding import eval_seeds
from barista.evaluation.runner import evaluate, save_results
from barista.evaluation.metrics import summary, paired_difference

cfg = load_config("configs/default.yaml", {"demand.rush_start_range_min": [10, 30]})   # or no overrides
df = evaluate(["fifo", "rushk", "beliefk", "rollout"], eval_seeds(cfg)[:30], cfg)
save_results(df, "hidden_rollout")
print(summary(df)); print(paired_difference(df, "fifo"))
```

`dqn` loads the checkpoint named in `dqn.checkpoint`; a network only fits the café it was trained on
(the observation has 67 numbers with one coffee machine, 69 with two).

## Main result: two coffee machines, fresh test shifts

`configs/two_machines.yaml`, rush window known, seeds 1030–1099. No planner had seen these seeds and
nothing was tuned on them (the first look at the rollout used seeds 1000–1029; rules were tuned on
2000–2059). `results/two_main/`, made with `scripts/evaluate_all.py`. Differences to RushK, paired,
± 95% CI; all 70 seeds for every policy.

| Policy | Score | vs. RushK | Wins | Rejected orders per shift | Wasted shots | Planning time per decision |
|---|---|---|---|---|---|---|
| Rollout (base RushK) | 7311 | **+1123 ± 197** | 89% | 7.8 | 1.6 | 189 ms |
| Rollout, order deviations only (`rollout_order`) | 7294 | **+1106 ± 194** | 96% | 7.9 | 0.4 | 32 ms |
| Rollout, shot deviations only (`rollout_shot`) | 6754 | +566 ± 143 | 79% | 8.7 | 1.1 | 109 ms |
| RushK | 6187 | – | – | 9.6 | 0.3 | – |
| DQN | 5625 | −563 ± 243 | 30% | 9.1 | 10.4 | 0.2 ms |
| AlwaysK | 5489 | −699 ± 161 | 14% | 9.4 | 11.2 | – |
| FIFO | 5172 | −1015 ± 182 | 7% | 11.2 | 0 | – |
| MCTS (300 iterations, RushK rollouts) | 4845 | −1343 ± 247 | 6% | 10.2 | 9.9 | 827 ms |

- **The rollout's lead holds on unseen shifts** (first look, seeds 1000–1029: +1083 ± 366).
- **It comes from the order of service.** Against the full rollout, `rollout_order` is −17 ± 124 and
  `rollout_shot` is −557 ± 168. Letting the rollout only choose *which order to advance* gives the
  whole gain, with almost no extra wasted shots and a sixth of the planning time. Better-timed shots
  alone are worth about half as much and add nothing on top: both relieve the same congestion.
- **A hand-written version of the same idea gets part of it.** "Start the oldest order whose second
  station is free" on top of RushK: +432 ± 192 on validation seeds 2000–2059 (scratch run, not in the
  repo). The rollout knows better *when* to reorder.
- **MCTS** has about four to eight times the rollout's planning time per decision and ends below FIFO.
  On five validation shifts run alone (`results/two_budget/`): 770 ms against 100 ms per decision.
  The times in the table are from seven processes sharing the laptop, so read them as ratios.
- **DQN** is again close to AlwaysK: it stocks shots all the time (10 wasted per shift).

## Earlier results

Score = 100 × undiscounted reward per shift, 100 evaluation seeds (1000–1099) unless noted, ± 95% CI.
Differences are paired on the same customer streams.

**One coffee machine** (`configs/default.yaml`, demand 0.8 / 2.0 per min):

| | Rush window known | Rush start hidden (uniform in minute 10–30) |
|---|---|---|
| FIFO (score) | 2342 ± 440 | 2700 |
| GcMu vs. FIFO | −30 ± 41 | |
| ShotQueue vs. FIFO | −322 ± 45 | |
| AlwaysK vs. FIFO | −928 ± 132 | |
| RushK vs. FIFO | +621 ± 88 | +359 ± 99 (acts on the nominal window) |
| BeliefK vs. FIFO | | +353 ± 93 (tuned on seeds 2000–2059) |
| Rollout vs. its base rule (30 seeds) | +5 ± 11 (base RushK) | −12 ± 21 (base BeliefK) |
| DQN (score, 1.5M steps, one training seed) | 1986 ± 579 | 1870 ± 477 |
| MCTS | not evaluated; short runs were far below FIFO (it over-pulls shots) | |

The hidden column uses different customers than the known column (the window belongs to the seed), so
compare within a column. Other DQN runs with the known window: 500k steps 445 ± 840, 500k with guided
exploration 915 ± 651, 1.5M with lr 1e-4 1161 ± 659.

**Two coffee machines** (`configs/two_machines.yaml`, demand 1.6 / 3.5 per min; FIFO then loses 8% of
the customers, similar to 6.5% with one machine), difference to FIFO:

| | Rush window known | Rush start hidden |
|---|---|---|
| FIFO (score) | 5431 | 5807 |
| GcMu | −43 ± 95 | −73 ± 126 |
| ShotQueue | −1435 ± 228 | |
| AlwaysK | +296 ± 188 | +316 ± 186 |
| RushK | +976 ± 165 | +689 ± 147 |
| BeliefK (parameters from the one-machine café) | +913 ± 167 | +742 ± 177 |
| Random | −8459 ± 369 | |
| Rollout vs. its base rule (30 seeds) | **+1083 ± 366** (base RushK, wins 26 of 30) | **+990 ± 304** (base BeliefK, wins 23 of 30) |
| DQN (1.5M steps, one training seed) | +366 ± 224; vs. AlwaysK +70 ± 205 | +151 ± 211; vs. AlwaysK −165 ± 185 |
| MCTS vs. RushK (30 seeds, 300 iterations, RushK rollouts) | −1129 ± 306 (wins 1 of 30) | open |

What these earlier runs say:

- **One machine:** the order of service is not a lever (FIFO ≈ GcMu); stocking shots at the right
  time is; a rule that knows or infers the rush captures that value; rollout only matches its base
  rule and DQN stays below FIFO.
- **Two machines:** rollout beats the best rule by about 1000 points in both scenarios (confirmed
  above for the known window; the hidden rush is still on 30 seeds). It deviates from RushK in only
  about 2% of its decisions (43 of 2043 on seeds 1000–1003): it pulls a shot at an idle café outside
  the rush, and during the rush it sometimes starts a younger order than the oldest. Re-tuning RushK
  (k, lead) on validation seeds gains at most about 60 points, so the gap is not a badly tuned
  baseline.
- **DQN with two machines** is indistinguishable from AlwaysK in both scenarios (7 to 10 wasted shots
  per shift): it learned to stock, not when to stock. With the known window it beats FIFO, with the
  hidden rush it does not (+151 ± 211).
- **MCTS with two machines** ends about 1100 points below the rule it uses for its own rollouts
  (8.9 wasted shots per shift, highest p95 wait). Rollout and MCTS use the same simulator and the same
  base rule; the rollout compares every action on the same sampled futures and deviates only if a
  paired test passes, open-loop UCT does neither.
- AlwaysK moves from far below FIFO (one machine) to above it (two machines), so whether blind
  stocking pays depends on the load.

## Play against the policies

```bash
pip install pygame-ce
python scripts/play.py              # or: --watch gcmu to watch a policy play
```

`game/` is a small pixel-art game on top of `CafeEnv`: you carry the cups yourself and compete
with the policies on the same customers. In fair mode the clock waits at every decision point, so
the human plays the same semi-MDP with the same reward (checked in `tests/test_game.py`); results
go to `results/human/`. The GUI was generated with AI assistance (approved by the course staff)
and does not touch the simulator, the policies or the evaluation. It also plays the variants:
`--config configs/two_machines.yaml` for two coffee machines and `--hidden` for the hidden rush (the
screen then shows the belief instead of the rush window). Details: [game/README.md](game/README.md).

## Env API

```
CafeEnv(config: dict)                        # all parameters from configs/*.yaml, no constants in code
env.reset(seed)             -> obs
env.step(a)                 -> obs, R, done, info
env.valid_actions()         -> list[int]
env.valid_mask()            -> np.ndarray[bool]  (len = n_actions)
env.orders_view()           -> read-only list of per-order dicts for heuristics / planners
env.clone()                 -> independent deep copy (for rollout / MCTS)
env.reseed(seed, rush=None) -> redraw every arrival AFTER the current tick (planners must not know the
                               future); the rush window is sampled from env.belief unless one is given
env.belief                  -> RushBelief: p_rush_now(t), p_rush_within(t, h), expected_arrivals(t, h), sample(rng)
env.units                   -> unit names, e.g. ["COFFEE", "WATER", "MILK", "FOAM", "COFFEE2"]
```

`orders_view()` returns, oldest first, one dict per open order:
`{"slot", "order_id", "drink", "wait", "remaining", "next", "in_dispenser", "ready"}`
(`wait` and `remaining` in ticks; `next` is the next dispenser name or `"deliver"`).

Policies (`policies/base.py`): `name`, `reset()` at the start of every episode, `act(env) -> int`.
`make_policy(name, config)` looks the class up in `POLICIES` (`random`, `fifo`, `gcmu`, `shotqueue`,
`alwaysk`, `rushk`, `beliefk`, `rollout`, `mcts`, `dqn`) and imports it lazily to avoid circular imports.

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
- **Order progress:** `location` is `None` (queue / being delivered) or the name of the unit the cup stands in;
  `step` = index of the current recipe step; `ready_at` = tick when the current dispenser finishes.
  A finished cup stays in its dispenser (blocking it) until the arm moves or delivers it.
- **Dispensers:** free ⇔ `occupant is None`. `occupant` is an order id or `"SHOT"`.
- **Pre-pulled shots:** `pre_shot` occupies COFFEE with `"SHOT"` (arm busy MOVE) for
  `MOVE + dispense[COFFEE] + MOVE` ticks: the last tick moves the finished shot to the shelf, so shots and
  cups have the same machine cycle. Then the shot is in the buffer and its expiry clock starts
  (`shot_expiry_ticks = 12`, i.e. 1 min; an expired shot costs `c_waste = 1.0`). A buffered shot replaces
  the coffee step (the next dispenser must be free); an espresso with a buffered shot is delivered
  directly (MOVE + DELIVER). A shot that is still brewing counts towards the shelf limit
  (`shot_buffer_max`), so the shelf cannot overflow with several machines.
- **Policies never read the true rush window** (`env._rush`) or the future arrivals; they may read
  `env.belief`, which is updated every tick from "a customer came / no customer came".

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
pays. **RushK is the baseline the planners and DQN have to beat.** It uses the known rush window.

**Not planned:** more noise without a decision behind it (random dispense times, spills) and
drink-specific coffee times.

**Evaluation note.** `return` is discounted from t = 0 with γ = 0.99 per tick, so the weight of a reward
halves every 69 ticks (5.8 min) and the rush (ticks 180–420) enters with weights between 0.16 and 0.015.
Report the undiscounted metrics and `score` (both in `metrics.py`); keep γ for planning and learning.

## Variants

Both are switched on by config keys. With the defaults the simulation is exactly the one-machine café
with a known rush; `tests/test_hidden_rush.py` pins this with a known FIFO score (seed 1000: 1412.35).

### Hidden rush (implemented)

- **Config:** `demand.rush_start_range_min: [10, 30]` (default `null` = fixed window). The rush keeps
  its length `rush_window_min[1] - rush_window_min[0]`; its start is uniform over the range, drawn
  first from the seed's random stream, so common random numbers still hold.
- **`demand.py`:** `sample_rush(rng, config)`, `arrival_prob(t, config, rush=None)`,
  `generate_episode(rng, config, t_start=0, rush=None)`.
- **`rush_belief.py`:** exact Bayes filter over all possible start ticks, updated every tick from the
  arrival / no arrival. Measured on 100 shifts: it is sure of the rush (P > 0.8) a median of 21 ticks
  after the start, and its most likely start is within 2 minutes of the truth in 87% of the shifts.
- **`cafe_env.py`:** the true window is private (`env._rush`); `env.belief` is public; `reseed`
  samples a window from the belief, so rollout and MCTS plan over what the policy can know.
- **`observation.py`:** the demand feature is the expected arrival rate under the belief (identical
  to the old feature when the window is fixed).
- **Baseline:** `BeliefK` keeps k shots while `P(rush within lead_ticks) > threshold`
  (k = 2, lead 12 ticks, threshold 0.2). With a known window and RushK's lead it equals RushK.

### Several coffee machines (implemented)

- **Config:** `cafe.n_coffee_machines` (default 1). `configs/two_machines.yaml` sets 2 and raises the
  demand to 1.6 / 3.5 per minute.
- **Units:** every machine is a unit with its own name: `"COFFEE"`, `"COFFEE2"`, ... A recipe step
  names the kind (`"COFFEE"`), the env takes the first free unit of that kind and stores the unit name
  in `order.location`. `env.units`, `env.unit_idx`, `env.unit_kind`; one `DispenserState` per unit, the
  four original units keep positions 0–3.
- **Shots:** `pre_shot` uses any free coffee unit; two shots can brew at once.
- **Observation:** two more numbers per extra machine (67 → 69 with two), so a DQN has to be trained
  per variant.
- **Tests:** `tests/test_multi_machine.py`.

### Several arms (planned)

`cafe.n_arms` is read and validated but the env still has one arm. Plan: `self.arms` = busy-until tick
per arm; `arm_free_at` becomes a property (read: earliest free arm; write: all arms); every place that
sets `arm_free_at` after an action occupies one free arm instead. `step` can then return `tau = 0`
when two arms are free in the same tick. Arms have no positions, so they are interchangeable: a second
arm adds capacity but no new kind of decision.

**Next steps:** see [TODO.md](TODO.md).
