# TODO: Status Update (due Fri, Nov 13)

**Legend:** `[S]` Simon, `[J]` Joshua, `[S+J]` both.
Suggested split: S = env + evaluation + DQN, J = tests + baselines + MCTS. Swap freely.
**DoD** = definition of done. Do not move on until it holds.

**Progress (by effort):** building blocks done (≈ 7 % of the whole project). The Friday plan is ≈ 50 % of the
project; `cafe_env.py` is the largest single piece. After Friday: DQN, experiments, final report, peer reviews.

**Run tests:** `python -m pytest -q` (with the project's `.venv` active) — currently ~100 tests.

---

## Mon, Nov 9: interfaces + env building blocks

- [x] `[S+J]` Agree on the env API → README, section "Env API (agreed)"
- [x] `[S+J]` Freeze the **v0 scope**: no dispense noise, no spills, no cleaning (those come after the status update)
- [x] `[S+J]` Make the open decisions → README, section "Modelling choices"
- [x] `[S]` `utils/config.py` + `tests/test_config.py`: load YAML, overrides, derived values, validation
- [x] `[S]` `utils/seeding.py` + `tests/test_seeding.py`: `make_rng`, `spawn_rngs`, `seed_everything`, eval/train seeds
- [x] `[S]` `env/recipes.py` + `tests/test_recipes.py`
- [x] `[S]` `env/entities.py`: Order, DispenserState, ShotBuffer + `tests/test_entities.py` (pop_oldest on empty → IndexError)
- [x] `[S]` `env/demand.py` + `tests/test_demand.py`: `arrival_prob`, `sample_*`, `generate_episode(rng, config, t_start)`
- [ ] `[J]` `policies/base.py`: Policy interface + `make_policy(name, config)`
- [ ] `[J]` `env/belief.py`: prior per drink, per-tick update, sampling a type

**DoD:** config loads, and demand sampling produces plausible arrival counts (~0.8/min base, ~2/min rush).

---

## Tue, Nov 10: env complete, tests green

- [ ] `[S]` **next →** `cafe_env.py`: state + `reset(seed)` (loads the pre-generated arrival stream; separate RNG for action-dependent noise)
- [ ] `[S]` `valid_actions()` / `valid_mask()` (masking rules in the docstring; a finished cup blocks its dispenser)
- [ ] `[S]` `apply_macro(a)`: start / move / deliver (+R0), use a buffered shot when available, pre_shot (occupant = "SHOT"); set `ready_at` and `busy_until` together
- [ ] `[S]` `tick()`: arrival from the stream, balk (-c_balk), wait cost α(2w+1), abandonment when wait > pre-drawn patience (-c_a), shot release into the buffer, shot expiry (-c_s), belief update
- [ ] `[S]` `step()`: apply the macro, tick until the arm is free AND a non-wait action is valid (auto-skip), discounted R, `info["tau"]`, events; raise on invalid actions
- [ ] `[S]` episode end at `T_END`: customers still waiting count as abandoned (-c_a)
- [ ] `[S]` `orders_view()`, `clone()`, `reseed()` (regenerates future arrivals), `resample_hidden_types()`
- [ ] `[J]` write the 5 tests in `tests/` (each file's docstring says what to check)
- [ ] `[J]` smoke test: 1000 episodes with random valid actions, no exception

**DoD:** `pytest` green; single-order times correct for all 4 drinks; a clone is independent of the original.

---

## Wed, Nov 11: baselines, evaluation, load tuning

- [ ] `[J]` `heuristics.py`: Random, FIFO, SJF, GcMu (`2αw_i / remaining_i`), Anticipatory(k)
- [ ] `[S]` `evaluation/runner.py`: CRN loop (same seeds for every policy), results as a DataFrame/CSV
- [ ] `[S]` `evaluation/metrics.py`: mean/p95 wait, abandonment rate, balk rate, throughput, waste, return, mean ± 95% CI
- [ ] `[S]` `scripts/run_baselines.py` → `results/baselines/*.csv` + table on stdout
- [ ] `[S+J]` **Tune the load:**
  - measure the coffee dispenser's busy fraction during the rush
  - adjust `rush_rate_per_min` until ρ ≈ 0.8–0.9 and FIFO vs. GcMu differ significantly
  - commit the final values to the config
- [ ] `[S]` `evaluation/plots.py`: bar chart with CI, wait-time CDF

**DoD:** baseline table with 100 seeds and CIs, and at least one figure.

---

## Thu, Nov 12: MCTS + start DQN

- [ ] `[J]` `mcts.py`: open-loop UCT
  - GcMu rollout
  - root sampling flag
  - valid-action filtering per node
  - time per decision
- [ ] `[J]` normalize rewards / scale `c`, then a quick tuning of `c` and `depth`
- [ ] `[J]` `scripts/run_mcts.py` with `n_iter ∈ {50, 100, 300}`
  - **Watch the runtime:** MCTS is slow in Python, so use ~20 seeds for the status update
  - parallelize across seeds with `multiprocessing`
- [ ] `[S]` `env/observation.py`: `encode()` + `mask()` (no hidden type, only the belief!)
- [ ] `[S]` `dqn/network.py`, `replay_buffer.py` (with `tau` + `mask_next`), `agent.py` (γ^τ target, masked Double DQN)
- [ ] `[S]` `scripts/train_dqn.py`: start a first run (overnight)

**DoD:** MCTS numbers next to the baselines; a DQN learning curve exists (even if it isn't good yet).

---

## Fri, Nov 13: status update

- [ ] `[S+J]` Final table: baselines + MCTS (+ preliminary DQN numbers if available)
- [ ] `[S+J]` One figure (bar chart or wait CDF)
- [ ] `[S+J]` 1 page in `reports/status_update/`:
  1. problem recap
  2. changes after feedback (2 methods, macro actions, per-tick reward)
  3. what is done
  4. preliminary results
  5. revised timeline
  6. questions for the TAs
- [ ] `[S]` Submit the PDF on Gradescope (one person submits, adds the other)

---

## Model changes (proposed Nov 13, decide with J)

Reason and numbers: README, section "Proposed model changes". In short: FIFO and GcMu cannot be told
apart, and pulling shots whenever someone waits beats both by about 1900 points because shots add
machine capacity for free.

- [ ] `[S+J]` Decide which of the three changes to adopt
- [ ] 1. `cafe_env.py`: a finished shot needs one more tick to reach the shelf (one line in `_apply`) + a test
      that cups and shots give the same saturated throughput
- [ ] 2. `configs/default.yaml`: `shot_expiry_ticks: 12`, `c_waste: 1.0` (starting point, tune with the baselines)
- [ ] 3. Uncertain rush: `rush_start_range_min` in the config, `sample_rush` in `demand.py`, hidden window +
      `reseed(seed, rush)` in `cafe_env.py`, Bayes filter over the start tick, observation without `lam(t)`, tests
- [ ] Baselines for the changed model in `heuristics.py`: `AlwaysK(k)` (keep k shots while the arm is idle),
      `RushK(k)` (only around the rush; needs a known window, so only without 3), an adaptive rule for 3;
      also "shots whenever someone waits" as the reference for the current model
- [ ] Rerun `scripts/run_baselines.py` and replace the numbers in the README section with our own
- [ ] Evaluation: add the undiscounted score to `metrics.py`; the discounted `return` mostly reflects the
      first minutes of the shift (γ = 0.99 per tick)

---

## After the status update (until the final report)

- [x] Interactive demo `game/` (`python scripts/play.py`): play against the policies; fair mode gives a human baseline in `results/human/`

- [ ] DQN tuning + full evaluation (100 seeds)
- [ ] Load sweep across ρ (`scripts/sweep_load.py`)
- [ ] Ablation: with vs. without `pre_shot` (value of anticipation)
- [ ] Ablation: MCTS with vs. without root sampling (value of information)
- [ ] MCTS: quality vs. `n_iter` (compute trade-off)
- [ ] Optional: spills (Bernoulli p), `clean(m)` + Weibull jams
- [ ] Final report (4–6 pages) or video, plus the group contribution section

---

## Decisions (made Nov 9)

All recorded in the README ("Env API (agreed)" and "Modelling choices"):
customers still waiting at `T_END` count as abandoned · wait = arrival → delivery ·
rewards normalized by `c_abandon` · `N_MAX = 6`, balking reported separately · γ = 0.99 per tick.
