# TODO: Status Update (due Fri, Nov 13)

**Legend:** `[S]` Simon, `[J]` Joshua, `[S+J]` both.
Suggested split: S = env + evaluation + DQN, J = tests + baselines + MCTS. Swap freely.
**DoD** = definition of done. Do not move on until it holds.

---

## Mon, Nov 9: interfaces + env building blocks

- [ ] `[S+J]` Agree on the env API (see README) and write it down:
  - action indices: `0..N_MAX-1` = advance(i), `N_MAX` = pre_shot, `N_MAX+1` = wait
  - `info` keys: `tau`, `events`
  - event format: `{type: deliver|abandon|balk|waste, t, order_id, wait}`
- [ ] `[S+J]` Freeze the **v0 scope**: no dispense noise, no spills, no cleaning (those come after the status update)
- [ ] `[S+J]` Make the open decisions (see bottom) and record them in the README
- [ ] `[S]` `utils/config.py`: load YAML and derive ticks/min, `T_END`, hazards per tick, `n_actions`, `obs_dim`
- [ ] `[S]` `utils/seeding.py`: `make_rng`, `seed_everything`, fixed eval seeds (1000–1099)
- [ ] `[S]` `env/recipes.py`, `env/entities.py` (Order, dispenser state, ShotBuffer)
- [ ] `[S]` `env/demand.py`: `lam(t)`, drink mix, patience-type sampling
- [ ] `[J]` `policies/base.py`: Policy interface + `make_policy(name, config)`
- [ ] `[J]` `env/belief.py`: prior per drink, per-tick update, sampling a type

**DoD:** config loads, and demand sampling produces plausible arrival counts (~0.8/min base, ~2/min rush).

---

## Tue, Nov 10: env complete, tests green

- [ ] `[S]` `cafe_env.py`: state + `reset(seed)`
- [ ] `[S]` `valid_actions()` / `valid_mask()` (masking rules in the docstring; a finished cup blocks its dispenser)
- [ ] `[S]` `apply_macro(a)`: start / move / deliver (+R0), use a buffered shot when available, pre_shot
- [ ] `[S]` `tick()`: arrival, balk (-c_balk), wait cost α(2w+1), abandonment (-c_a), shot expiry (-c_s), belief update
- [ ] `[S]` `step()`: apply the macro, tick until the arm is free, discounted R, `info["tau"]`, events
- [ ] `[S]` episode end at `T_END` (apply the rule decided on Monday)
- [ ] `[S]` `clone()`, `reseed()`, `resample_hidden_types()`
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

## After the status update (until the final report)

- [ ] DQN tuning + full evaluation (100 seeds)
- [ ] Load sweep across ρ (`scripts/sweep_load.py`)
- [ ] Ablation: with vs. without `pre_shot` (value of anticipation)
- [ ] Ablation: MCTS with vs. without root sampling (value of information)
- [ ] MCTS: quality vs. `n_iter` (compute trade-off)
- [ ] Optional: spills (Bernoulli p), `clean(m)` + Weibull jams
- [ ] Final report (4–6 pages) or video, plus the group contribution section

---

## Open decisions (decide Monday, record in the README)

- [ ] Episode end: what happens to customers still waiting at `T_END`? (Suggestion: they count as abandoned, -c_a.)
- [ ] Wait time = arrival → delivery (recommended) or arrival → start?
- [ ] Reward normalization (e.g. everything / c_abandon) for MCTS `c` and DQN
- [ ] `N_MAX` (queue slots) and whether balking customers count toward the abandonment rate
- [ ] γ per tick (0.99 ≈ 100 ticks ≈ 8 min horizon. Is that enough?)
