# TODO

**Legend:** `[S]` Simon, `[J]` Joshua, `[S+J]` both.
**Run tests:** `python -m pytest -q` with the project's `.venv` active (319 tests; the 5 DQN tests need PyTorch).
Background, commands and all results so far: `README.md`.

---

## Now

- [ ] `[S]` Distil the rollout into a rule for two machines: one shot at an idle café outside the rush, and
  skip orders whose second dispenser is taken; measure how much of the +1083 over RushK it recovers
- [ ] `[S]` Several arms (`cafe.n_arms`, README "Several arms (planned)"), then tests for it
- [ ] `[S+J]` Check the exact deadline of the final report and whether the status update was submitted

## Next

- [ ] `[S]` Re-tune RushK / BeliefK for two machines (k, lead, `shot_buffer_max`); they run with the
  one-machine values, on validation seeds 2000+ only
- [ ] `[S]` MCTS on the evaluation seeds with one machine (`scripts/run_mcts.py` is a stub); so far only
  short runs, far below FIFO
- [ ] `[S]` Three DQN training seeds per variant (now one each), so the result is not one lucky or unlucky run
- [ ] Game: second arm, once the env has it
- [ ] Test: the demand feature of the observation follows the belief in the hidden scenario
- [ ] `[J]` remaining env tests: `tests/test_env_single_order.py`, `test_valid_actions.py`,
  `test_clone_and_seeding.py` are still stubs
- [ ] `[S]` Cleanup after the simplification (README, "Proposed simplifications"): delete `env/belief.py` and
  `tests/test_belief.py` (old patience belief, not `rush_belief.py`); drop `ptype` / `patience` / `belief` from
  `demand.py`, `entities.py`, the config and their tests; remove `mcts.root_sampling`; update the docstring at
  the top of `cafe_env.py`; remove the duplicated rush-window check in `config.py`

## For the final report

- [ ] `scripts/evaluate_all.py`: every policy, both scenarios, both cafés, 100 seeds, paired differences
- [ ] Reproduce with repo code what was only computed in scratch runs, or leave it out: clairvoyant upper
  bound, known-window oracle in the hidden scenario (+672 ± 87 vs. FIFO), why noisy planners over-pull
  (pre-pulling at an idle café is worse on average but better in 63% of the sampled futures), saturated
  throughput 1.70 vs. 1.98 drinks/min in the old model
- [ ] `scripts/sweep_load.py`: load sweep (AlwaysK changes sign with the load in the two-machine café)
- [ ] `evaluation/plots.py`: bar chart with CI, wait-time CDF, learning curve
- [ ] Human baseline with `game/` in fair mode (first attempt per seed only)
- [ ] Final report (4–6 pages) with the group contribution section and the AI disclosure: the game is
  AI-generated (approved); tests, docs, parts of `config.py`, result tables and analyses were made with AI
  assistance; simulator, policies, DQN, rollout, MCTS and evaluation code are our own
- [ ] Two peer reviews each

---

## Done

- [x] Proposal
- [x] `[S]` Building blocks with tests: `recipes`, `entities`, `config`, `seeding`, `demand`
- [x] `[J]` `cafe_env.py` (simplified model: no patience types, no abandonment), `policies/base.py`,
  reward telescoping test
- [x] `[S]` Evaluation: `runner.py` (same customers for every policy), `metrics.py` (score, paired
  differences), `scripts/run_baselines.py`
- [x] `[S]` Baselines with tests: Random, FIFO, GcMu, ShotQueue, AlwaysK, RushK
- [x] `[S+J]` Model changes 1 + 2 (Nov 18): shots no longer add machine capacity; shelf life 1 min, `c_waste = 1.0`
- [x] `[S]` Interactive demo `game/` (`python scripts/play.py`), AI-generated, with tests
- [x] `[S]` `env/observation.py`; DQN (network, replay buffer with `tau` and next mask, masked semi-MDP
  Double DQN, `scripts/train_dqn.py`); trained with known and hidden rush
- [x] `[S]` `policies/mcts.py` (open-loop UCT) and `policies/rollout.py` (scenario rollout with a paired test)
- [x] `[S]` Hidden rush: config key, sampled window, Bayes filter (`rush_belief.py`), `env.belief`,
  belief-based `reseed` and observation, `BeliefK` (tuned on validation seeds)
- [x] `[S]` Two machines: rollout vs. RushK +1083 ± 366, vs. BeliefK (hidden) +990 ± 304 (30 seeds each);
  DQN +366 ± 224 vs. FIFO (known window) and +151 ± 211 (hidden), equal to AlwaysK in both
- [x] `[S]` Two machines: MCTS vs. RushK −1129 ± 306 (30 seeds)
- [x] Game: several coffee machines (every unit is a station) and hidden rush (`--hidden`, shows the belief)
- [x] `[S]` Several coffee machines (`cafe.n_coffee_machines`, `configs/two_machines.yaml`,
  `tests/test_multi_machine.py`); baselines evaluated in both scenarios
