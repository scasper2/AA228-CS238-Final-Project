# TODO

**Legend:** `[S]` Simon, `[J]` Joshua, `[S+J]` both.
**Run tests:** `python -m pytest -q` with the project's `.venv` active (currently about 175 tests).
Background for every decision: `README.md` ("Modelling choices", "Model changes").

---

## Now

- [ ] `[S+J]` Status update: tick this once it is submitted on Gradescope
- [ ] `[S]` `env/observation.py` + tests: fixed-length observation vector and action mask for DQN
  - no belief feature (patience types are gone); time of day and `lam(t)` are allowed while the rush window is fixed
  - remaining shelf life of every buffered shot (shelf life is only 1 min now), not just the oldest
- [ ] `[J]` `policies/mcts.py` + `scripts/run_mcts.py`: open-loop UCT with a baseline rollout
  - compare with **RushK** (+621 ± 88 vs. FIFO at rush 2.0), not only with FIFO
  - `n_iter ∈ {50, 100, 300}`, about 20 seeds first (slow in Python)
- [ ] `[J]` remaining env tests: single-order timing, masking, clone / reseed, random-policy smoke test
  (`tests/test_env_single_order.py`, `test_valid_actions.py`, `test_clone_and_seeding.py` are still stubs)

## Next

- [ ] `[S]` `policies/dqn/`: network, replay buffer (with `tau` and `mask_next`), agent (γ^τ target, masked
  Double DQN), `scripts/train_dqn.py`
- [ ] `[S]` Cleanup after the simplification (README, "Proposed simplifications"): delete `env/belief.py` and
  `tests/test_belief.py`; drop `ptype` / `patience` / `belief` from `demand.py`, `entities.py`, the config and
  their tests
- [ ] `[S+J]` Decide on the **uncertain rush** (README, "Deferred") once MCTS can be compared with RushK:
  needed if MCTS only matches RushK, not needed if it clearly beats it
- [ ] `[S+J]` Open questions from the simplification: keep `R0`? rename `c_abandon`? confirm the POMDP question
  with the TAs

## For the final report

- [ ] `scripts/evaluate_all.py`: baselines + MCTS + DQN on the 100 evaluation seeds, paired differences
- [ ] `scripts/sweep_load.py`: load sweep across rush rates
- [ ] Ablations: with vs. without `pre_shot`; MCTS quality vs. `n_iter`
- [ ] `evaluation/plots.py`: bar chart with CI, wait-time CDF, learning curve
- [ ] Human baseline with `game/` in fair mode (first attempt per seed only)
- [ ] Final report (4–6 pages) or video, with the group contribution section and the AI disclosure
- [ ] Two peer reviews each

---

## Done

- [x] Proposal
- [x] `[S]` Building blocks with tests: `recipes`, `entities`, `config`, `seeding`, `demand`
- [x] `[J]` `cafe_env.py` (simplified model: no patience types, no abandonment), `policies/base.py`,
  reward telescoping test
- [x] `[S]` Evaluation: `runner.py` (same customers for every policy), `metrics.py` (incl. undiscounted
  `score`), `scripts/run_baselines.py`
- [x] `[S]` Baselines with tests: Random, FIFO, GcMu, ShotQueue, AlwaysK, RushK
- [x] `[S+J]` Model changes 1 + 2 (Nov 18): shots no longer add machine capacity
  (`tests/test_shot_capacity.py`); shelf life 1 min, `c_waste = 1.0`
- [x] `[S]` Interactive demo `game/` (`python scripts/play.py`), AI-generated, with tests
