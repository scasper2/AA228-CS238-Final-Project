"""
Observation encoding for learning agents (DQN) and the action mask.

Fixed-length float vector; slots sorted by arrival:
  per slot (N_MAX): occupied, drink one-hot(4), steps_done/len(recipe),
                    current_step_done, wait/W_NORM, belief_impatient
  global:           dispenser remaining time max(0, busy_until - t) [4] / max, occupied flag [4],
                    len(buffer)/B_MAX,
                    oldest_shot_age/TAU, t/T_END, lam(t)/lam_max

TODO
[ ] encode(env) -> np.ndarray (float32), fixed dimension obs_dim(config)
[ ] mask(env)   -> np.ndarray (bool), same order as the action space in cafe_env.py
[ ] never leak the hidden patience type into the observation (only the belief!)
"""
