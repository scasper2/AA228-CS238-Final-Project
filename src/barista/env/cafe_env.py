"""
CafeEnv: simulator of the single-arm robotic café (semi-MDP with macro actions).

Owns the full TRUE state:
- current tick t (dt = 5 s, episode = T_END ticks)
- order slots (up to N_MAX): drink, recipe progress, arrival tick, current dispenser,
  ready_at tick, hidden patience type
- dispenser busy-until ticks, arm busy-until tick
- buffer of pre-pulled espresso shots with their ages
- per-customer belief P(impatient) (see belief.py)

Public API (shared by every policy, agree on this first!):
    reset(seed)                 -> obs
    step(action)                -> obs, R, done, info
                                   R    = discounted reward accumulated during the macro
                                   info = {"tau": ticks elapsed, "events": [...]}
    valid_actions()             -> list[int]
    valid_mask()                -> bool array of length n_actions
    clone()                     -> independent deep copy (for MCTS)
    reseed(seed)                -> replace RNG (for MCTS simulations)
    resample_hidden_types(rng)  -> redraw hidden patience types from current beliefs

Action space (N_MAX + 2 actions):
    0..N_MAX-1  advance(i): start order i / move its cup to the next dispenser / deliver it
    N_MAX       pre_shot:   pull an espresso shot into the buffer
    N_MAX + 1   wait:       idle for exactly one tick

TODO
[ ] state container (dataclass or plain attributes) + reset(seed)
[ ] apply_macro(a): set arm/dispenser busy times; use a buffered shot when the
    first step is COFFEE and the buffer is non-empty; deliver gives +R0
[ ] tick(): arrivals (Bernoulli with prob lam(t)*dt), balking when queue is full (-c_balk),
    per-tick wait cost alpha*(2w+1) per waiting customer, abandonment with hazard[type] (-c_a),
    shot expiry after TAU (-c_s), belief update for every waiting customer
[ ] step(): apply macro, then tick until the arm is free again (wait = one tick);
    accumulate R += gamma**k * r_k
[ ] valid_actions(): masking rules
      advance(i): arm free AND slot occupied AND (
          not started and (first dispenser free or (first step COFFEE and shot buffered))
          or current step done and (no next step or next dispenser free))
      pre_shot:  arm free AND COFFEE dispenser free AND len(buffer) < B_MAX
      wait:      always valid
[ ] end of episode at T_END: decide (and document) how unfinished orders are scored
[ ] log events (delivery with wait time, abandonment, balk, waste) for metrics.py
[ ] clone(), reseed(), resample_hidden_types()

Notes
- A finished cup still sitting in a dispenser BLOCKS that dispenser.
- All randomness goes through ONE np.random.Generator owned by the env
  (required for common random numbers and for clone()).
- Keep slot order = arrival order so observation vectors are consistent.
"""
