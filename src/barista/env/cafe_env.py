"""
CafeEnv: simulator of the single-arm robotic café (semi-MDP with macro actions).

Owns the full TRUE state:
- current tick t (dt = 5 s, episode = T_END ticks)
- pre-generated arrival stream for the episode (see demand.generate_episode)
- order slots (up to N_MAX), re-sorted by arrival after every step: drink, recipe progress,
  arrival tick, current dispenser, ready_at tick, PRIVATE _ptype and _patience (hidden!)
- one DispenserState per dispenser (occupant + busy_until), arm busy-until tick
- buffer of pre-pulled espresso shots with their ages
- per-customer belief P(impatient) (see belief.py)

Public API (agreed, see README "Env API (agreed)"):
    CafeEnv(config: dict)
    reset(seed)                 -> obs   (encoded vector from observation.py)
    step(action)                -> obs, R, done, info
                                   R    = sum_k gamma**k * r_k over the macro (already discounted)
                                   info = {"tau": ticks elapsed, "events": [...]}
                                   raises on invalid actions
    valid_actions()             -> list[int]
    valid_mask()                -> bool array of length n_actions
    orders_view()               -> read-only info per slot: drink, wait, remaining time, belief
    clone()                     -> independent deep copy incl. RNG state (for MCTS)
    reseed(seed)                -> regenerate FUTURE arrivals (MCTS must not know the future)
    resample_hidden_types(rng)  -> redraw _ptype and residual _patience of waiting customers
                                   from their beliefs (residual patience is geometric again)

Events: {"type": "deliver"|"abandon"|"balk"|"waste", "t": int, "order_id": int, "wait": int}

Action space (N_MAX + 2 actions):
    0..N_MAX-1  advance(i): i-th OLDEST open order: start it / move its cup to the next
                dispenser / deliver it
    N_MAX       pre_shot:   pull an espresso shot into the buffer
    N_MAX + 1   wait:       idle for exactly one tick

TODO
[ ] state container (dataclass or plain attributes) + reset(seed):
    load the arrival stream from demand.generate_episode(seed); second RNG for action noise
[ ] apply_macro(a): set arm/dispenser busy times; deliver gives +R0
      placing a cup in dispenser m at tick t:
          order.ready_at = dispenser.busy_until = t + MOVE + dispense[m]   (set BOTH here, nowhere else)
          dispenser.occupant = order_id; free the previous dispenser (occupant = None)
      buffered shot: if the first step is COFFEE and the buffer is non-empty, pop_oldest() and
          skip the coffee step (latte -> straight to MILK with step = 1;
          espresso -> delivered directly, arm busy MOVE + DELIVER, cup never enters a dispenser)
      pre_shot: COFFEE.occupant = "SHOT", COFFEE.busy_until = t + dispense[COFFEE]
[ ] tick(): arrivals from the pre-generated stream, balking when queue is full (-c_balk),
    per-tick wait cost alpha*(2w+1) per waiting customer, abandonment when wait > _patience (-c_a),
    shot release (COFFEE.occupant == "SHOT" and t >= busy_until -> buffer.add(t), occupant = None),
    shot expiry after TAU (-c_s), belief update for every waiting customer
    (all rewards divided by c_abandon -> an abandonment is about -1)
[ ] step(): apply macro, then tick until the arm is free AND some non-wait action is valid
    (auto-skip; wait chosen deliberately = one tick); accumulate R += gamma**k * r_k
[ ] valid_actions(): masking rules
      advance(i): arm free AND slot occupied AND (
          not started and (first dispenser free or (first step COFFEE and shot buffered))
          or current step done and (no next step or next dispenser free))
      pre_shot:  arm free AND COFFEE dispenser free AND len(buffer) < B_MAX
      wait:      always valid
[ ] end of episode at T_END: customers still waiting count as abandoned (-c_a)
[ ] log events (delivery with wait time, abandonment, balk, waste) for metrics.py
[ ] orders_view(), clone(), reseed(), resample_hidden_types()

Notes
- A finished cup still sitting in a dispenser BLOCKS that dispenser ("free" = occupant is None).
- location / dispenser ids are the names from recipes.DISPENSER ("COFFEE", ...).
- Exogenous randomness (arrivals, drinks, types, patience) is pre-generated at reset;
  action-dependent noise uses a SEPARATE generator -> same seed = same customers for every
  policy (common random numbers).
- Slots are always sorted by arrival so action i and observation slot i mean the same thing.
- Policies never read _ptype / _patience.
"""
