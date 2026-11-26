# Robo Barista: play against the algorithms

A small pixel-art game on top of the project's simulator. You are the barista robot: walk along
the machines, carry cups by hand, and try to beat FIFO, GcMu and the other policies on the
**same customers, with the same rules and the same reward**.

> The code in `game/` was generated with AI assistance (approved by the course staff). It only
> reads and drives `barista.env.cafe_env.CafeEnv`; it does not change the simulator, the policies
> or the evaluation code.

## Run

```bash
pip install pygame-ce            # once (already listed in requirements.txt)
python scripts/play.py           # title screen, then play
```

| Command | What it does |
|---|---|
| `python scripts/play.py --mode fair` | start directly in fair mode |
| `python scripts/play.py --seed 1007` | another customer stream (default: first evaluation seed, 1000) |
| `python scripts/play.py --watch gcmu` | watch a policy play |
| `python scripts/play.py --opponents fifo gcmu mcts` | choose the rivals (unimplemented ones are skipped) |
| `python scripts/play.py --minutes 20` | shorter shift (the rush window is scaled) |
| `python scripts/play.py --rush 1.6` | other rush arrival rate |
| `python scripts/play.py --scale 4` | window zoom |

## Controls

| Key | Action |
|---|---|
| `A` / `D` or arrow keys | walk |
| `E` | take a cup / put it down (at CUPS: new cup for the highlighted ticket) |
| `W` / `S` or `1`–`6` | choose the order that gets the next new cup |
| `F` | pre-pull an espresso shot (at the coffee machine, hands empty) |
| `SPACE` | fair mode: let time pass (hold = wait until something new happens) |
| `Q` | put the cup back |
| `P`, `+` / `-`, `H` | pause, speed, help |

Workflow for a latte: take a cup at CUPS, put it in COFFEE, take it out when it is done, put it in
MILK, take it out, hand it over at PICKUP. The yellow sign shows where the cup in your hands has to
go. If a pre-pulled shot is on the shelf, a new cup skips the coffee machine.

## Why the comparison is fair

Everything that changes the simulation is one macro action of `CafeEnv`:

| In the game | In the simulator |
|---|---|
| put a cup down at its destination / hand it over | `advance(i)` |
| press `F` at the coffee machine | `pre_shot` |
| a tick passes without one of the two | `wait` |

Taking a cup and walking are only game-layer state. In **fair mode** the clock stops at every
decision point (arm free and something other than `wait` is possible) and only continues when
you act or press `SPACE`, so walking and thinking cost no simulation time. You therefore solve
exactly the semi-MDP the policies solve. `tests/test_game.py` checks this: a bot that executes a
policy's decisions through the game's own controls ends with exactly that policy's events,
score and discounted return.

**Arcade mode** runs in real time (walking and thinking cost ticks). It is for fun and is marked
as such in the results.

## Limits

The game draws and drives the default café: one coffee machine, one arm. With
`cafe.n_coffee_machines > 1` it is not usable yet. In the hidden-rush scenario it would still show
the nominal rush window in the day bar, so it has no switch for that scenario yet.

## Score

`score = 100 x undiscounted reward` (before the division by `c_abandon`):
+100·R0 per drink, −100·alpha·W² for a wait of W ticks (charged tick by tick, shown on every
ticket), −100·c_balk per customer who finds the queue full, −100·c_waste per expired shot.
The rivals' scores in the ranking are their scores at the same tick of the shift.

After a human shift, the table (same metrics as `evaluation/metrics.py`, plus the score) is
saved to `results/human/<timestamp>_seed<seed>_<mode>.csv`. For a clean human baseline, count
only the first attempt on a seed (column `attempt`): replaying a seed means knowing the
customers in advance, which no policy does.

## Files

| File | Content |
|---|---|
| `sim.py` | tick-level driver around `CafeEnv`, rival runs, cup destination, score (no pygame) |
| `app.py` | the pygame application: input, clock modes, drawing |
| `art.py`, `pixelfont.py`, `layout.py` | pixel art and a 5x7 font built from code (no asset files) |

`sim.py` calls `CafeEnv._apply` and `CafeEnv._tick` (the two methods `step()` is made of) to
advance one tick at a time. If the simulator's internals change, `tests/test_game.py` will say so.
