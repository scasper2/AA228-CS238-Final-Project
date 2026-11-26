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
| `python scripts/play.py --config configs/two_machines.yaml` | café with two coffee machines (and the higher demand of that config) |
| `python scripts/play.py --hidden` | hidden rush: the start is random and not shown, see below |
| `python scripts/play.py --config configs/two_machines.yaml --hidden --opponents fifo rushk beliefk` | both, against the rules from the report |
| `python scripts/play.py --scale 4` | window zoom |

## Controls

| Key | Action |
|---|---|
| `A` / `D` or arrow keys | walk |
| `E` | take a cup / put it down (at CUPS: new cup for the highlighted ticket) |
| `W` / `S` or `1`–`6` | choose the order that gets the next new cup |
| `F` | pre-pull an espresso shot (at a coffee machine, hands empty) |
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

## Variants of the café

Both come from the config; the game adds no rules of its own.

**Several coffee machines** (`cafe.n_coffee_machines`, up to 3 fit on the screen). Every unit of the
simulator (`COFFEE`, `COFFEE2`, ...) is a station. Which machine a cup or a shot goes to is not a
decision in the simulator: it always takes the first free one. The game therefore shows that machine
as the destination (yellow sign and arrow), and `F` works at the machine the simulator would use.
Shots that are still brewing count towards the shelf limit.

**Hidden rush** (`--hidden`, or a config with `demand.rush_start_range_min`). The rush window is
not shown. Instead of "RUSH HOUR!" the top bar shows `RUSH? 37%`, and the day bar shows for every
time of the day how likely the rush is on then. Both come from `env.belief`, the Bayes filter the
policies are allowed to read, so the player has the same information as BeliefK or the rollout
(`tests/test_game.py` checks that the screen does not change when only the true window changes).
The true window is revealed on the results screen. With `--minutes`, the hidden range is scaled
like the rush window.

**Several arms** are not in the simulator yet, so the game has one barista.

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
| `sim.py` | tick-level driver around `CafeEnv`, rival runs, cup destination, shot machine, belief profile, score (no pygame) |
| `app.py` | the pygame application: input, clock modes, drawing |
| `art.py`, `pixelfont.py`, `layout.py` | pixel art and a 5x7 font built from code (no asset files) |

`sim.py` calls `CafeEnv._apply` and `CafeEnv._tick` (the two methods `step()` is made of) to
advance one tick at a time, and `CafeEnv._free_unit` to know which machine the simulator would use. If the simulator's internals change, `tests/test_game.py` will say so.
