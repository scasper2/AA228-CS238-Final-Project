"""
Tests for the interactive game (game/): it must play exactly the same problem as the policies.

- game.sim.TickSim drives CafeEnv tick by tick; results must equal evaluation.runner.run_episode.
- In fair mode, a bot that executes a policy's decisions through the game's own controls
  (walk, take cup, put down, pre-pull, wait) must end with exactly that policy's events and score.
- The same holds with two coffee machines and with the hidden rush; in the hidden scenario the
  screen must not depend on the true rush window while the shift is running.
The GUI tests run headless and are skipped when pygame-ce is not installed.
"""
import os
import random
from pathlib import Path

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # never open a window during tests

from barista.env.cafe_env import CafeEnv
from barista.evaluation.runner import run_episode
from barista.policies.base import make_policy
from barista.utils.config import load_config

from game import sim as gs

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
TWO_MACHINES = Path(__file__).parents[1] / "configs" / "two_machines.yaml"
SHORT = {"time.episode_minutes": 20, "demand.rush_window_min": [5, 12]}
HIDDEN = {"demand.rush_start_range_min": [3, 10]}
POLICIES = ["random", "fifo", "gcmu"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT)


@pytest.fixture(scope="module")
def short_cfg():
    return load_config(DEFAULT, SHORT)


@pytest.fixture(scope="module")
def two_cfg():
    """Two coffee machines, short shift."""
    return load_config(TWO_MACHINES, SHORT)


@pytest.fixture(scope="module")
def hidden_cfg():
    """Two coffee machines and a hidden rush, short shift."""
    return load_config(TWO_MACHINES, {**SHORT, **HIDDEN})


# ---------------------------------------------------------------- game/sim.py (no pygame needed)
@pytest.mark.parametrize("name", POLICIES)
@pytest.mark.parametrize("seed", [1000, 1001, 1007])
def test_tick_driver_matches_run_episode(cfg, name, seed):
    env = CafeEnv(cfg)
    G, events = run_episode(env, make_policy(name, cfg), seed)
    sim = gs.run_policy(cfg, seed, name)
    assert sim.events == events
    assert sim.ret == pytest.approx(G, rel=1e-12, abs=1e-12)
    assert sim.env.t == env.t


@pytest.mark.parametrize("name", POLICIES)
def test_points_are_100x_the_undiscounted_reward(cfg, name):
    sim = gs.run_policy(cfg, 1003, name)
    rw = cfg["reward"]
    waits = [e["wait"] for e in sim.events if e["type"] == "deliver"]
    balks = sum(e["type"] == "balk" for e in sim.events)
    waste = sum(e["type"] == "waste" for e in sim.events)
    expected = 100 * (rw["R0"] * len(waits) - rw["alpha"] * sum(w * w for w in waits)
                      - rw["c_balk"] * balks - rw["c_waste"] * waste)
    assert sim.points == pytest.approx(expected)
    assert sim.trace[-1] == sim.points and len(sim.trace) == sim.env.t + 1


@pytest.mark.parametrize("variant", ["one machine", "two machines"])
def test_destination_predicts_where_the_env_puts_the_cup(short_cfg, two_cfg, variant):
    config = short_cfg if variant == "one machine" else two_cfg
    rng = random.Random(0)
    checked = 0
    for seed in range(1000, 1006):
        sim = gs.TickSim(config, seed)
        while not sim.done():
            env = sim.env
            if env.PRE_SHOT in env.valid_actions():
                clone = env.clone()
                clone._apply(env.PRE_SHOT)
                assert clone.dispensers[clone.unit_idx[gs.shot_station(env)]].occupant == "SHOT"
            for a in [a for a in env.valid_actions() if a < env.N_MAX]:
                predicted = gs.destination(env, env.orders[a])
                clone = env.clone()
                clone._apply(a)
                moved = clone.orders[a]
                actual = "PICKUP" if moved.order_id in gs.delivering_ids(clone) else moved.location
                assert predicted == actual
                checked += 1
            sim.apply(rng.choice(env.valid_actions()))
            sim.tick()
            while not sim.done() and not sim.at_decision():
                sim.tick()
    assert checked > 500


@pytest.mark.parametrize("name", ["random", "rushk", "beliefk"])
def test_tick_driver_matches_run_episode_with_two_machines_and_hidden_rush(hidden_cfg, name):
    env = CafeEnv(hidden_cfg)
    G, events = run_episode(env, make_policy(name, hidden_cfg), 1001)
    sim = gs.run_policy(hidden_cfg, 1001, name)
    assert sim.events == events
    assert sim.ret == pytest.approx(G, rel=1e-12, abs=1e-12)
    assert gs.rush_hidden(hidden_cfg) and not gs.rush_hidden(load_config(DEFAULT))


def test_shots_in_pipeline_counts_brewing_shots(two_cfg):
    sim = gs.TickSim(two_cfg, 1000)
    env = sim.env
    assert gs.shot_station(env) == "COFFEE"
    sim.apply(env.PRE_SHOT)
    sim.tick()
    assert gs.shots_in_pipeline(env) == 1 and gs.shot_station(env) == "COFFEE2"


# ---------------------------------------------------------------- game/app.py (headless pygame)
pygame = pytest.importorskip("pygame", reason="pygame-ce not installed")
from game.app import Game  # noqa: E402


def play_decision(game, policy):
    """Execute one decision of `policy` with the player's controls, then run to the next decision."""
    env = game.sim.env
    action = policy.act(env)
    if action == env.WAIT:
        game.wait_tick()
    elif action == env.PRE_SHOT:
        game.goto(gs.shot_station(env))
        game.pull_shot()
        assert gs.shots_in_pipeline(env) > 0, game.msg
    else:
        order = env.orders[action]
        src, dst = gs.source(order), gs.destination(env, order)
        game.goto(src)
        if src == "CUPS":
            game.select(order.order_id)
        game.interact()
        assert game.carry == order.order_id, game.msg
        game.goto(dst)
        game.interact()
        assert game.carry is None, game.msg
    game.update(game.tick_len)
    while game.screen == "play" and not game.sim.at_decision():
        game.update(game.tick_len)


@pytest.mark.parametrize("name", POLICIES)
def test_fair_mode_reproduces_a_policy_through_the_controls(cfg, name):
    game = Game(cfg, seed=1002, mode="fair", opponents=[name], headless=True, save=False)
    game.start()
    policy = make_policy(name, cfg)
    policy.reset()
    while game.screen == "play":
        play_decision(game, policy)
    ghost = game.ghosts[name]
    assert game.sim.events == ghost.events
    assert game.sim.points == pytest.approx(ghost.points)
    assert game.sim.ret == pytest.approx(ghost.ret)
    assert {r["player"] for r in game.results} == {"YOU", name.upper()}


@pytest.mark.parametrize("name", ["random", "rushk", "beliefk"])
@pytest.mark.parametrize("variant", ["two machines", "two machines, hidden rush"])
def test_fair_mode_reproduces_a_policy_in_the_variants(two_cfg, hidden_cfg, variant, name):
    config = two_cfg if variant == "two machines" else hidden_cfg
    game = Game(config, seed=1002, mode="fair", opponents=[name], headless=True, save=False)
    game.start()
    policy = make_policy(name, config)
    policy.reset()
    steps = 0
    while game.screen == "play":
        play_decision(game, policy)
        steps += 1
        if steps % 25 == 0:
            game.draw()
    game.draw()
    ghost = game.ghosts[name]
    assert game.sim.events == ghost.events
    assert game.sim.points == pytest.approx(ghost.points)
    assert game.sim.ret == pytest.approx(ghost.ret)


def test_walking_is_free_in_fair_mode(short_cfg):
    """Same as above, but the bot really walks (held keys, 60 frames per second) instead of teleporting."""
    game = Game(short_cfg, seed=1003, mode="fair", opponents=["gcmu"], headless=True, save=False)
    game.start()
    policy = make_policy("gcmu", short_cfg)
    policy.reset()

    def walk_to(name):
        target = game.station_x[name]
        while abs(game.px - target) > 5:
            game.held["left"], game.held["right"] = game.px > target, game.px < target
            game.update(1 / 60)
        game.held["left"] = game.held["right"] = False

    while game.screen == "play":
        env = game.sim.env
        action = policy.act(env)
        if action == env.WAIT:
            before = env.t
            game.wait_tick()
            while game.screen == "play" and env.t == before:
                game.update(1 / 60)
        elif action == env.PRE_SHOT:
            walk_to(gs.shot_station(env))
            game.pull_shot()
        else:
            order = env.orders[action]
            src, dst = gs.source(order), gs.destination(env, order)
            walk_to(src)
            if src == "CUPS":
                game.select(order.order_id)
            game.interact()
            walk_to(dst)
            game.interact()
            assert game.carry is None, game.msg
        while game.screen == "play" and not game.sim.at_decision():
            game.update(1 / 60)
    assert game.sim.events == game.ghosts["gcmu"].events
    assert game.sim.points == pytest.approx(game.ghosts["gcmu"].points)


def test_fair_clock_waits_for_the_player(short_cfg):
    game = Game(short_cfg, seed=1000, mode="fair", opponents=[], headless=True, save=False)
    game.start()
    assert game.sim.at_decision()
    game.held["right"] = True                      # walking around costs no simulation time
    for _ in range(200):
        game.update(1 / 60)
    game.held["right"] = False
    assert game.sim.env.t == 0 and game.px > 100
    game.wait_tick()                               # one tap on SPACE = one WAIT tick
    for _ in range(200):
        game.update(1 / 60)
    assert game.sim.env.t == 1


def test_holding_space_waits_until_something_new_happens(short_cfg):
    game = Game(short_cfg, seed=1000, mode="fair", opponents=[], headless=True, save=False)
    game.start()
    first = min(t for t in game.sim.env.arrivals if t > 0)   # first customer after opening
    game.held["wait"] = True
    for _ in range(3000):
        game.update(1 / 60)
    assert game.sim.env.t == first                 # the clock stopped when the customer came in
    game.held["wait"] = False                      # release and press again: waiting continues
    game.update(1 / 60)
    game.held["wait"] = True
    for _ in range(60):
        game.update(1 / 60)
    assert game.sim.env.t > first


def test_arcade_clock_never_stops(short_cfg):
    game = Game(short_cfg, seed=1000, mode="arcade", opponents=[], headless=True, save=False)
    game.start()
    for _ in range(10):
        game.update(game.tick_len)
    assert game.sim.env.t == 10


def test_taking_a_cup_does_not_touch_the_simulation(short_cfg):
    game = Game(short_cfg, seed=1001, mode="fair", opponents=[], headless=True, save=False)
    game.start()
    while not game.waiting_orders():
        game.wait_tick()
        game.update(game.tick_len)
    env = game.sim.env
    before = (env.t, env.valid_actions(), [(o.order_id, o.location, o.step) for o in env.orders])
    game.goto("CUPS")
    game.interact()
    assert game.carry is not None
    assert before == (env.t, env.valid_actions(), [(o.order_id, o.location, o.step) for o in env.orders])
    game.cancel()
    assert game.carry is None


@pytest.mark.parametrize("variant", ["one machine", "two machines, hidden rush"])
@pytest.mark.parametrize("mode", ["fair", "arcade"])
def test_random_key_mashing_never_crashes(short_cfg, hidden_cfg, mode, variant):
    short_cfg = short_cfg if variant == "one machine" else hidden_cfg
    rng = random.Random(7)
    keys = [pygame.K_e, pygame.K_f, pygame.K_q, pygame.K_w, pygame.K_s, pygame.K_SPACE, pygame.K_1, pygame.K_2,
            pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6, pygame.K_EQUALS, pygame.K_MINUS]
    game = Game(short_cfg, seed=1004, mode=mode, opponents=["fifo"], headless=True, save=False)
    game.draw()                                    # title screen
    game.start()
    game.speed_idx = 4
    for frame in range(40000):
        if game.screen != "play":
            break
        if frame % 12 == 0:                        # walk to a random station, like a player would
            game.goto(rng.choice([name for name, _ in game.stations]))
        game.held = {"left": rng.random() < 0.1, "right": rng.random() < 0.1, "wait": rng.random() < 0.5}
        if rng.random() < 0.6:
            game.key(rng.choice(keys))
        game.update(1 / 30)
        if frame % 50 == 0:
            game.draw()
    assert game.screen == "results"                # the shift always ends
    game.draw()
    assert game.results[0]["points"] >= game.results[-1]["points"]


@pytest.mark.parametrize("policy", ["rushk", "beliefk"])
def test_watch_mode_with_two_machines_and_hidden_rush(hidden_cfg, policy):
    game = Game(hidden_cfg, seed=1005, watch=policy, opponents=[], headless=True, save=False)
    game.start()
    while game.screen == "play":
        game.update(game.tick_len)
        game.draw()
    reference = gs.run_policy(hidden_cfg, 1005, policy)
    assert game.sim.events == reference.events
    assert any(d == "COFFEE2" for d in game.station_x)


def test_watch_mode_plays_exactly_like_the_policy(short_cfg):
    game = Game(short_cfg, seed=1005, watch="gcmu", opponents=["fifo", "gcmu"], headless=True, save=False)
    game.start()
    assert list(game.ghosts) == ["fifo"]           # the watched policy is not listed twice
    while game.screen == "play":
        game.update(game.tick_len)
        game.draw()
    reference = gs.run_policy(short_cfg, 1005, "gcmu")
    assert game.sim.events == reference.events
    assert game.sim.points == pytest.approx(reference.points)


def test_results_are_saved_as_csv(short_cfg, tmp_path, monkeypatch):
    import game.app as app
    monkeypatch.setattr(app, "REPO", tmp_path)
    game = Game(short_cfg, seed=1000, mode="fair", opponents=["fifo"], headless=True, save=True)
    game.start()
    policy = make_policy("fifo", short_cfg)
    policy.reset()
    while game.screen == "play":
        play_decision(game, policy)
    assert game.saved_path.parent == tmp_path / "results" / "human"
    lines = game.saved_path.read_text().strip().splitlines()
    assert len(lines) == 3 and lines[0].startswith("player,kind,mode,seed")
    assert {line.split(",")[1] for line in lines[1:]} == {"human", "policy"}


# ---------------------------------------------------------------- several coffee machines
def test_one_machine_keeps_the_classic_layout(short_cfg):
    from game import layout as L

    game = Game(short_cfg, seed=1000, opponents=[], headless=True, save=False)
    assert game.stations == L.STATIONS and game.shelf_x == L.SHELF_X


@pytest.mark.parametrize("machines", [2, 3])
def test_every_unit_is_a_station_and_nothing_overlaps(machines):
    from game import layout as L

    config = load_config(DEFAULT, {**SHORT, "cafe.n_coffee_machines": machines})
    game = Game(config, seed=1000, opponents=[], headless=True, save=False)
    names = [name for name, _ in game.stations]
    assert names[0] == "CUPS" and names[-1] == "PICKUP"
    assert set(names) == set(CafeEnv(config).units) | {"CUPS", "PICKUP"}
    signs = sorted((x - game.font.width(n) // 2 - 3, x + game.font.width(n) // 2 + 3)
                   for n, x in game.stations + [("SHOTS", game.shelf_x)])
    assert signs[0][0] >= 0 and signs[-1][1] <= L.W
    assert all(right <= left for (_, right), (left, _) in zip(signs, signs[1:]))      # signs do not overlap
    xs = sorted(x for _, x in game.stations)
    assert all(b - a >= L.MACH_W for a, b in zip(xs, xs[1:]))                         # machines do not overlap
    assert all(b - a > 2 * L.REACH for a, b in zip(xs, xs[1:]))                       # one station in reach at a time
    game.start()
    game.draw()


def test_too_many_coffee_machines_are_refused():
    config = load_config(DEFAULT, {**SHORT, "cafe.n_coffee_machines": 4})
    with pytest.raises(ValueError, match="coffee machines"):
        Game(config, seed=1000, opponents=[], headless=True, save=False)


def test_a_shot_has_to_be_pulled_at_the_machine_the_env_will_use(two_cfg):
    game = Game(two_cfg, seed=1000, mode="fair", opponents=[], headless=True, save=False)
    game.start()
    env = game.sim.env
    game.goto("WATER")
    game.pull_shot()
    assert gs.shots_in_pipeline(env) == 0                  # not a coffee machine
    game.goto("COFFEE")
    game.pull_shot()
    assert env.dispensers[env.unit_idx["COFFEE"]].occupant == "SHOT"
    while game.sim.arm_busy():
        game.wait_tick()
        game.update(game.tick_len)
    game.goto("COFFEE")
    game.pull_shot()                                        # this machine is taken
    assert gs.shots_in_pipeline(env) == 1 and "COFFEE2" in game.msg
    game.goto("COFFEE2")
    game.pull_shot()
    assert env.dispensers[env.unit_idx["COFFEE2"]].occupant == "SHOT"
    while game.sim.arm_busy():
        game.wait_tick()
        game.update(game.tick_len)
    game.pull_shot()                                        # shelf limit: two shots are on their way
    assert gs.shots_in_pipeline(env) == env.B_MAX == 2


# ---------------------------------------------------------------- hidden rush
def frame(game):
    game.draw()
    return pygame.image.tobytes(game.low, "RGB")


def test_hidden_rush_is_not_shown_while_the_shift_runs(hidden_cfg):
    game = Game(hidden_cfg, seed=1003, mode="fair", opponents=[], headless=True, save=False)
    game.start()
    assert game.hidden
    for _ in range(60):
        game.wait_tick()
        game.update(game.tick_len)
    game.clock_t = 0.0
    before = frame(game)
    r0, r1 = game.sim.env._rush
    game.sim.env._rush = (r0 + 40, r1 + 40)                 # another truth, same observations
    assert frame(game) == before


def test_known_rush_is_shown(short_cfg):
    game = Game(short_cfg, seed=1003, mode="fair", opponents=[], headless=True, save=False)
    game.start()
    assert not game.hidden
    before = frame(game)
    r0, r1 = game.sim.env._rush
    game.sim.env._rush = (r0 + 40, r1 + 40)
    assert frame(game) != before


def test_belief_bar_changes_as_customers_arrive(hidden_cfg):
    game = Game(hidden_cfg, seed=1003, mode="fair", opponents=[], headless=True, save=False)
    game.start()
    env = game.sim.env
    start = gs.rush_profile(env, range(env.T_END))
    assert max(start) < 1.0 and 0.0 in start                # nothing is certain at opening time
    while game.screen == "play" and env.t < env._rush[0] + 60:
        game.wait_tick()
        game.update(game.tick_len)
    later = gs.rush_profile(env, range(env.T_END))
    assert later != start
    assert later[env._rush[0] + 30] > 0.8                    # five minutes into the rush the belief has found it


def test_hidden_rush_is_revealed_on_the_results_screen(hidden_cfg):
    game = Game(hidden_cfg, seed=1000, mode="fair", opponents=[], headless=True, save=False)
    game.start()
    policy = make_policy("fifo", hidden_cfg)
    policy.reset()
    while game.screen == "play":
        play_decision(game, policy)
    before = frame(game)
    r0, r1 = game.sim.env._rush
    game.sim.env._rush = (r0 - 30, r1 - 30)
    assert frame(game) != before
    assert game.results[0]["rush_hidden"] is True and game.results[0]["coffee_machines"] == 2


# ---------------------------------------------------------------- command line
def cli(*argv):
    import argparse

    from game.app import config_from_args
    args = argparse.Namespace(config=str(DEFAULT), rush=None, minutes=None, hidden=False)
    for key, value in zip(argv[::2], argv[1::2]):
        setattr(args, key, value)
    return config_from_args(args)


def test_cli_default_is_the_plain_config():
    assert cli() == load_config(DEFAULT)


def test_cli_hidden_switches_the_hidden_rush_on():
    config = cli("hidden", True)
    assert config["demand"]["rush_start_range_min"] == [10, 30]
    assert gs.rush_hidden(config)


def test_cli_minutes_scales_window_and_hidden_range():
    config = cli("hidden", True, "minutes", 20)
    assert config["time"]["episode_minutes"] == 20
    lo, hi = config["demand"]["rush_start_range_min"]
    start, end = config["demand"]["rush_window_min"]
    assert 0 <= lo <= hi and hi + (end - start) <= 20
    for minutes in range(6, 61):                            # every length gives a valid config
        cli("hidden", True, "minutes", minutes)
        cli("minutes", minutes)


def test_cli_keeps_a_hidden_range_from_the_config_file(tmp_path):
    text = DEFAULT.read_text().replace("rush_start_range_min: null", "rush_start_range_min: [12, 24]")
    path = tmp_path / "hidden.yaml"
    path.write_text(text)
    config = cli("config", str(path))
    assert config["demand"]["rush_start_range_min"] == [12, 24]
