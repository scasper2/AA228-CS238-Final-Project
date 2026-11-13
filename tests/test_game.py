"""
Tests for the interactive game (game/): it must play exactly the same problem as the policies.

- game.sim.TickSim drives CafeEnv tick by tick; results must equal evaluation.runner.run_episode.
- In fair mode, a bot that executes a policy's decisions through the game's own controls
  (walk, take cup, put down, pre-pull, wait) must end with exactly that policy's events and score.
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
SHORT = {"time.episode_minutes": 20, "demand.rush_window_min": [5, 12]}
POLICIES = ["random", "fifo", "gcmu"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT)


@pytest.fixture(scope="module")
def short_cfg():
    return load_config(DEFAULT, SHORT)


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


def test_destination_predicts_where_the_env_puts_the_cup(short_cfg):
    rng = random.Random(0)
    checked = 0
    for seed in range(1000, 1006):
        sim = gs.TickSim(short_cfg, seed)
        while not sim.done():
            env = sim.env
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
        game.goto("COFFEE")
        game.pull_shot()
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


def test_walking_is_free_in_fair_mode(short_cfg):
    """Same as above, but the bot really walks (held keys, 60 frames per second) instead of teleporting."""
    from game import layout as L

    game = Game(short_cfg, seed=1003, mode="fair", opponents=["gcmu"], headless=True, save=False)
    game.start()
    policy = make_policy("gcmu", short_cfg)
    policy.reset()

    def walk_to(name):
        target = L.STATION_X[name]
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
            walk_to("COFFEE")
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


@pytest.mark.parametrize("mode", ["fair", "arcade"])
def test_random_key_mashing_never_crashes(short_cfg, mode):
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
            game.goto(rng.choice(["CUPS", "COFFEE", "WATER", "MILK", "FOAM", "PICKUP"]))
        game.held = {"left": rng.random() < 0.1, "right": rng.random() < 0.1, "wait": rng.random() < 0.5}
        if rng.random() < 0.6:
            game.key(rng.choice(keys))
        game.update(1 / 30)
        if frame % 50 == 0:
            game.draw()
    assert game.screen == "results"                # the shift always ends
    game.draw()
    assert game.results[0]["points"] >= game.results[-1]["points"]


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
