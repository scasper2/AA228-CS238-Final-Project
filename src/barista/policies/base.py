"""
Common policy interface so the evaluation runner treats all policies the same.

Policy: name, reset() at the start of every episode, act(env) -> action index.
make_policy(name, config) looks the class up in POLICIES and imports it lazily (no circular imports).
"""

import importlib


class Policy:
    name = "policy"

    def __init__(self, config):
        self.config = config

    def reset(self):
        pass

    def act(self, env):
        raise NotImplementedError


POLICIES = {
    "random": ("barista.policies.heuristics", "RandomPolicy"),
    "fifo": ("barista.policies.heuristics", "FIFO"),
    "gcmu": ("barista.policies.heuristics", "GcMu"),
    "mcts": ("barista.policies.mcts", "MCTSPolicy"),
    "dqn": ("barista.policies.dqn.agent", "DQNPolicy"),
    "shotqueue": ("barista.policies.heuristics", "ShotQueue"),
    "alwaysk": ("barista.policies.heuristics", "AlwaysK"),
    "rushk": ("barista.policies.heuristics", "RushK"),
    "rollout": ("barista.policies.rollout", "RolloutPolicy"),
    "beliefk": ("barista.policies.heuristics", "BeliefK"),
    "rollout_shot": ("barista.policies.rollout", "RolloutShot"),
    "rollout_order": ("barista.policies.rollout", "RolloutOrder"),
}


def make_policy(name, config):
    if name not in POLICIES:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}")
    module_name, class_name = POLICIES[name]
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(config)
