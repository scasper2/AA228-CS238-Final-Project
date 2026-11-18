"""
Common policy interface so the evaluation runner treats all policies the same.

TODO
[x] Policy with: name, reset() (per episode), act(env) -> action
    (policies receive the env so heuristics/MCTS can query valid_actions() and clone();
     DQN only uses observation.encode(env) and the mask)
[x] registry / factory: make_policy(name, config) -> Policy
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
}


def make_policy(name, config):
    if name not in POLICIES:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}")
    module_name, class_name = POLICIES[name]
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(config)