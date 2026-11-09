"""
Common policy interface so the evaluation runner treats all policies the same.

TODO
[ ] Policy with: name, reset() (per episode), act(env) -> action
    (policies receive the env so heuristics/MCTS can query valid_actions() and clone();
     DQN only uses observation.encode(env) and the mask)
[ ] registry / factory: make_policy(name, config) -> Policy
"""
