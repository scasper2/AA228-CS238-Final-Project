"""
Belief over each customer's hidden patience type (the POMDP part).

b = P(impatient)

TODO
[ ] on arrival:              b = prior_impatient[drink]          (the order is an observation)
[ ] each tick still waiting: b = b*(1-h_I) / (b*(1-h_I) + (1-b)*(1-h_P))
[ ] helper to sample a type from b and a residual patience ~ Geometric(h_type)
    (used by CafeEnv.resample_hidden_types for MCTS; memorylessness makes this exact)

Test: belief must decrease monotonically while a customer keeps waiting (see tests/test_belief.py).
"""
