"""
Uniform experience replay for semi-MDP transitions.

Stores (s, a, R, s', done, tau, mask_next).
tau and mask_next are required: the target uses gamma**tau and a masked max over s'.

TODO
[ ] fixed-capacity ring buffer (numpy arrays)
[ ] add(...), sample(batch_size) -> tensors, __len__
"""
