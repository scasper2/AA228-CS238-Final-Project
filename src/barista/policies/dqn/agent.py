"""
Semi-MDP Double DQN with action masking (Mnih et al. 2015, plus Double-DQN target).

Training loop:
    a  = random valid action w.p. eps, else masked argmax Q_online(s)
    s', R, done, info = env.step(a);  store (s, a, R, s', done, info["tau"], mask(s'))
    a* = masked argmax Q_online(s')
    y  = R + (1 - done) * gamma**tau * Q_target(s')[a*]          # gamma**tau, not gamma!
    loss = Huber(Q_online(s)[a], y)
    every target_update steps: Q_target <- Q_online
    eps decays 1.0 -> 0.05 over the first ~30% of training

TODO
[ ] DQNAgent: act(obs, mask, greedy), update(batch), save/load checkpoint
[ ] reward scaling (e.g. divide by c_a) so Q-values stay O(1)
[ ] log episode return, loss, eps to results/ (CSV or TensorBoard)
[ ] greedy policy wrapper implementing policies.base.Policy for evaluation
"""
