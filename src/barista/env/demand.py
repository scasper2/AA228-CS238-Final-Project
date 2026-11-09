"""
Stochastic demand model: arrivals, drink mix, and customer patience.

TODO
[ ] lam(t): arrival rate per minute as a function of tick (base rate + rush window),
    e.g. base 0.8/min, rush 2.0/min between minute 15 and 35
[ ] drink_mix(t): categorical distribution over drinks (optionally time-varying)
[ ] patience types: "patient" (mean 6 min), "impatient" (mean 2 min)
      hazard per tick h = dt / mean_patience; patience DURATION ~ Geometric(h), drawn at arrival
      (equivalent to a per-tick coin flip, but independent of the policy's actions -> CRN)
[ ] prior_impatient[drink]: P(impatient | drink), e.g. espresso customers more impatient
[ ] generate_episode(seed, t_start=0) -> list of arrivals (tick, drink, ptype, patience)
      arrival per tick ~ Bernoulli(lam(t)*dt); used by reset() and by reseed() (from t_start on)

Sanity check to document: coffee dispenser is the bottleneck (~2.4 orders/min max);
target utilisation rho ~ 0.8-0.9 during the rush, otherwise all policies look the same.
"""
