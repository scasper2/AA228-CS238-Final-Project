"""
Stochastic demand model: arrivals, drink mix, and customer patience.

TODO
[ ] lam(t): arrival rate per minute as a function of tick (base rate + rush window),
    e.g. base 0.8/min, rush 2.0/min between minute 15 and 35
[ ] drink_mix(t): categorical distribution over drinks (optionally time-varying)
[ ] patience types: "patient" (mean 6 min), "impatient" (mean 2 min)
      hazard per tick = dt / mean_patience  (geometric patience -> closed-form belief update)
[ ] prior_impatient[drink]: P(impatient | drink), e.g. espresso customers more impatient
[ ] sample_arrival(rng, t) -> bool,  sample_drink(rng, t),  sample_type(rng, drink)

Sanity check to document: coffee dispenser is the bottleneck (~2.4 orders/min max);
target utilisation rho ~ 0.8-0.9 during the rush, otherwise all policies look the same.
"""
