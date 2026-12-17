import numpy as np
from degradation import fit_curve
from prior import make_prior
from particle import particle_filter
from resample import resample
from forecast import simulate
from decision import decision

def predict(history, training, seed=42):
    q = np.asarray(history, dtype=float)
    if q[-1] <= 1.4:
        return 0.0, 0.0, 0.0

    params = [fit_curve(v) for v in training]
    theta = make_prior(params, seed, 500)
    m, p, w, ess = particle_filter(q, theta)
    theta, m, p, w = resample(theta,m,p,w,seed)
    r = simulate(theta,m,p,len(q)-1,1000,seed)
    return decision(r,w,1000)
