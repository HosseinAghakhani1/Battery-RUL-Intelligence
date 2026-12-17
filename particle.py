import numpy as np
from scipy.special import logsumexp
from degradation import capacity
from kalman import kalman

def particle_filter(q, particles):
    n = len(particles)
    m = np.zeros((n, 2))
    p = np.repeat(np.eye(2)[None]/100, n, axis=0)
    w = np.full(n, -np.log(n))

    for k, value in enumerate(q):
        for j in range(n):
            r = value-capacity(k, particles[j])
            m[j], p[j], ll = kalman(m[j], p[j], r)
            w[j] += ll

        w -= logsumexp(w)

    weights = np.exp(w)
    ess = 1/np.sum(np.square(weights))
    return m, p, weights, ess
