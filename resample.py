import numpy as np

def resample(theta, m, p, w, seed=42):
    rng = np.random.default_rng(seed)
    n = len(w)
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    ess = 1 / np.sum(np.square(w))

    if ess >= n / 2:
        return theta, m, p, w

    positions = (np.arange(n)+rng.random())/n
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, positions)

    return theta[idx], m[idx], p[idx], np.full(n, 1/n)
