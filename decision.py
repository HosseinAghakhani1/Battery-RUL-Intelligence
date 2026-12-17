import numpy as np

def decision(rul, w, horizon=1000):
    r = np.asarray(rul, dtype=float)
    w = np.asarray(w, dtype=float)
    if r.shape != w.shape or r.ndim != 1:
        raise ValueError('Invalid shapes')
    if np.any(np.isnan(r)) or np.any(r <= 0):
        raise ValueError('Invalid RUL')
    if not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError('Invalid weights')
    w = w / w.sum()
    ids = np.argsort(r)
    r, w = r[ids], w[ids]
    valid = np.isfinite(r)
    mass = w[~valid].sum()
    v = w[valid] / r[valid]
    if v.sum() == 0:
        return np.inf, np.inf, mass
    c = np.cumsum(v)
    lo = np.searchsorted(c, v.sum()/2)
    hi = np.searchsorted(c, (v.sum()+mass/(horizon+1))/2)
    upper = r[hi] if hi < len(v) else np.inf
    return r[lo], upper, mass
