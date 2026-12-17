import numpy as np
from scipy.optimize import least_squares

def capacity(k, p):
    q0, a, rho, b, kap = p
    u = -np.expm1(-k / rho)
    v = np.expm1(np.minimum(k / kap, 30))
    return q0 - np.multiply(a, u) - np.multiply(b, v)

def fit_curve(q):
    q = np.asarray(q, dtype=float)
    if len(q) < 5 or not np.isfinite(q).all():
        raise ValueError('Invalid capacity history')
    k = np.arange(len(q), dtype=float)

    def residual(p):
        return capacity(k, p) - q

    return least_squares(
        residual, [q[0], .1, 20, .02, 50],
        bounds=([0, 0, 1, 0, 1], [5, 5, 5000, 5, 5000]),
        loss='soft_l1', f_scale=.02
    ).x
