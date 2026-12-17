import numpy as np

def make_prior(params, seed=42, n=2000):
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 5:
        raise ValueError('Expected five parameters')
    if len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('Invalid training parameters')
    z = np.log(np.maximum(p, 1e-8))
    center = np.median(z, axis=0)
    mad = np.median(np.abs(z-center), axis=0)
    scale = np.maximum(
        np.multiply(1.4826, mad),
        [.03,.5,.5,.5,.5]
    )
    rng = np.random.default_rng(seed)
    noise = rng.standard_t(5, size=(n, 5))
    u = center + np.multiply(noise, scale)
    samples = np.exp(np.clip(u, -18, 12))
    return np.clip(
        samples,
        [1e-8,1e-8,1,1e-8,1],
        [5,5,5000,5,5000]
    )
