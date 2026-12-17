import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

def state(q, i):
    h = q[max(0, i-19):i+1]
    slope = np.polyfit(np.arange(len(h)), h, 1)[0]
    return [q[i], slope, i]

def forecast(q, i, library):
    x, y = [], []
    for ref in library:
        for j in range(4, len(ref)-1):
            x.append(state(ref, j))
            y.append(len(ref)-1-j)

    scale = np.array([0.1, 0.003, 40])
    x = np.divide(x, scale)
    z = np.divide([state(q, i)], scale)

    gp = GaussianProcessRegressor(
        kernel=Matern(nu=1.5),
        alpha=0.1,
        optimizer=None,
        normalize_y=True
    )

    gp.fit(x, np.log1p(y))
    p = np.expm1(gp.predict(z)[0])
    return max(0, float(p))
