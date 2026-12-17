import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.ndimage import gaussian_filter1d

def ica(data):
    v = np.asarray(data["Voltage_measured"]).ravel()
    i = np.asarray(data["Current_measured"]).ravel()
    t = np.asarray(data["Time"]).ravel()
    mask = (np.abs(i - 1.5) < .05) & (v < 4.18)
    ids = np.flatnonzero(mask)
    if len(ids) < 30:
        return np.full(3, np.nan)
    cuts = np.where(np.diff(ids) > 1)[0]+1
    ids = max(np.split(ids, cuts), key=len)
    v, i, t = v[ids], i[ids], t[ids]
    if len(v) < 30 or np.any(np.diff(t) <= 0):
        return np.full(3, np.nan)
    q = cumulative_trapezoid(i, t, initial=0)/3600
    v = np.maximum.accumulate(v)
    v, idx = np.unique(v, return_index=True)
    grid = np.linspace(3.6, 4.1, 101)
    if v[0] > grid[0] or v[-1] < grid[-1]:
        return np.full(3, np.nan)
    curve = np.interp(grid, v, q[idx])
    ic = np.gradient(gaussian_filter1d(curve, 2), grid)
    j = np.argmax(ic)
    return np.array([ic[j], grid[j], trapezoid(ic, grid)])

