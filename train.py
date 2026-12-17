import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import loadmat
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

SEED = 42
EOL = 1.4
rows = []

for path in sorted(Path("data").rglob("*.mat")):
    if path.stem not in [
        "B0005", "B0006", "B0007", "B0018"
    ]:
        continue

    mat = loadmat(path, simplify_cells=True)
    cycles = mat[path.stem]["cycle"]

    q = np.array([
        float(c["data"]["Capacity"])
        for c in cycles
        if c["type"] == "discharge"
    ])

    hits = np.flatnonzero(q <= EOL)

    if not len(hits):
        print("EOL not observed:", path.stem)
        continue

    end = int(hits[0])

    for i in range(4, end + 1):
        history = q[:i+1]

        if not np.isfinite(history).all():
            continue

        row = {
            "battery": path.stem,
            "cycle": i + 1,
            "capacity": q[i],
            "soh": q[i] / 2.0,
            "capacity_loss": q[0] - q[i],
            "distance_to_eol": q[i] - EOL,
            "rul": end - i
        }

        for w in [5, 10, 20, 30]:
            h = history[-w:]
            slope = np.polyfit(
                np.arange(len(h)), h, 1
            )[0]

            row[f"mean_{w}"] = h.mean()
            row[f"std_{w}"] = h.std()
            row[f"slope_{w}"] = slope
            row[f"loss_{w}"] = h[0] - h[-1]

        rate = max(-row["slope_20"], 0.0001)

        row["physics_rul"] = np.clip(
            (q[i] - EOL) / rate, 0, 1000
        )

        rows.append(row)

df = pd.DataFrame(rows)

if df.empty or df["battery"].nunique() < 3:
    raise RuntimeError("Insufficient batteries")

features = [
    c for c in df.columns
    if c not in ["battery", "rul"]
]

X = df[features]
y = df["rul"].to_numpy()
groups = df["battery"].to_numpy()

models = {
    "Ridge": make_pipeline(
        StandardScaler(), Ridge(alpha=10)
    ),
    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        random_state=SEED,
        n_jobs=2
    ),
    "ExtraTrees": ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=SEED,
        n_jobs=2
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=200,
        max_depth=2,
        learning_rate=0.03,
        random_state=SEED
    ),
    "Physics": None
}

results = []
predictions = []

for name, model in models.items():
    for train, test in LeaveOneGroupOut().split(
        X, y, groups
    ):
        assert not (
            set(groups[train]) & set(groups[test])
        )

        actual = y[test]

        if model is None:
            pred = X.iloc[test]["physics_rul"].to_numpy()
        else:
            model.fit(X.iloc[train], y[train])
            pred = model.predict(X.iloc[test])

        pred = np.maximum(pred, 0)
        positive = actual > 0

        error = np.subtract(actual, pred)

        mape = np.mean(
            np.abs(
                error[positive] / actual[positive]
            )
        ) * 100

        rmse = np.sqrt(
            np.mean(np.square(error))
        )

        mae = mean_absolute_error(actual, pred)

        assert np.isfinite([mape, rmse, mae]).all()
        assert rmse + 1e-8 >= mae

        results.append({
            "model": name,
            "battery": groups[test][0],
            "MAPE": mape,
            "RMSE": rmse,
            "MAE": mae
        })

        for idx, p in zip(test, pred):
            predictions.append({
                "model": name,
                "battery": groups[idx],
                "cycle": df.iloc[idx]["cycle"],
                "actual_rul": y[idx],
                "predicted_rul": p
            })

report = pd.DataFrame(results)

summary = report.groupby("model")[
    ["MAPE", "RMSE", "MAE"]
].mean().sort_values("MAPE")

summary["Target_5_percent"] = (
    summary["MAPE"] <= 5
)

Path("reports").mkdir(exist_ok=True)

report.to_csv(
    "reports/battery_results.csv", index=False
)

summary.to_csv("reports/summary.csv")

pd.DataFrame(predictions).to_csv(
    "reports/predictions.csv", index=False
)

print("FEATURE COUNT:", len(features))
print("BATTERY COUNT:", len(set(groups)))

print("\nREAL BATTERY RESULTS")
print(report.to_string(index=False))
# Nested battery-level optimization

from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.base import clone

candidates = []

for params in ParameterGrid({
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 3, 5],
    "max_features": [0.7, 1.0]
}):
    candidates.append((
        "ExtraTrees",
        ExtraTreesRegressor(
            n_estimators=150,
            random_state=42,
            n_jobs=2,
            max_depth=params["max_depth"],
min_samples_leaf=params["min_samples_leaf"],
max_features=params["max_features"]
        )
    ))

for k in [3, 5, 10, 15]:
    candidates.append((
        "KNN",
        make_pipeline(
            StandardScaler(),
            KNeighborsRegressor(
                n_neighbors=k,
                weights="distance"
            )
        )
    ))

def relative_error(actual, pred):
    mask = actual > 0
    error = np.abs(np.subtract(actual[mask], pred[mask]))
    ratio = np.divide(error, actual[mask])
    return np.multiply(100, np.mean(ratio))
def fit_predict(model, a, b, target, log_mode):
    m = clone(model)

    if log_mode:
        m.fit(a, np.log1p(target))
        pred = np.expm1(m.predict(b))
    else:
        m.fit(a, target)
        pred = m.predict(b)

    return np.maximum(pred, 0)

nested_results = []

for tr, te in LeaveOneGroupOut().split(
    X, y, groups
):
    best_score = float("inf")
    best_config = None

    xt = X.iloc[tr].reset_index(drop=True)
    yt = y[tr]
    gt = groups[tr]

    assert not set(gt).intersection(groups[te])

    for name, model in candidates:
        for log_mode in [False, True]:
            scores = []

            for a, b in LeaveOneGroupOut().split(
                xt, yt, gt
            ):
                p = fit_predict(
                    model,
                    xt.iloc[a],
                    xt.iloc[b],
                    yt[a],
                    log_mode
                )

                scores.append(
                    relative_error(yt[b], p)
                )

            score = np.mean(scores)

            if score < best_score:
                best_score = score
                best_config = (
                    name, model, log_mode
                )

    name, model, log_mode = best_config

    pred = fit_predict(
        model,
        X.iloc[tr],
        X.iloc[te],
        y[tr],
        log_mode
    )

    actual = y[te]
    error = np.subtract(actual, pred)

    nested_results.append({
        "battery": groups[te][0],
        "model": name,
        "log_target": log_mode,
        "inner_MAPE": best_score,
        "MAPE": relative_error(actual, pred),
        "RMSE": np.sqrt(
            np.mean(np.square(error))
        ),
        "MAE": mean_absolute_error(
            actual, pred
        )
    })

nested = pd.DataFrame(nested_results)

nested.to_csv(
    "reports/nested_results.csv",
    index=False
)

print("\nNESTED OPTIMIZATION RESULTS")
print(nested.to_string(index=False))

print("\nOPTIMIZED FINAL METRICS")
print(
    nested[["MAPE", "RMSE", "MAE"]]
    .mean().to_string()
)



print("\nFINAL MODEL COMPARISON")
print(summary.to_string())


from sklearn.svm import SVR
from sklearn.impute import SimpleImputer

sensor_rows = []

for path in sorted(Path("data").rglob("[B]*.mat")):
    if path.stem not in set(groups):
        continue
    mat = loadmat(path, simplify_cells=True)
    cycles = mat[path.stem]["cycle"]
    n = 0

    for c in cycles:
        if c["type"] != "discharge":
            continue
        n += 1
        d = c["data"]
        v = np.asarray(d["Voltage_measured"])
        t = np.asarray(d["Time"])
        temp = np.asarray(d["Temperature_measured"])
        current = np.asarray(d["Current_measured"])

        r = {"battery": path.stem, "cycle": n}
        r["duration"] = t[-1] - t[0]
        r["voltage_mean"] = v.mean()
        r["voltage_std"] = v.std()
        r["temp_mean"] = temp.mean()
        r["temp_rise"] = temp.max() - temp[0]
        r["current_mean"] = np.abs(current).mean()

        for level in [3.6, 3.8, 4.0]:
            hit = np.flatnonzero(v <= level)
            value = np.nan
            if len(hit):
                value = t[hit[0]] - t[0]
            r[f"time_{level}"] = value

        sensor_rows.append(r)

s = pd.DataFrame(sensor_rows)
s = s.sort_values(["battery", "cycle"])
cols = s.columns.difference(["battery", "cycle"])

for col in cols:
    s[col + "_delta"] = s.groupby("battery")[col].diff(9)

merged = df.merge(
    s, on=["battery", "cycle"],
    validate="one_to_one", how="left"
)

assert len(merged) == len(df)

Z = merged.drop(columns=["battery", "rul"])
Z = Z.replace([np.inf, -np.inf], np.nan)

new_models = {
    "SensorTrees": ExtraTreesRegressor(
        n_estimators=150,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=2
    ),
    "SensorSVR": SVR(C=10, epsilon=0.05)
}

out = []

for name, estimator in new_models.items():
    for a, b in LeaveOneGroupOut().split(Z, y, groups):
        assert not set(groups[a]).intersection(groups[b])

        m = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            clone(estimator)
        )

        m.fit(Z.iloc[a], np.log1p(y[a]))
        p = np.maximum(np.expm1(m.predict(Z.iloc[b])), 0)
        e = np.subtract(y[b], p)

        mape = relative_error(y[b], p)
        rmse = np.sqrt(np.mean(np.square(e)))
        mae = np.abs(e).mean()

        out.append([name, groups[b][0], mape, rmse, mae])

sensor_report = pd.DataFrame(
    out, columns=["model", "battery", "MAPE", "RMSE", "MAE"]
)

sensor_report.to_csv(
    "reports/sensor_results.csv", index=False
)

print("SENSOR MODEL RESULTS")
print(sensor_report.groupby("model")[["MAPE", "RMSE", "MAE"]].mean())

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

rows = []

for a, b in LeaveOneGroupOut().split(Z, y, groups):
    assert not set(groups[a]).intersection(groups[b])

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=Matern(length_scale=3, nu=1.5),
            alpha=0.1,
            optimizer=None,
            normalize_y=True
        )
    )

    model.fit(Z.iloc[a], np.log1p(y[a]))
    p = np.maximum(np.expm1(model.predict(Z.iloc[b])), 0)
    e = np.abs(np.subtract(y[b], p))
    mask = y[b] > 0

    mape = np.multiply(100, np.mean(e[mask] / y[b][mask]))
    rmse = np.sqrt(np.mean(np.square(e)))

    rows.append([groups[b][0], mape, rmse, e.mean()])

gp_report = pd.DataFrame(
    rows, columns=["battery", "MAPE", "RMSE", "MAE"]
)

gp_report.to_csv("reports/gp_results.csv", index=False)

print("GAUSSIAN PROCESS RESULTS")
print(gp_report)
print(gp_report[["MAPE", "RMSE", "MAE"]].mean())

from bayesian import predict

curves = {}
for path in Path("data").rglob("B????.mat"):
    if path.stem not in set(groups):
        continue
    mat = loadmat(path, simplify_cells=True)
    q = np.array([
        float(c["data"]["Capacity"])
        for c in mat[path.stem]["cycle"]
        if c["type"] == "discharge"
    ])
    end = np.flatnonzero(q <= 1.4)[0]
    curves[path.stem] = q[:end+1]

results = []

for battery, q in curves.items():
    refs = [v for b,v in curves.items() if b != battery]
    actual, predicted = [], []

    for k in range(4,len(q)):
        lo, hi, mass = predict(q[:k+1],refs)
        if not np.isfinite(hi):
            raise RuntimeError("Unresolved censored forecast")
        actual.append(len(q)-1-k)
        predicted.append((lo+hi)/2)

    a = np.array(actual)
    p = np.array(predicted)
    e = np.abs(a-p)
    mask = a > 0
    mape = np.multiply(100,np.mean(e[mask]/a[mask]))
    rmse = np.sqrt(np.mean(np.square(e)))
    results.append([battery,mape,rmse,e.mean()])

report = pd.DataFrame(
    results,columns=["battery","MAPE","RMSE","MAE"]
)
report.to_csv("reports/bayesian.csv",index=False)
print("BAYESIAN FINAL RESULTS")
print(report)
print(report[["MAPE","RMSE","MAE"]].mean())
