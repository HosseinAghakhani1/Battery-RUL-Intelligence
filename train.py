import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import loadmat
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

SEED = 42
EOL = 1.4
rows = []

for path in sorted(Path("data").rglob("*.mat")):
    if path.stem not in ["B0005", "B0006", "B0007", "B0018"]:
        continue

    mat = loadmat(path, simplify_cells=True)
    cycles = mat[path.stem]["cycle"]

    capacities = []
    for cycle in cycles:
        if cycle["type"] == "discharge":
            q = float(cycle["data"]["Capacity"])
            capacities.append(q)

    q = np.asarray(capacities)
    hits = np.flatnonzero(q <= EOL)

    if not len(hits):
        print("EOL not observed:", path.stem)
        continue

    end = int(hits[0])

    for i in range(4, end + 1):
        history = q[i-4:i+1]

        if not np.isfinite(history).all():
            continue

        rows.append({
            "battery": path.stem,
            "cycle": i + 1,
            "capacity": q[i],
            "soh": q[i] / 2.0,
            "mean_capacity": history.mean(),
            "std_capacity": history.std(),
            "slope": np.polyfit(
                np.arange(5), history, 1
            )[0],
            "rul": end - i
        })

df = pd.DataFrame(rows)

if df.empty or df["battery"].nunique() < 3:
    raise RuntimeError(
        "Insufficient real NASA battery data."
    )

features = [
    "cycle", "capacity", "soh",
    "mean_capacity", "std_capacity", "slope"
]

X = df[features]
y = df["rul"].to_numpy()
groups = df["battery"].to_numpy()

models = {
    "Ridge": make_pipeline(
        StandardScaler(), Ridge(alpha=1.0)
    ),
    "XGBoost": XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        random_state=SEED,
        n_jobs=2
    )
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

        model.fit(X.iloc[train], y[train])

        actual = y[test]
        pred = np.maximum(
            model.predict(X.iloc[test]), 0
        )

        positive = actual > 0

        mape = 100 * np.mean(
            np.abs(
                (actual[positive] - pred[positive])
                / actual[positive]
            )
        )

        rmse = np.sqrt(
            np.mean(np.square(actual - pred))
        )

        mae = mean_absolute_error(actual, pred)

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
].mean()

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

print("\nREAL BATTERY RESULTS")
print(report.to_string(index=False))

print("\nFINAL MODEL COMPARISON")
print(summary.to_string())

