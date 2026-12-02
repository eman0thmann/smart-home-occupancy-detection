"""Compares classifiers for room occupancy detection on two feature sets:

- "all sensors"      : includes the light sensor
- "no light sensor"  : relative CO2/temperature features + time only

The second set matters in practice: light sensors are fooled by daylight and
are not installed in every room, while CO2 sensors are common in BMS/HVAC.

Training data is from one week; the two test sets are from other days
(before and after), so this is a time-based evaluation, not a random split.

Run:  python -m src.train
"""
import json
from pathlib import Path

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from .features import ENGINEERED, NO_LIGHT, SENSORS_ALL, TARGET, load_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
SEED = 42

FEATURE_SETS = {
    "all sensors": SENSORS_ALL + ["co2_slope", "hour", "is_weekend"],
    "no light sensor": NO_LIGHT,
}


def models():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                random_state=SEED, n_jobs=-1),
    }


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    train, t1, t2 = load_split("train"), load_split("test_1"), load_split("test_2")
    print(f"train {len(train)} | test_1 {len(t1)} | test_2 {len(t2)} | occupied share {train[TARGET].mean():.1%}")

    rows, fitted = [], {}
    for fs_name, feats in FEATURE_SETS.items():
        for name, model in models().items():
            m = model.fit(train[feats], train[TARGET])
            fitted[(fs_name, name)] = m
            row = {"features": fs_name, "model": name}
            for split_name, df in [("test_1", t1), ("test_2", t2)]:
                p = m.predict(df[feats])
                row[f"{split_name}_accuracy"] = accuracy_score(df[TARGET], p)
                row[f"{split_name}_f1"] = f1_score(df[TARGET], p)
                row[f"{split_name}_precision"] = precision_score(df[TARGET], p)
                row[f"{split_name}_recall"] = recall_score(df[TARGET], p)
            rows.append(row)
            print(f"{fs_name:16s} {name:20s} F1 test_1={row['test_1_f1']:.3f} test_2={row['test_2_f1']:.3f}")

    res = pd.DataFrame(rows)
    res["mean_f1"] = (res["test_1_f1"] + res["test_2_f1"]) / 2
    best = {fs: res[res.features == fs].sort_values("mean_f1", ascending=False).iloc[0]["model"]
            for fs in FEATURE_SETS}
    print("Best per feature set:", best)

    for fs, name in best.items():
        key = fs.replace(" ", "_")
        joblib.dump({"model": fitted[(fs, name)], "name": name, "features": FEATURE_SETS[fs]},
                    ROOT / "models" / f"{key}.joblib", compress=3)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(
        {"best": best, "results": res.round(4).to_dict(orient="records")}, indent=2))

    # figure: one day of test_2 with CO2, light and predicted vs actual occupancy (no-light model)
    fs = "no light sensor"
    m = fitted[(fs, best[fs])]
    day = t2[t2.date.dt.date == t2.date.dt.date.iloc[len(t2) // 3]].copy()
    day["pred"] = m.predict(day[FEATURE_SETS[fs]])
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    axes[0].plot(day.date, day.co2, color="#1f4e79"); axes[0].set_ylabel("CO₂ (ppm)")
    axes[1].plot(day.date, day.light, color="#d4a017"); axes[1].set_ylabel("Light (lux)")
    axes[2].fill_between(day.date, day.occupancy, step="mid", alpha=0.3, label="actual", color="#2e7d32")
    axes[2].step(day.date, day.pred, where="mid", label=f"predicted ({best[fs]}, no light)", color="#c0392b")
    axes[2].set_ylabel("Occupied"); axes[2].legend(loc="upper right")
    fig.suptitle(f"One test day ({day.date.dt.date.iloc[0]}): occupancy from CO₂ without a light sensor")
    fig.tight_layout(); fig.savefig(FIG / "test_day.png", dpi=120); plt.close(fig)

    rf = fitted[(fs, "Random Forest")]
    imp = pd.Series(rf.feature_importances_, index=FEATURE_SETS[fs]).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    imp.plot.barh(ax=ax, color="#1f4e79"); ax.set_title("Feature importance (no light sensor)")
    fig.tight_layout(); fig.savefig(FIG / "feature_importance.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
