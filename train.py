"""Train and evaluate expected-goals (xG) models on StatsBomb open data."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data import build_dataset

FEATURES = ["distance", "angle", "header", "first_time", "under_pressure",
            "free_kick", "from_counter", "from_set_piece"]
ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"


def evaluate(name, y, p):
    return {"model": name, "ROC AUC": roc_auc_score(y, p),
            "Log loss": log_loss(y, p), "Brier": brier_score_loss(y, p)}


def main():
    df = build_dataset()
    print(f"{len(df)} shots, goal rate {df.goal.mean():.1%}")

    # split by match so that shots of the same game never leak across sets
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr, te = next(split.split(df, groups=df.match_id))
    train, test = df.iloc[tr], df.iloc[te]

    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, eval_metric="logloss"),
    }
    results, preds = [], {}
    for name, model in models.items():
        model.fit(train[FEATURES], train.goal)
        preds[name] = model.predict_proba(test[FEATURES])[:, 1]
        results.append(evaluate(name, test.goal, preds[name]))
    sb = test.statsbomb_xg.notna()
    results.append(evaluate("StatsBomb xG (reference)", test.goal[sb], test.statsbomb_xg[sb]))
    table = pd.DataFrame(results).round(3)
    print(table.to_string(index=False))
    table.to_csv(ROOT / "results.csv", index=False)

    FIG.mkdir(exist_ok=True)
    # calibration
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    for name, p in preds.items():
        frac, mean = calibration_curve(test.goal, p, n_bins=10, strategy="quantile")
        plt.plot(mean, frac, "o-", label=name)
    plt.xlabel("Predicted xG"); plt.ylabel("Observed goal rate"); plt.legend()
    plt.title("Calibration on test matches"); plt.tight_layout()
    plt.savefig(FIG / "calibration.png", dpi=150); plt.close()

    # xG map on the attacking half
    xs, ys = np.meshgrid(np.linspace(80, 119.5, 80), np.linspace(0, 80, 80))
    grid = pd.DataFrame({"x": xs.ravel(), "y": ys.ravel()})
    grid["distance"] = np.hypot(120 - grid.x, 40 - grid.y)
    from data import shot_angle
    grid["angle"] = [shot_angle(a, b) for a, b in zip(grid.x, grid.y)]
    for col in FEATURES[2:]:
        grid[col] = 0
    z = models["Logistic regression"].predict_proba(grid[FEATURES])[:, 1].reshape(xs.shape)
    plt.figure(figsize=(6, 5))
    plt.contourf(xs, ys, z, levels=20, cmap="viridis")
    plt.colorbar(label="xG (open-play, foot shot)")
    plt.plot([120, 120], [36.34, 43.66], color="white", lw=4)
    plt.xlabel("Pitch length (StatsBomb units)"); plt.ylabel("Pitch width")
    plt.title("Expected goals by shot location"); plt.tight_layout()
    plt.savefig(FIG / "xg_map.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
