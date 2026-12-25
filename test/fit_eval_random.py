#!/usr/bin/env python3
"""Fit XGBoost on randomly initialized Nesso embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "test"))

from fit_eval import DATASETS, import_calc_cliff_rmse, load_activity  # noqa: E402


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(pearsonr(y_true, y_pred)[0])


def load_random_features(dataset: str) -> pd.DataFrame:
    payload = np.load(ROOT / "test" / "features" / f"{dataset}_nesso_random.npz")
    features = payload["X"]
    frame = pd.DataFrame(features, columns=[f"f{i}" for i in range(features.shape[1])])
    frame.insert(0, "row_id", payload["row_id"].astype(int))
    return frame


def main() -> None:
    calc_cliff_rmse = import_calc_cliff_rmse()
    result_dir = ROOT / "test" / "results"
    rows = []
    for dataset in DATASETS:
        activity = load_activity(dataset)
        features = load_random_features(dataset)
        joined = activity.merge(features, on="row_id", how="inner", validate="one_to_one")
        if len(joined) != len(activity):
            raise RuntimeError(
                f"{dataset}: feature join {len(joined)} != activity {len(activity)}"
            )
        feature_cols = [c for c in joined.columns if c.startswith("f")]
        train = joined[joined["split"] == "train"]
        test = joined[joined["split"] == "test"]
        model = XGBRegressor(random_state=42)
        model.fit(train[feature_cols].to_numpy(), train["target"].to_numpy())
        pred = model.predict(test[feature_cols].to_numpy())
        y_test = test["target"].to_numpy()
        cliff_mask = test["cliff_mol"].to_numpy() == 1
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        rmse_cliff = float(
            calc_cliff_rmse(pred, y_test, cliff_mols_test=test["cliff_mol"].tolist())
        )
        pearson = pearson_corr(y_test, pred)
        pearson_cliff = pearson_corr(y_test[cliff_mask], pred[cliff_mask])
        rows.append(
            {
                "dataset": dataset,
                "representation": "Nesso random",
                "regressor": "XGBoost",
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "n_test_cliff": int(cliff_mask.sum()),
                "rmse": rmse,
                "rmse_cliff": rmse_cliff,
                "pearson": pearson,
                "pearson_cliff": pearson_cliff,
            }
        )
        print(
            f"{dataset} Nesso random XGBoost: "
            f"RMSE={rmse:.4f} RMSE_cliff={rmse_cliff:.4f} "
            f"Pearson={pearson:.4f} Pearson_cliff={pearson_cliff:.4f}"
        )

    metrics = pd.DataFrame(rows)
    metrics_path = result_dir / "metrics_random.csv"
    metrics.to_csv(metrics_path, index=False)
    summary = pd.DataFrame(
        [
            {
                "representation": "Nesso random",
                "regressor": "XGBoost",
                "n_datasets": int(len(metrics)),
                "rmse": float(metrics["rmse"].mean()),
                "rmse_cliff": float(metrics["rmse_cliff"].mean()),
                "pearson": float(metrics["pearson"].mean()),
                "pearson_cliff": float(metrics["pearson_cliff"].mean()),
            }
        ]
    )
    summary_path = result_dir / "summary_random.csv"
    summary.to_csv(summary_path, index=False)
    print(f"wrote {metrics_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
