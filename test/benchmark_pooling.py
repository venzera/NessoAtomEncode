#!/usr/bin/env python3
"""Fit XGBoost on Morgan fingerprints and pooled Nesso atom embeddings."""

from __future__ import annotations

import csv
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

REPRESENTATIONS = (
    ("Morgan", 2048),
    ("Nesso Mean", 384),
    ("Nesso Sum", 384),
    ("Nesso Max", 384),
    ("Nesso Statistical", 1536),
    ("Nesso Element-wise", 2304),
    ("Nesso Autocorrelation", 1920),
)

FEATURE_DIR = ROOT / "test" / "features"
PREVIOUS = {
    ("CHEMBL219_Ki", "Morgan"): {
        "rmse": 0.7263116135166686,
        "rmse_cliff": 0.7717023256139609,
        "pearson": 0.7396554416621005,
        "pearson_cliff": 0.6975654400669824,
    },
    ("CHEMBL219_Ki", "Nesso Mean"): {
        "rmse": 0.9799559229431151,
        "rmse_cliff": 0.9928726196617874,
        "pearson": 0.4647043035127788,
        "pearson_cliff": 0.45691074333383747,
    },
    ("CHEMBL2971_Ki", "Morgan"): {
        "rmse": 0.6425782660980403,
        "rmse_cliff": 0.6315589799911182,
        "pearson": 0.8897810103401936,
        "pearson_cliff": 0.8709154604539758,
    },
    ("CHEMBL2971_Ki", "Nesso Mean"): {
        "rmse": 0.7526646634131121,
        "rmse_cliff": 0.7423601296743425,
        "pearson": 0.845426228714115,
        "pearson_cliff": 0.820730259527588,
    },
}


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(pearsonr(y_true, y_pred)[0])


def load_features(dataset: str, representation: str) -> pd.DataFrame:
    if representation == "Morgan":
        path = FEATURE_DIR / f"{dataset}_morgan.npz"
    elif representation == "Nesso Mean":
        # Prefer the newly pooled matrix; it must match the original mean cache.
        path = FEATURE_DIR / f"{dataset}_{slug(representation)}.npz"
    else:
        path = FEATURE_DIR / f"{dataset}_{slug(representation)}.npz"
    payload = np.load(path)
    features = payload["X"]
    frame = pd.DataFrame(features, columns=[f"f{i}" for i in range(features.shape[1])])
    frame.insert(0, "row_id", payload["row_id"].astype(int))
    return frame


def main() -> None:
    calc_cliff_rmse = import_calc_cliff_rmse()
    result_dir = ROOT / "test" / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    prediction_rows = []

    for dataset in DATASETS:
        activity = load_activity(dataset)
        for representation, dimensions in REPRESENTATIONS:
            features = load_features(dataset, representation)
            joined = activity.merge(features, on="row_id", how="inner", validate="one_to_one")
            if len(joined) != len(activity):
                raise RuntimeError(
                    f"{dataset} {representation}: feature join {len(joined)} != activity {len(activity)}"
                )
            feature_cols = [c for c in joined.columns if c.startswith("f")]
            if len(feature_cols) != dimensions:
                raise RuntimeError(
                    f"{dataset} {representation}: expected {dimensions} features, got {len(feature_cols)}"
                )
            train = joined[joined["split"] == "train"]
            test = joined[joined["split"] == "test"]
            model = XGBRegressor(random_state=42)
            model.fit(train[feature_cols].to_numpy(), train["target"].to_numpy())
            pred = model.predict(test[feature_cols].to_numpy())
            y_test = test["target"].to_numpy()
            cliff = test["cliff_mol"].to_numpy()
            cliff_mask = cliff == 1
            rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
            rmse_cliff = float(calc_cliff_rmse(pred, y_test, cliff_mols_test=cliff.tolist()))
            pearson = pearson_corr(y_test, pred)
            pearson_cliff = pearson_corr(y_test[cliff_mask], pred[cliff_mask])
            metric_rows.append(
                {
                    "dataset": dataset,
                    "representation": representation,
                    "dimensions": dimensions,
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
            for row_id, smiles, target, cliff_mol, y_pred in zip(
                test["row_id"],
                test["smiles"],
                y_test,
                cliff,
                pred,
            ):
                prediction_rows.append(
                    {
                        "dataset": dataset,
                        "representation": representation,
                        "row_id": int(row_id),
                        "smiles": smiles,
                        "target": float(target),
                        "cliff_mol": int(cliff_mol),
                        "prediction": float(y_pred),
                    }
                )
            print(
                f"{dataset} {representation}: RMSE={rmse:.4f} "
                f"RMSE_cliff={rmse_cliff:.4f} Pearson={pearson:.4f} "
                f"Pearson_cliff={pearson_cliff:.4f}"
            )
            previous = PREVIOUS.get((dataset, representation))
            if previous is not None:
                for metric, expected in previous.items():
                    observed = metric_rows[-1][metric]
                    if abs(observed - expected) > 1e-6:
                        raise RuntimeError(
                            f"{dataset} {representation} {metric}={observed} "
                            f"does not reproduce previous result {expected}"
                        )

    metrics = pd.DataFrame(metric_rows)
    metrics_path = result_dir / "pooling_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    summary_rows = []
    for representation, dimensions in REPRESENTATIONS:
        subset = metrics[metrics["representation"] == representation]
        summary_rows.append(
            {
                "representation": representation,
                "dimensions": dimensions,
                "n_datasets": int(len(subset)),
                "rmse": float(subset["rmse"].mean()),
                "rmse_cliff": float(subset["rmse_cliff"].mean()),
                "pearson": float(subset["pearson"].mean()),
                "pearson_cliff": float(subset["pearson_cliff"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary_path = result_dir / "pooling_summary.csv"
    summary.to_csv(summary_path, index=False)

    predictions_path = result_dir / "pooling_predictions.csv"
    with predictions_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "representation",
                "row_id",
                "smiles",
                "target",
                "cliff_mol",
                "prediction",
            ],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    print(f"wrote {metrics_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {predictions_path}")
    print(f"completed {len(metrics)} fits")


if __name__ == "__main__":
    main()
