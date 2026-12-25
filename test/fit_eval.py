#!/usr/bin/env python3
"""Fit the four XGBoost MoleculeACE pipelines and write metrics."""

from __future__ import annotations

import csv
import sys
import sysconfig
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("CHEMBL219_Ki", "CHEMBL2971_Ki")
PIPELINES = (
    ("Morgan", "XGBoost"),
    ("Nesso", "XGBoost"),
)


def _stub_module(name: str) -> types.ModuleType:
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        sys.modules[name] = module
    return module


def import_calc_cliff_rmse():
    """Load MoleculeACE cliff RMSE without importing unused deep-learning stacks."""
    site = Path(sysconfig.get_paths()["purelib"])
    moleculeace = _stub_module("MoleculeACE")
    moleculeace.__path__ = [str(site / "MoleculeACE")]
    benchmark = _stub_module("MoleculeACE.benchmark")
    benchmark.__path__ = [str(site / "MoleculeACE" / "benchmark")]
    _stub_module("torch")
    _stub_module("tensorflow")
    transformers = _stub_module("transformers")
    tokenization = _stub_module("transformers.tokenization_utils_base")
    tokenization.BatchEncoding = object
    transformers.tokenization_utils_base = tokenization
    from MoleculeACE.benchmark.utils import calc_cliff_rmse

    return calc_cliff_rmse


def load_activity(dataset: str) -> pd.DataFrame:
    path = ROOT / "test" / "test_data" / f"{dataset}.csv"
    df = pd.read_csv(path)
    df["row_id"] = df["row_id"].astype(int)
    df["target"] = df["target"].astype(float)
    df["cliff_mol"] = df["cliff_mol"].astype(int)
    return df


def load_features(dataset: str, representation: str) -> pd.DataFrame:
    key = "morgan" if representation == "Morgan" else "nesso"
    payload = np.load(ROOT / "test" / "features" / f"{dataset}_{key}.npz")
    features = payload["X"]
    frame = pd.DataFrame(features, columns=[f"f{i}" for i in range(features.shape[1])])
    frame.insert(0, "row_id", payload["row_id"].astype(int))
    return frame


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(pearsonr(y_true, y_pred)[0])


def make_model(regressor: str):
    if regressor == "XGBoost":
        return XGBRegressor(random_state=42)
    raise ValueError(regressor)


def main() -> None:
    calc_cliff_rmse = import_calc_cliff_rmse()
    result_dir = ROOT / "test" / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for dataset in DATASETS:
        activity = load_activity(dataset)
        for representation, regressor in PIPELINES:
            features = load_features(dataset, representation)
            joined = activity.merge(features, on="row_id", how="inner", validate="one_to_one")
            if len(joined) != len(activity):
                raise RuntimeError(
                    f"{dataset} {representation}: feature join {len(joined)} != activity {len(activity)}"
                )
            feature_cols = [c for c in joined.columns if c.startswith("f")]
            train = joined[joined["split"] == "train"]
            test = joined[joined["split"] == "test"]
            model = make_model(regressor)
            model.fit(train[feature_cols].to_numpy(), train["target"].to_numpy())
            pred = model.predict(test[feature_cols].to_numpy())
            y_test = test["target"].to_numpy()
            rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
            rmse_cliff = float(
                calc_cliff_rmse(
                    pred,
                    y_test,
                    cliff_mols_test=test["cliff_mol"].tolist(),
                )
            )
            cliff_mask = test["cliff_mol"].to_numpy() == 1
            pearson = pearson_corr(y_test, pred)
            pearson_cliff = pearson_corr(y_test[cliff_mask], pred[cliff_mask])
            rows.append(
                {
                    "dataset": dataset,
                    "representation": representation,
                    "regressor": regressor,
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
                f"{dataset} {representation} {regressor}: "
                f"RMSE={rmse:.4f} RMSE_cliff={rmse_cliff:.4f} "
                f"Pearson={pearson:.4f} Pearson_cliff={pearson_cliff:.4f}"
            )

    metrics = pd.DataFrame(rows)
    metrics_path = result_dir / "metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    summary_rows = []
    for representation, regressor in PIPELINES:
        subset = metrics[
            (metrics["representation"] == representation) & (metrics["regressor"] == regressor)
        ]
        summary_rows.append(
            {
                "representation": representation,
                "regressor": regressor,
                "n_datasets": int(len(subset)),
                "rmse": float(subset["rmse"].mean()) if len(subset) else np.nan,
                "rmse_cliff": float(subset["rmse_cliff"].mean()) if len(subset) else np.nan,
                "pearson": float(subset["pearson"].mean()) if len(subset) else np.nan,
                "pearson_cliff": float(subset["pearson_cliff"].mean()) if len(subset) else np.nan,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary_path = result_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"wrote {metrics_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
