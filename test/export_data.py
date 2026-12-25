#!/usr/bin/env python3
"""Export the two MoleculeACE Ki tables used by the benchmark."""

from __future__ import annotations

import csv
import sysconfig
from pathlib import Path

DATASETS = ("CHEMBL219_Ki", "CHEMBL2971_Ki")
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "test" / "test_data"


def source_csv(dataset: str) -> Path:
    data_dir = Path(sysconfig.get_paths()["purelib"]) / "MoleculeACE" / "Data" / "benchmark_data"
    path = data_dir / f"{dataset}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"MoleculeACE dataset not found: {path}")
    return path


def export_dataset(dataset: str) -> Path:
    src = source_csv(dataset)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{dataset}.csv"
    with src.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = ["row_id", "smiles", "exp_mean [nM]", "y", "cliff_mol", "split", "target"]
        rows = []
        for row_id, row in enumerate(reader):
            rows.append(
                {
                    "row_id": row_id,
                    "smiles": row["smiles"],
                    "exp_mean [nM]": row["exp_mean [nM]"],
                    "y": row["y"],
                    "cliff_mol": row["cliff_mol"],
                    "split": row["split"],
                    "target": row["y"],
                }
            )
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} rows={len(rows)}")
    return out


def main() -> None:
    for dataset in DATASETS:
        export_dataset(dataset)


if __name__ == "__main__":
    main()
