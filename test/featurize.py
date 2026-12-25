#!/usr/bin/env python3
"""Generate Morgan and Nesso features for the exported MoleculeACE tables."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nesso_atom_encode import NessoAtomEncoder  # noqa: E402

DATASETS = ("CHEMBL219_Ki", "CHEMBL2971_Ki")
DATA_DIR = ROOT / "test" / "test_data"
FEATURE_DIR = ROOT / "test" / "features"
RESULT_DIR = ROOT / "test" / "results"


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_table(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def morgan_bits(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("RDKit could not parse SMILES")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    arr = np.zeros((2048,), dtype=np.uint8)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def main() -> None:
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    tables = {name: read_table(DATA_DIR / f"{name}.csv") for name in DATASETS}
    unique_smiles = []
    seen = set()
    for rows in tables.values():
        for row in rows:
            smiles = row["smiles"]
            if smiles not in seen:
                seen.add(smiles)
                unique_smiles.append(smiles)

    encoder = NessoAtomEncoder()
    print(f"Nesso device: {encoder.device}")

    morgan_cache: dict[str, np.ndarray] = {}
    nesso_cache: dict[str, np.ndarray] = {}
    failures: dict[str, str] = {}

    for i, smiles in enumerate(unique_smiles, start=1):
        reasons = []
        try:
            morgan_cache[smiles] = morgan_bits(smiles)
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"Morgan: {exc}")
        try:
            nesso_cache[smiles] = encoder.encode(smiles, pool="mean").numpy().astype(np.float32)
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"Nesso: {exc}")
        if reasons:
            failures[smiles] = "; ".join(reasons)
        if i % 100 == 0 or i == len(unique_smiles):
            print(f"featurized {i}/{len(unique_smiles)} unique SMILES")

    exclusions = []
    for dataset, rows in tables.items():
        kept = []
        morgan_rows = []
        nesso_rows = []
        row_ids = []
        for row in rows:
            smiles = row["smiles"]
            if smiles in failures:
                exclusions.append(
                    {
                        "dataset": dataset,
                        "row_id": row["row_id"],
                        "smiles": smiles,
                        "reason": failures[smiles],
                    }
                )
                continue
            kept.append(row)
            row_ids.append(int(row["row_id"]))
            morgan_rows.append(morgan_cache[smiles])
            nesso_rows.append(nesso_cache[smiles])
        write_table(DATA_DIR / f"{dataset}.csv", kept, list(rows[0].keys()))
        np.savez_compressed(
            FEATURE_DIR / f"{dataset}_morgan.npz",
            row_id=np.asarray(row_ids, dtype=np.int64),
            X=np.vstack(morgan_rows) if morgan_rows else np.zeros((0, 2048), dtype=np.uint8),
        )
        np.savez_compressed(
            FEATURE_DIR / f"{dataset}_nesso.npz",
            row_id=np.asarray(row_ids, dtype=np.int64),
            X=np.vstack(nesso_rows) if nesso_rows else np.zeros((0, 384), dtype=np.float32),
        )
        print(f"{dataset}: kept {len(kept)} / {len(rows)}")

    excl_path = RESULT_DIR / "exclusions.csv"
    with excl_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "row_id", "smiles", "reason"])
        writer.writeheader()
        writer.writerows(exclusions)
    print(f"wrote {excl_path} exclusions={len(exclusions)}")


if __name__ == "__main__":
    main()
