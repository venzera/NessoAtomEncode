#!/usr/bin/env python3
"""Pool cached Nesso atom embeddings into molecular feature matrices."""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "test"))

from pooling import REPRESENTATIONS, pool_representation  # noqa: E402

DATASETS = ("CHEMBL219_Ki", "CHEMBL2971_Ki")
DATA_DIR = ROOT / "test" / "test_data"
CACHE_DIR = ROOT / "test" / "features" / "atoms"
FEATURE_DIR = ROOT / "test" / "features"
NESSO_REPRESENTATIONS = tuple(name for name, _dim in REPRESENTATIONS if name != "Morgan")


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def load_atom_cache(smiles: str) -> dict[str, np.ndarray]:
    path = CACHE_DIR / f"{hashlib.sha1(smiles.encode('utf-8')).hexdigest()}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing atom cache for SMILES: {smiles}")
    payload = np.load(path)
    return {
        "H": payload["H"],
        "atomic_numbers": payload["atomic_numbers"],
        "distance": payload["distance"],
    }


def main() -> None:
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        with (DATA_DIR / f"{dataset}.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        caches = [load_atom_cache(row["smiles"]) for row in rows]
        row_ids = np.asarray([int(row["row_id"]) for row in rows], dtype=np.int64)
        for representation in NESSO_REPRESENTATIONS:
            matrix = np.vstack(
                [
                    pool_representation(
                        representation,
                        H=cached["H"],
                        atomic_numbers=cached["atomic_numbers"],
                        distance_matrix=cached["distance"],
                    )
                    for cached in caches
                ]
            ).astype(np.float32)
            expected = dict(REPRESENTATIONS)[representation]
            if matrix.shape != (len(rows), expected):
                raise RuntimeError(
                    f"{dataset} {representation}: unexpected shape {matrix.shape}"
                )
            path = FEATURE_DIR / f"{dataset}_{slug(representation)}.npz"
            np.savez_compressed(path, row_id=row_ids, X=matrix)
            print(f"wrote {path} {matrix.shape}")


if __name__ == "__main__":
    main()
