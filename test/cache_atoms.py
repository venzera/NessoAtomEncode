#!/usr/bin/env python3
"""Cache unpooled pretrained Nesso atom embeddings for the benchmark molecules."""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nesso_atom_encode import NessoAtomEncoder  # noqa: E402
from nesso_atom_encode.features import mol_from_smiles  # noqa: E402

DATASETS = ("CHEMBL219_Ki", "CHEMBL2971_Ki")
DATA_DIR = ROOT / "test" / "test_data"
CACHE_DIR = ROOT / "test" / "features" / "atoms"


def smiles_key(smiles: str) -> str:
    return hashlib.sha1(smiles.encode("utf-8")).hexdigest()


def cache_path(smiles: str) -> Path:
    return CACHE_DIR / f"{smiles_key(smiles)}.npz"


def molecule_arrays(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    mol = mol_from_smiles(smiles, seed=42)
    atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1]
    atomic_numbers = np.asarray([atom.GetAtomicNum() for atom in atoms], dtype=np.int16)
    distance = Chem.GetDistanceMatrix(mol).astype(np.float64)
    if distance.shape != (len(atoms), len(atoms)):
        raise RuntimeError(f"Distance matrix does not match heavy-atom count for {smiles}")
    return atomic_numbers, distance


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    smiles_list = []
    seen = set()
    for dataset in DATASETS:
        with (DATA_DIR / f"{dataset}.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["smiles"] not in seen:
                    seen.add(row["smiles"])
                    smiles_list.append(row["smiles"])

    encoder = NessoAtomEncoder(seed=42)
    print(f"Nesso device: {encoder.device}")
    for i, smiles in enumerate(smiles_list, start=1):
        path = cache_path(smiles)
        if path.is_file():
            continue
        H = encoder.encode(smiles).numpy().astype(np.float32)
        atomic_numbers, distance = molecule_arrays(smiles)
        if H.shape[0] != len(atomic_numbers):
            raise RuntimeError(
                f"Encoder output length {H.shape[0]} != heavy atoms {len(atomic_numbers)}"
            )
        np.savez_compressed(
            path,
            smiles=np.asarray(smiles),
            H=H,
            atomic_numbers=atomic_numbers,
            distance=distance,
        )
        if i % 100 == 0 or i == len(smiles_list):
            print(f"cached {i}/{len(smiles_list)} molecules")
    print(f"atom cache ready: {CACHE_DIR}")


if __name__ == "__main__":
    main()
